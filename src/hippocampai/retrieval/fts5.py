"""SQLite FTS5 lexical index with incremental writes and tenant-scoped rebuilds."""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def fts5_available() -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            options = {row[0] for row in conn.execute("PRAGMA compile_options")}
            if "ENABLE_FTS5" not in options:
                return False
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(content)")
            return True
        finally:
            conn.close()
    except sqlite3.Error:
        return False


class SQLiteFTS5Retriever:
    """In-memory SQLite FTS5 lexical index matching the BM25Retriever contract.

    Supports incremental document add/update/remove and returns results keyed by
    stable document IDs, avoiding full-corpus rank-BM25 rebuilds per mutation.
    """

    def __init__(
        self,
        docs: list[tuple[str, str]],
        tokenizer=None,
        max_documents: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer or _tokenize
        self.max_documents = max_documents
        self.corpus: list[str] = []
        self.doc_ids: list[str] = []
        self._positions: dict[str, int] = {}
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE VIRTUAL TABLE documents USING fts5("
            "doc_id UNINDEXED, doc_idx UNINDEXED, text, tokenize='porter unicode61')"
        )
        for doc_id, text in docs:
            self.add_document(doc_id, text)

    def __len__(self) -> int:
        return len(self._positions)

    def add_document(self, doc_id: str, text: str) -> None:
        with self._lock:
            if doc_id in self._positions:
                self.update_document(doc_id, text)
                return
            if self.max_documents is not None and len(self._positions) >= self.max_documents:
                logger.warning(
                    "FTS5 index reached max_documents=%d; storing without cache enlargement",
                    self.max_documents,
                )
            pos = len(self.corpus)
            self.doc_ids.append(doc_id)
            self.corpus.append(text)
            self._positions[doc_id] = pos
            self._conn.execute(
                "INSERT INTO documents (doc_id, doc_idx, text) VALUES (?, ?, ?)",
                (doc_id, pos, text),
            )

    def update_document(self, doc_id: str, text: str) -> bool:
        with self._lock:
            pos = self._positions.get(doc_id)
            if pos is None:
                self.add_document(doc_id, text)
                return False
            self.corpus[pos] = text
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                "INSERT INTO documents (doc_id, doc_idx, text) VALUES (?, ?, ?)",
                (doc_id, pos, text),
            )
            return True

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            pos = self._positions.get(doc_id)
            if pos is None:
                return False
            del self.corpus[pos]
            del self.doc_ids[pos]
            self._positions.pop(doc_id, None)
            # Keep the legacy position map aligned after compaction.
            self._positions = {mid: idx for idx, mid in enumerate(self.doc_ids)}
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return True

    def update(self, corpus: list[str]) -> None:
        """Replace all documents (legacy BM25-compatible API)."""
        with self._lock:
            self._conn.execute("DELETE FROM documents")
            self._positions.clear()
            self.corpus = []
            self.doc_ids = []
            for index, text in enumerate(corpus):
                doc_id = f"__doc_{index}"
                self.doc_ids.append(doc_id)
                self.corpus.append(text)
                self._positions[doc_id] = index
                self._conn.execute(
                    "INSERT INTO documents (doc_id, doc_idx, text) VALUES (?, ?, ?)",
                    (doc_id, index, text),
                )

    def _query(self, query: str) -> tuple[str, list[str]]:
        tokens = [token for token in self.tokenizer(query) if token]
        if not tokens:
            return "", []
        # Quote every token to avoid FTS5 operator injection/syntax errors.
        escaped = [f'"{token.replace(chr(34), "")}"' for token in tokens[:32]]
        return " OR ".join(escaped), tokens

    def search_with_ids(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        expression, _tokens = self._query(query)
        if not expression:
            return []
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT doc_id, bm25(documents) AS rank FROM documents "
                    "WHERE documents MATCH ? ORDER BY rank LIMIT ?",
                    (expression, max(1, int(top_k))),
                ).fetchall()
            except sqlite3.Error:
                return []
        # FTS5 bm25 returns lower (more negative) for better matches.
        return [(str(doc_id), -float(rank)) for doc_id, rank in rows]

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        results: list[tuple[int, float]] = []
        for doc_id, score in self.search_with_ids(query, top_k=top_k):
            pos = self._positions.get(doc_id)
            if pos is not None:
                results.append((pos, score))
        return results
