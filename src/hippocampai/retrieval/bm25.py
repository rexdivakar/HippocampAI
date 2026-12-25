"""BM25 sparse retrieval."""

import heapq
import logging
import re
from typing import Callable, Optional

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Retriever:
    def __init__(
        self, corpus: list[str], tokenizer: Optional[Callable[[str], list[str]]] = None
    ) -> None:
        self.tokenizer = tokenizer or (lambda x: re.findall(r"\w+", x.casefold()))
        self.corpus = corpus
        self.tokenized_corpus = [self.tokenizer(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if any(self.tokenized_corpus) else None

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        tokenized_query = self.tokenizer(query)
        if self.bm25 is None or not tokenized_query or top_k <= 0:
            return []
        # A BM25 score of zero or below can still represent a real match
        # (e.g. a common term in a tiny corpus). Exclude nonmatches explicitly.
        terms = set(tokenized_query)
        scores = self.bm25.get_scores(tokenized_query)
        matching = (
            i for i, tokens in enumerate(self.tokenized_corpus)
            if not terms.isdisjoint(tokens)
        )
        top_indices = heapq.nlargest(top_k, matching, key=lambda i: scores[i])
        return [(idx, float(scores[idx])) for idx in top_indices]

    def update(self, corpus: list[str]) -> None:
        self.corpus = corpus
        self.tokenized_corpus = [self.tokenizer(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if any(self.tokenized_corpus) else None
