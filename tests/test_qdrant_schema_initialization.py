"""Schema work is not repeated on the hot path; never cache partial setup."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest

from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


@pytest.fixture
def store(monkeypatch):
    api = MagicMock()
    api.get_collection.return_value = SimpleNamespace(status="green")
    monkeypatch.setattr("hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: api)
    instance = QdrantStore(collection_facts="test_facts", collection_prefs="test_prefs", dimension=2)
    assert api.create_payload_index.call_count == 28
    api.reset_mock()
    return instance, api


def test_single_and_bulk_writes_do_not_recreate_indexes(store):
    instance, api = store
    vector = np.array([1.0, 0.0])
    for _ in range(5):
        instance.upsert("test_facts", str(uuid4()), vector, {"user_id": "alice"})
    instance.bulk_upsert("test_prefs", [str(uuid4())], [vector], [{"user_id": "alice"}])
    assert api.upsert.call_count == 6
    api.create_collection.assert_not_called()
    api.create_payload_index.assert_not_called()


def test_concurrent_first_writes_ensure_custom_collection_once(store):
    instance, api = store

    def write(_):
        instance.upsert("custom", str(uuid4()), np.array([1.0, 0.0]), {})

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(write, range(8)))
    api.create_collection.assert_called_once()
    assert api.create_payload_index.call_count == 14
    assert api.upsert.call_count == 8


def test_partial_setup_is_not_cached(store):
    instance, api = store
    api.create_payload_index.side_effect = RuntimeError("index setup failed")
    with pytest.raises(RuntimeError, match="index setup failed"):
        instance.upsert("new_collection", str(uuid4()), np.array([1.0, 0.0]), {})
    api.upsert.assert_not_called()
    api.create_payload_index.side_effect = None
    instance.upsert("new_collection", str(uuid4()), np.array([1.0, 0.0]), {})
    assert api.create_payload_index.call_count == 15
    api.upsert.assert_called_once()


def test_explicit_schema_refresh_works_but_missing_hot_collection_fails(store):
    instance, api = store
    api.upsert.side_effect = RuntimeError("collection unavailable")
    with pytest.raises(RuntimeError, match="collection unavailable"):
        instance.upsert("test_facts", str(uuid4()), np.array([1.0, 0.0]), {})
    api.create_collection.assert_not_called()
    api.create_payload_index.assert_not_called()
    instance.ensure_collection("test_facts")
    api.create_collection.assert_called_once()
    assert api.create_payload_index.call_count == 14
