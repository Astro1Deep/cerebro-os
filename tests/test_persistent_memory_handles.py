import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

from cerebro_core.persistent_memory import PersistentMemoryStore


def test_all_sqlite_handles_are_closed_after_operations():
    opened = []
    real_connect = sqlite3.connect
    class TrackedConnection(sqlite3.Connection):
        closed_by_store = False
        def close(self):
            self.closed_by_store = True
            super().close()
    def tracked_connect(*args, **kwargs):
        connection = real_connect(*args, factory=TrackedConnection, **kwargs)
        opened.append(connection)
        return connection
    class FakeVectors:
        def __init__(self, **_kwargs): pass
        def upsert(self, **_kwargs): return True
        def search(self, **_kwargs): return []
        def delete(self, **_kwargs): return True
    with tempfile.TemporaryDirectory() as folder:
        with patch('cerebro_core.persistent_memory.VectorEngine', FakeVectors), patch('cerebro_core.persistent_memory.sqlite3.connect', tracked_connect):
            store = PersistentMemoryStore(Path(folder))
            entry = store.remember('Prueba de memoria y cierre')
            assert store.list_recent()[0]['id'] == entry['id']
            assert store._bm25_search('memoria')
            results = store.search('memoria')
            assert results[0]['id'] == entry['id']
            assert results[0]['retrieval_method'] == 'lexical'
            assert results[0]['score'] is None
            assert store.delete(entry['id'])
            assert opened and all(connection.closed_by_store for connection in opened)
            store.database_path.unlink()


def test_failed_vector_delete_survives_reopen_and_preserves_vector_only_history(tmp_path):
    historical = dict(id="archive-id", text="Nota del archivo", source="archivo", created_at=1.0, score=0.8)
    with patch("cerebro_core.persistent_memory.VectorEngine") as factory:
        vectors = factory.return_value
        store = PersistentMemoryStore(tmp_path)
        entry = store.remember("Nota temporal")
        vectors.search.side_effect = lambda *, limit, text: [dict(entry, score=0.9), historical][:limit]
        vectors.delete.return_value = False
        assert store.delete(entry["id"])

        reopened = PersistentMemoryStore(tmp_path)
        for mode in ("vector", "hybrid"):
            assert [row["id"] for row in reopened.search("Nota", limit=1, mode=mode)] == ["archive-id"]


def test_vector_results_for_older_deleted_and_changed_sqlite_memories(tmp_path):
    from contextlib import closing

    with patch("cerebro_core.persistent_memory.VectorEngine") as factory:
        store = PersistentMemoryStore(tmp_path)
        deleted = store.remember("Antiguo contenido retirado")
        changed = store.remember("Texto anterior retirado")
        with closing(store._connect()) as connection, connection:
            connection.execute("DELETE FROM memories WHERE id = ?", (deleted["id"],))
            connection.execute("UPDATE memories SET text = ? WHERE id = ?", ("Texto corregido", changed["id"]))
        # Old vector records can survive a previous release or be stale after editing SQLite.
        vectors = factory.return_value
        vectors.search.return_value = [dict(deleted, score=0.9), dict(changed, score=0.8)]
        reopened = PersistentMemoryStore(tmp_path)
        for mode in ("vector", "hybrid"):
            assert reopened.search("retirado", mode=mode) == []
            hits = reopened.search("corregido", mode=mode)
            assert [hit["text"] for hit in hits] == ["Texto corregido"]


def test_fts_repairs_partial_duplicate_and_orphaned_legacy_index_on_reopen(tmp_path):
    from contextlib import closing

    with patch("cerebro_core.persistent_memory.VectorEngine"):
        store = PersistentMemoryStore(tmp_path)
        first = store.remember("Sintético primera entrada")
        second = store.remember("Sintético segunda entrada")
        with closing(store._connect()) as connection, connection:
            connection.execute("DELETE FROM memories_fts WHERE id = ?", (second["id"],))
            connection.execute("INSERT INTO memories_fts(id, text) VALUES (?, ?)", (first["id"], first["text"]))
            connection.execute("INSERT INTO memories_fts(id, text) VALUES ('huérfano', 'Sintético huérfano')")
        for _ in range(2):
            store = PersistentMemoryStore(tmp_path)
            with closing(store._connect()) as connection:
                indexed = connection.execute("SELECT id FROM memories_fts ORDER BY id").fetchall()
            assert [row["id"] for row in indexed] == sorted([first["id"], second["id"]])
            assert len(store._bm25_search("Sintético")) == 2


def test_legacy_encoder_rejects_an_unavailable_embedding_without_padding():
    import pytest
    from cerebro_core.persistent_memory import PersistentMemoryError, _get_embedding_model

    with patch("cerebro_core.persistent_memory.VectorEngine") as factory:
        backend = factory.return_value
        good = [1.0] + [0.0] * 1023
        backend.get_embedding.side_effect = [good, None, good]
        model = _get_embedding_model()
        with pytest.raises(PersistentMemoryError):
            model.encode(["disponible", "fallo"])
        assert model.encode("disponible").tolist() == [good]
