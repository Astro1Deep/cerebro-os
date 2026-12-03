"""Build a separate, resumable vector candidate from a read-only SQLite source.

This never activates a candidate or deletes/relabels an old index. The source is
read in one SQLite transaction, so WAL contents are included in the snapshot.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from cerebro_core.vector_engine import EMBED_DIM, VectorEngine, _ollama_embedding_identity


class MigrationError(RuntimeError):
    pass


def _source_records(source: Path, kind: str) -> list[dict[str, Any]]:
    source = source.expanduser().resolve(strict=True)
    if not source.is_file():
        raise MigrationError('Source must be an existing SQLite file')
    uri = source.as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
        connection.execute('PRAGMA query_only=ON')
        connection.execute('BEGIN')
        if kind == 'memory':
            rows = connection.execute('SELECT id, text, source, created_at FROM memories ORDER BY id').fetchall()
            records = [{'id': row[0], 'text': row[1], 'metadata': {'source': row[2], 'created_at': row[3]}} for row in rows]
        elif kind == 'web-approved':
            rows = connection.execute("SELECT id, text, url, title, approved_at FROM documents WHERE status='approved' ORDER BY id").fetchall()
            records = [{'id': row[0], 'text': row[1][:2000], 'metadata': {'source': 'web_knowledge', 'url': row[2], 'title': row[3], 'created_at': row[4] or 0.0}} for row in rows]
        else:
            raise MigrationError('Unknown source kind')
    if any(not isinstance(r['id'], str) or not r['id'] or not isinstance(r['text'], str) or not r['text'].strip() for r in records):
        raise MigrationError('A source record has an invalid id or text')
    if len({r['id'] for r in records}) != len(records):
        raise MigrationError('Source record IDs are not unique')
    return records


def _snapshot_digest(records: list[dict[str, Any]], kind: str) -> str:
    value = json.dumps({'kind': kind, 'records': records}, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _vector_digest(vector: Any) -> str:
    values = np.asarray(vector, dtype='<f4')
    if values.shape != (EMBED_DIM,) or not np.isfinite(values).all() or not values.any():
        raise MigrationError('Candidate embedding is invalid')
    return hashlib.sha256(values.tobytes()).hexdigest()


def _verify_candidate(table, records: list[dict[str, Any]], receipts: dict[str, str]) -> None:
    remaining = {record['id']: record for record in records}
    with table.search().to_batches(batch_size=64) as batches:
        for batch in batches:
            for row in batch.to_pylist():
                item = remaining.pop(row['id'], None)
                if item is None:
                    raise MigrationError('Candidate contains an unexpected or duplicate ID')
                metadata = item['metadata']
                extras = {k: v for k, v in metadata.items() if k not in ('source', 'created_at')}
                try:
                    stored_extras = json.loads(row['metadata_json'])
                except (ValueError, TypeError) as exc:
                    raise MigrationError('Candidate metadata is invalid') from exc
                if (row['text'] != item['text'] or row['source'] != str(metadata['source'])
                        or row['created_at'] != float(metadata['created_at']) or stored_extras != extras):
                    raise MigrationError('Candidate content differs from the source snapshot')
                if _vector_digest(row['vector']) != receipts[item['id']]:
                    raise MigrationError('Candidate vector differs from its embedding receipt')
    if remaining:
        raise MigrationError('Candidate is missing records from the source snapshot')


def migrate(source: Path, destination: Path, kind: str, *, apply: bool = False) -> dict[str, Any]:
    source = source.expanduser().resolve(strict=True)
    destination = destination.expanduser().resolve()
    if destination == source or destination in source.parents or source.parent in (destination, *destination.parents):
        raise MigrationError('Destination must be separate from the source directory')
    records = _source_records(source, kind)
    digest = _snapshot_digest(records, kind)
    report = {'kind': kind, 'source_records': len(records), 'source_snapshot_sha256': digest,
              'applied': False, 'activated': False}
    if not apply:
        return report
    identity = _ollama_embedding_identity()
    if not identity:
        raise MigrationError('Verified local bge-m3 identity is unavailable')
    if destination.exists() and (not destination.is_dir() or (any(destination.iterdir()) and not (destination / 'migration.sqlite3').is_file())):
        raise MigrationError('Destination must be empty or an existing migration candidate')
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    state_file = destination / 'migration.sqlite3'
    if state_file.is_symlink() or (destination / 'lancedb').is_symlink():
        raise MigrationError('Candidate state and index paths must not be symbolic links')
    with closing(sqlite3.connect(str(state_file), timeout=1)) as state:
        state.execute('CREATE TABLE IF NOT EXISTS migration (singleton INTEGER PRIMARY KEY CHECK(singleton=1), source_digest TEXT NOT NULL, kind TEXT NOT NULL, identity TEXT NOT NULL)')
        state.commit()
        try:
            state.execute('BEGIN IMMEDIATE')
            existing = state.execute('SELECT source_digest, kind, identity FROM migration WHERE singleton=1').fetchone()
            expected = (digest, kind, identity)
            if existing and existing != expected:
                raise MigrationError('Source snapshot, kind or model identity changed; start a new candidate')
            if not existing:
                state.execute('INSERT INTO migration VALUES (1,?,?,?)', expected)
            # Persist the immutable contract before any vectors are written, so
            # a crash cannot leave a candidate without a source/model binding.
            state.commit()
            state.execute('BEGIN IMMEDIATE')
            if state.execute('SELECT source_digest, kind, identity FROM migration WHERE singleton=1').fetchone() != expected:
                raise MigrationError('Candidate contract changed')
            state.execute('CREATE TABLE IF NOT EXISTS completed (id TEXT PRIMARY KEY, vector_sha256 TEXT)')
            if 'vector_sha256' not in {r[1] for r in state.execute('PRAGMA table_info(completed)')}:
                state.execute('ALTER TABLE completed ADD COLUMN vector_sha256 TEXT')
            engine = VectorEngine(root=destination / 'lancedb', default_table='migration_candidate')
            receipts = dict(state.execute('SELECT id, vector_sha256 FROM completed'))
            if receipts.keys() - {item['id'] for item in records}:
                raise MigrationError('Candidate checkpoints contain an unexpected ID')
            for item in records:
                doc_id = item['id']
                if receipts.get(doc_id) is not None:
                    continue
                if _ollama_embedding_identity() != identity:
                    raise MigrationError('Model identity changed during migration')
                vector = engine.get_embedding(item['text'])
                if vector is None:
                    raise MigrationError('Embedding failed; resume with the same snapshot and identity')
                receipt = _vector_digest(vector)
                # Older checkpoints only stored IDs. Compare their existing rows
                # against a fresh embedding before accepting a receipt for them.
                if doc_id not in receipts and not engine.upsert(
                    doc_id=doc_id, text=item['text'], metadata=item['metadata'],
                    vector=vector, vector_identity=identity,
                ):
                    raise MigrationError('Candidate write failed; resume with the same snapshot and identity')
                state.execute('INSERT OR REPLACE INTO completed(id, vector_sha256) VALUES (?, ?)', (doc_id, receipt))
                receipts[doc_id] = receipt
            if _ollama_embedding_identity() != identity:
                raise MigrationError('Model identity changed during migration')
            table = engine.get_table(identity=identity, create=True)
            _verify_candidate(table, records, receipts)
            state.commit()
        except Exception:
            state.rollback()
            raise
    report.update(applied=True, candidate_records=len(records), model_identity=identity)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--kind', choices=('memory', 'web-approved'), required=True)
    parser.add_argument('--apply', action='store_true', help='Build candidate only; never activate it')
    args = parser.parse_args()
    try:
        print(json.dumps(migrate(args.source, args.destination, args.kind, apply=args.apply), ensure_ascii=False, indent=2))
        return 0
    except (MigrationError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps({'error': str(exc), 'activated': False}, ensure_ascii=False))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
