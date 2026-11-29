"""Parquet helpers that keep large tables in Arrow (list columns stay out of pandas)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def parquet_files(directory: Path) -> list[Path]:
    d = Path(directory)
    if d.is_file():
        return [d]
    return sorted(d.rglob("*.parquet"))


def iter_batches(directory: Path, columns: list[str] | None = None, batch_size: int = 50_000) -> Iterator[pa.RecordBatch]:
    for f in parquet_files(directory):
        pf = pq.ParquetFile(f)
        cols = None if columns is None else [c for c in columns if c in pf.schema_arrow.names]
        yield from pf.iter_batches(batch_size=batch_size, columns=cols)


def count_rows(directory: Path) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in parquet_files(directory))


def read_columns(path: Path, columns: list[str] | None = None, filters=None) -> pd.DataFrame:
    """Read scalar columns into pandas (silently drops columns that are not present)."""
    files = parquet_files(path)
    if not files:
        return pd.DataFrame(columns=columns or [])
    schema = pq.ParquetFile(files[0]).schema_arrow
    cols = None if columns is None else [c for c in columns if c in schema.names]
    return pq.read_table(path if Path(path).is_file() else files, columns=cols, filters=filters).to_pandas()


def read_table(path: Path, columns: list[str] | None = None, filters=None) -> pa.Table:
    return pq.read_table(path, columns=columns, filters=filters)


def write_table(table: pa.Table, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)  # atomic: a crashed stage never leaves a half-written output


def records_to_table(records: list[dict], schema: pa.Schema) -> pa.Table:
    cols = {f.name: [r.get(f.name) for r in records] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


class ShardWriter:
    """Incrementally write record dicts to a single parquet file with a fixed schema."""

    def __init__(self, path: Path, schema: pa.Schema):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(".tmp.parquet")
        self.schema = schema
        self.writer = pq.ParquetWriter(self.tmp, schema, compression="zstd")
        self.n = 0

    def write(self, records: list[dict]) -> None:
        if records:
            self.writer.write_table(records_to_table(records, self.schema))
            self.n += len(records)

    def close(self) -> None:
        self.writer.close()
        self.tmp.replace(self.path)
