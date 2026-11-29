"""Fast bulk loading helpers (PostgreSQL COPY through psycopg2)."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence

from sqlalchemy.orm import Session


def _format(value) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, float):
        if value != value:  # NaN
            return r"\N"
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "{" + ",".join("NULL" if v is None else repr(float(v)) for v in value) + "}"
    return str(value)


def copy_rows(
    db: Session,
    table: str,
    columns: Sequence[str],
    rows: Iterable[Sequence],
    chunk_rows: int = 200_000,
) -> int:
    """COPY rows into table using the session's connection (same transaction)."""
    connection = db.connection().connection  # DBAPI connection
    cursor = connection.cursor()
    sql = (
        f"COPY {table} ({', '.join(columns)}) FROM STDIN "
        "WITH (FORMAT csv, DELIMITER ',', NULL '\\N', QUOTE '\"')"
    )
    total = 0
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    pending = 0
    for row in rows:
        writer.writerow([_format(v) for v in row])
        pending += 1
        if pending >= chunk_rows:
            buffer.seek(0)
            cursor.copy_expert(sql, buffer)
            total += pending
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            pending = 0
    if pending:
        buffer.seek(0)
        cursor.copy_expert(sql, buffer)
        total += pending
    cursor.close()
    return total


def fetch_all(db: Session, sql: str, params: dict | None = None) -> list[tuple]:
    """Run a query on the raw DBAPI cursor (much faster for millions of rows)."""
    connection = db.connection().connection
    cursor = connection.cursor()
    cursor.execute(sql, params or {})
    rows = cursor.fetchall()
    cursor.close()
    return rows
