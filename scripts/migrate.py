"""Apply SQL migrations in sql/ in lexical order.

Applied versions are recorded in public.schema_migrations. A database that
was initialised manually with 001_init.sql (before this runner existed) is
detected and 001 is recorded as a baseline instead of being re-executed.

Usage:
    python -m scripts.migrate            # apply pending migrations
    python -m scripts.migrate --status   # list applied / pending
"""

import argparse
from pathlib import Path

from sqlalchemy import text

from src.core.database import engine

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def _migration_files() -> list[Path]:
    return sorted(SQL_DIR.glob("[0-9][0-9][0-9]_*.sql"))


def _ensure_table(conn) -> None:
    conn.execute(text(
        """
        CREATE TABLE IF NOT EXISTS public.schema_migrations (
            version VARCHAR(200) PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    ))


def _applied_versions(conn) -> set[str]:
    return set(conn.execute(
        text("SELECT version FROM public.schema_migrations")
    ).scalars())


def _baseline_if_needed(conn, applied: set[str], files: list[Path]) -> set[str]:
    """Mark 001 as applied when its tables already exist."""
    if not files or files[0].name in applied:
        return applied
    exists = conn.execute(text("SELECT to_regclass('core.users') IS NOT NULL")).scalar()
    if exists:
        conn.execute(
            text("INSERT INTO public.schema_migrations(version) VALUES (:v)"),
            {"v": files[0].name},
        )
        applied = applied | {files[0].name}
        print(f"Baseline: {files[0].name} recorded as already applied.")
    return applied


def migrate(verbose: bool = True) -> list[str]:
    files = _migration_files()
    with engine.begin() as conn:
        _ensure_table(conn)
        applied = _baseline_if_needed(conn, _applied_versions(conn), files)

    newly_applied: list[str] = []
    for path in files:
        if path.name in applied:
            continue
        sql = path.read_text(encoding="utf-8")
        raw = engine.raw_connection()
        try:
            cur = raw.cursor()
            cur.execute(sql)
            cur.execute(
                "INSERT INTO public.schema_migrations(version) VALUES (%s)",
                (path.name,),
            )
            raw.commit()
            cur.close()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()
        newly_applied.append(path.name)
        if verbose:
            print(f"Applied {path.name}")

    if verbose and not newly_applied:
        print("Database schema is up to date.")
    return newly_applied


def status() -> None:
    files = _migration_files()
    with engine.begin() as conn:
        _ensure_table(conn)
        applied = _applied_versions(conn)
    for path in files:
        print(f"[{'x' if path.name in applied else ' '}] {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        status()
    else:
        migrate()


if __name__ == "__main__":
    main()
