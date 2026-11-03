from pathlib import Path
from src.core.database import engine

def main():
    sql = (Path(__file__).resolve().parents[1] / "sql" / "001_init.sql").read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(sql)
        raw.commit()
        cur.close()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    print("Database schema initialized.")

if __name__ == "__main__":
    main()
