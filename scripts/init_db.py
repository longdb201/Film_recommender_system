"""Initialise (or upgrade) the database schema by applying all migrations."""

from scripts.migrate import migrate


def main():
    migrate()
    print("Database schema initialized.")


if __name__ == "__main__":
    main()
