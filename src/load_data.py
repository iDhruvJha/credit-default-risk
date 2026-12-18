"""Load the Home Credit CSVs into one DuckDB database and run basic checks.

Run from the project root:
    python -m src.load_data
"""

import sys
from pathlib import Path

import duckdb

from src.config import DB_PATH, RAW_DIR, TABLES, TARGET


def find_missing_files(raw_dir: Path) -> list[str]:
    """Return the expected CSV names that are not in raw_dir."""
    return [f"{t}.csv" for t in TABLES if not (raw_dir / f"{t}.csv").is_file()]


def load_table(con: duckdb.DuckDBPyConnection, table: str, csv_path: Path) -> int:
    """Create (or replace) a table from a CSV and return its row count."""
    path = csv_path.as_posix().replace("'", "''")
    # sample_size=-1 scans the whole file when inferring types. It is slower,
    # but avoids wrong types for columns that are empty in the first rows.
    con.execute(
        f'CREATE OR REPLACE TABLE "{table}" AS '
        f"SELECT * FROM read_csv('{path}', header=true, sample_size=-1)"
    )
    return con.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]


def check_applications(con: duckdb.DuckDBPyConnection) -> float:
    """Validate the main table's key and target; return the default rate."""
    rows, unique_ids, valid_targets, rate = con.execute(
        f"""
        SELECT count(*),
               count(DISTINCT SK_ID_CURR),
               count(*) FILTER (WHERE {TARGET} IN (0, 1)),
               avg({TARGET})
        FROM application_train
        """
    ).fetchone()
    if rows == 0:
        raise ValueError("application_train is empty")
    if unique_ids != rows:
        raise ValueError("SK_ID_CURR is not unique in application_train")
    if valid_targets != rows:
        raise ValueError(f"{TARGET} has values other than 0 and 1")
    return rate


def main() -> int:
    missing = find_missing_files(RAW_DIR)
    if missing:
        print(f"Missing files in {RAW_DIR}:")
        for name in missing:
            print(f"  - {name}")
        print("See 'Get the data' in README.md.")
        return 1

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        for table, expected in TABLES.items():
            rows = load_table(con, table, RAW_DIR / f"{table}.csv")
            note = "" if rows == expected else f"  WARNING: expected {expected:,}"
            print(f"{table:<24}{rows:>12,} rows{note}")
        rate = check_applications(con)

    print(f"\nDefault rate: {rate:.2%}")
    print(f"Saved to {DB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
