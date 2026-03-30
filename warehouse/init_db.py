"""Run once to initialise the DuckDB schema."""
from pathlib import Path
from warehouse.db import get_connection


def init():
    sql = (Path(__file__).parent / "schema.sql").read_text()
    with get_connection() as con:
        for statement in sql.split(";"):
            stmt = statement.strip()
            if stmt:
                con.execute(stmt)
        con.commit()
    print("Database schema initialised.")


if __name__ == "__main__":
    init()
