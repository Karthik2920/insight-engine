"""DuckDB connection and query helpers."""
import os
import duckdb
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("DUCKDB_PATH", "./data/insight_engine.duckdb")


def get_connection() -> duckdb.DuckDBPyConnection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(DB_PATH)


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    with get_connection() as con:
        if params:
            return con.execute(sql, params).df()
        return con.execute(sql).df()


def execute(sql: str, params: list | None = None) -> None:
    with get_connection() as con:
        if params:
            con.execute(sql, params)
        else:
            con.execute(sql)
        con.commit()
