from pathlib import Path
import re

import duckdb

from .config import DUCKDB_TEMP_DIR, sql_path

_MEMORY_LIMIT_PATTERN = re.compile(r"^[1-9][0-9]*(?:KB|MB|GB)$", re.IGNORECASE)


def connect_duckdb(
    memory_limit: str = "768MB",
    temp_directory: Path | None = None,
) -> duckdb.DuckDBPyConnection:
    if not _MEMORY_LIMIT_PATTERN.fullmatch(memory_limit):
        raise ValueError("memory_limit must be a positive value such as '768MB'")
    temp_path = temp_directory or DUCKDB_TEMP_DIR
    temp_path.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    connection.execute(f"SET memory_limit = '{memory_limit}'")
    connection.execute(f"SET temp_directory = {sql_path(temp_path)}")
    connection.execute("SET threads = 1")
    connection.execute("SET enable_progress_bar = false")
    connection.execute("SET preserve_insertion_order = false")
    return connection
