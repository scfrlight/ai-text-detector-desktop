"""SQLite history of checks."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    title TEXT,
    lang TEXT,
    n_words INTEGER,
    prob_ai REAL,
    verdict TEXT,
    too_short INTEGER,
    text TEXT NOT NULL,
    result_json TEXT NOT NULL
);
"""


class History:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else config.user_data_dir() / "history.sqlite3"
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def add(self, result: dict, title: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO checks (created, title, lang, n_words, prob_ai, verdict, too_short, text, result_json) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (time.time(), title or result["text"][:60].replace("\n", " "), result["lang"], result["n_words"],
             result["prob_ai"], result["verdict"], int(result["too_short"]), result["text"],
             json.dumps(result, ensure_ascii=False, default=float)))
        self.conn.commit()
        return int(cur.lastrowid)

    def list(self, limit: int = 200) -> list[dict]:
        cur = self.conn.execute(
            "SELECT id, created, title, lang, n_words, prob_ai, verdict, too_short FROM checks ORDER BY id DESC LIMIT ?",
            (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def get(self, check_id: int) -> dict | None:
        r = self.conn.execute("SELECT result_json FROM checks WHERE id=?", (check_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def delete(self, check_id: int) -> None:
        self.conn.execute("DELETE FROM checks WHERE id=?", (check_id,))
        self.conn.commit()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM checks")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
