import sqlite3
import json
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "orders.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            items TEXT NOT NULL,
            provider TEXT NOT NULL,
            status TEXT DEFAULT 'placed',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_order(items: list[str], provider: str) -> int:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "INSERT INTO orders (items, provider) VALUES (?, ?)",
        (json.dumps(items), provider)
    )
    order_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return order_id


def get_all_orders() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM orders ORDER BY created_at DESC").fetchall()
    conn.close()
    return [
        {
            "id": row["id"],
            "items": json.loads(row["items"]),
            "provider": row["provider"],
            "status": row["status"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]
