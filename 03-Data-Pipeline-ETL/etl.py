import os
import sqlite3
import time
import requests
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "warehouse.db")

API_URL = "https://jsonplaceholder.typicode.com/posts"  # stable demo dataset

def extract():
    try:
        r = requests.get(API_URL, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception:
        # fallback: small local dataset
        return [
            {"userId": 1, "id": 1, "title": "maintenance scheduled", "body": "oil change"},
            {"userId": 2, "id": 2, "title": "inspection complete", "body": "brake check"},
        ]

def transform(rows):
    df = pd.DataFrame(rows)
    # basic cleaning/validation
    df["title"] = df["title"].astype(str).str.strip()
    df["body"] = df["body"].astype(str).str.strip()
    df["ingested_at"] = int(time.time())

    # quality checks
    df = df.drop_duplicates(subset=["id"])
    df = df[df["id"].notna()]
    df["id"] = df["id"].astype(int)
    df["userId"] = df["userId"].astype(int)
    return df[["id", "userId", "title", "body", "ingested_at"]]

def load(df):
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS fleet_events (
            id INTEGER PRIMARY KEY,
            userId INTEGER NOT NULL,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            ingested_at INTEGER NOT NULL
        )
    """)
    con.commit()

    # incremental upsert
    for _, row in df.iterrows():
        cur.execute("""
            INSERT INTO fleet_events (id, userId, title, body, ingested_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                userId=excluded.userId,
                title=excluded.title,
                body=excluded.body,
                ingested_at=excluded.ingested_at
        """, (int(row.id), int(row.userId), row.title, row.body, int(row.ingested_at)))
    con.commit()
    con.close()

def main():
    rows = extract()
    df = transform(rows)
    load(df)
    print(f"Loaded {len(df)} records into {DB_PATH}")

if __name__ == "__main__":
    main()
