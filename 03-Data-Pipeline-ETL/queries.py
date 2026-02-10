import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), "warehouse.db")

def main():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("SELECT COUNT(*) FROM fleet_events")
    total = cur.fetchone()[0]

    cur.execute("""
        SELECT userId, COUNT(*) as cnt
        FROM fleet_events
        GROUP BY userId
        ORDER BY cnt DESC
        LIMIT 5
    """)
    top = cur.fetchall()

    print(f"Total events: {total}")
    print("Top users:", top)
    con.close()

if __name__ == "__main__":
    main()
