# 03 – Data Pipeline ETL (API → SQL)

A practical ETL example that:
- Extracts data from a public API (or local JSON fallback)
- Cleans and validates records
- Loads into SQLite (portable) with incremental upserts
- Produces an analytics-ready table

## Quick Start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python etl.py
python queries.py
```

## Outputs
- `warehouse.db` (SQLite database)
- Table: `fleet_events`

## Notes
- For portability, this uses SQLite.
- You can swap to PostgreSQL by changing the connection logic.
