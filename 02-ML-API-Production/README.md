# 02 – Production ML API (FastAPI)

A production-style template:
- Train a scikit-learn model
- Save as artifact
- Serve predictions via FastAPI
- Input validation with Pydantic
- Basic logging

## Quick Start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload
```

Then open:
- Swagger UI: http://127.0.0.1:8000/docs

## API
- `POST /predict` – returns predicted probability and class

## Notes
- Uses a small built-in dataset (Breast Cancer) so it runs instantly.
