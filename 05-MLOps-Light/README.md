# 05 – Lightweight MLOps (CI + Docker)

A minimal MLOps pattern:
- Reproducible training script
- Unit tests with pytest
- GitHub Actions CI
- Dockerized service template

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python train.py
```

## CI
See `.github/workflows/ci.yml` for:
- lint-ish checks (python -m compileall)
- unit tests

This is a lightweight approach often used in small teams/startups.
