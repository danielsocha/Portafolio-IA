# 01 – RAG Knowledge Assistant (FastAPI)

A lightweight **Retrieval-Augmented Generation (RAG)** demo:
- Upload documents (txt/md)
- Build embeddings index (FAISS)
- Ask questions via API
- Get **grounded answers** using retrieved context

✅ Runs locally with a **no-LLM fallback** (extractive answer + citations).  
Optional: If you set an OpenAI key, it will generate a nicer final answer.

## Quick Start

### 1) Create environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run the API
```bash
uvicorn app.main:app --reload
```

### 3) Use the API
Open http://127.0.0.1:8000/docs

## Endpoints
- `POST /ingest`  – ingest documents from `data/` folder
- `POST /ask`     – ask a question (returns answer + sources)

## Optional: OpenAI generation
Create `.env` from `.env.example` and add:
- `OPENAI_API_KEY=...`

Then the API will use the LLM to rewrite the final response (still grounded).
