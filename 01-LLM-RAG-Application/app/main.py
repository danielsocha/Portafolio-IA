from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os

from .rag import ingest_folder, answer_question

load_dotenv()

app = FastAPI(title="RAG Knowledge Assistant", version="1.0.0")


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


@app.post("/ingest")
def ingest():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    data_dir = os.path.abspath(data_dir)
    stats = ingest_folder(data_dir=data_dir)
    return {"status": "ok", "ingested": stats}


@app.post("/ask")
def ask(req: AskRequest):
    result = answer_question(question=req.question, top_k=req.top_k)
    return result
