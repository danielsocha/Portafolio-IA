import os
import json
import re
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

# Simple local embeddings via TF-IDF (fast, no GPU, no external deps)
# For production: swap to sentence-transformers or embedding APIs.

INDEX_DIR = os.path.join(os.path.dirname(__file__), ".index")
VEC_PATH = os.path.join(INDEX_DIR, "vectorizer.json")
DOCS_PATH = os.path.join(INDEX_DIR, "docs.json")
FAISS_PATH = os.path.join(INDEX_DIR, "docs.faiss")


def _clean_text(t: str) -> str:
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _load_docs(data_dir: str) -> List[Dict[str, str]]:
    docs = []
    for fn in os.listdir(data_dir):
        if fn.lower().endswith((".txt", ".md")):
            path = os.path.join(data_dir, fn)
            with open(path, "r", encoding="utf-8") as f:
                txt = _clean_text(f.read())
            if txt:
                docs.append({"id": fn, "text": txt})
    return docs


def ingest_folder(data_dir: str) -> Dict[str, Any]:
    os.makedirs(INDEX_DIR, exist_ok=True)
    docs = _load_docs(data_dir)
    if not docs:
        return {"docs": 0, "message": "No .txt/.md files found"}

    corpus = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(corpus).astype(np.float32)

    index = faiss.IndexFlatIP(X.shape[1])
    faiss.normalize_L2(X.toarray())
    index.add(X.toarray())

    # Persist
    faiss.write_index(index, FAISS_PATH)
    with open(DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    # Save vectorizer vocabulary + idf for rebuild
    vec_payload = {
        "vocab": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
        "ngram_range": list(vectorizer.ngram_range),
        "max_features": vectorizer.max_features,
    }
    with open(VEC_PATH, "w", encoding="utf-8") as f:
        json.dump(vec_payload, f, ensure_ascii=False, indent=2)

    return {"docs": len(docs), "dim": X.shape[1]}


def _load_index_and_vectorizer():
    if not (os.path.exists(FAISS_PATH) and os.path.exists(DOCS_PATH) and os.path.exists(VEC_PATH)):
        # Try ingest default if user forgot
        default_data = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
        ingest_folder(default_data)

    index = faiss.read_index(FAISS_PATH)
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(VEC_PATH, "r", encoding="utf-8") as f:
        vec_payload = json.load(f)

    vectorizer = TfidfVectorizer(max_features=vec_payload["max_features"], ngram_range=tuple(vec_payload["ngram_range"]))
    vectorizer.vocabulary_ = {k: int(v) for k, v in vec_payload["vocab"].items()}
    vectorizer.idf_ = np.array(vec_payload["idf"], dtype=np.float32)
    vectorizer._tfidf._idf_diag = None  # will be lazily rebuilt
    return index, docs, vectorizer


def _retrieve(question: str, top_k: int) -> List[Tuple[Dict[str, str], float]]:
    index, docs, vectorizer = _load_index_and_vectorizer()
    qv = vectorizer.transform([question]).toarray().astype(np.float32)
    faiss.normalize_L2(qv)
    scores, idxs = index.search(qv, top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        results.append((docs[idx], float(score)))
    return results


def _extractive_answer(question: str, contexts: List[str]) -> str:
    # Very simple fallback: return most relevant context snippet
    joined = " ".join(contexts)
    if len(joined) <= 600:
        return joined
    return joined[:600] + "..."


def _try_openai(question: str, contexts: List[str]) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    # Keep it dependency-free: call OpenAI-compatible endpoint if provided by user environment.
    # If user wants, they can swap to official SDK. We keep simple & optional.
    import requests

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "You are a helpful assistant. Answer the question using ONLY the provided context. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Question: {question}\n\n"
        "Context:\n" + "\n---\n".join(contexts)
    )

    # NOTE: This is a minimal OpenAI-compatible request. Users can adjust endpoint if needed.
    # Default to api.openai.com; if blocked, fallback to extractive answer.
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=20,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def answer_question(question: str, top_k: int = 4) -> Dict[str, Any]:
    hits = _retrieve(question, top_k=top_k)
    contexts = [h[0]["text"] for h in hits]
    sources = [{"doc_id": h[0]["id"], "score": h[1]} for h in hits]

    llm_answer = _try_openai(question, contexts)
    if llm_answer:
        answer = llm_answer
        mode = "llm_rag"
    else:
        answer = _extractive_answer(question, contexts)
        mode = "extractive_fallback"

    return {"answer": answer, "mode": mode, "sources": sources}
