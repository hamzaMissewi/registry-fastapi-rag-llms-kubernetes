from fastapi import UploadFile, File
from pydantic import BaseModel
import faiss
import numpy as np
import os
from transformers import AutoTokenizer, AutoModel, pipeline
from sentence_transformers import SentenceTransformer
import pickle
import torch
from main import app, MODELS_DIR

VECTORS_DIR = "vectors"
os.makedirs(VECTORS_DIR, exist_ok=True)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBEDDING_MODEL)

class Document(BaseModel):
    content: str

class RAGIndex(BaseModel):
    documents: list[Document]

class RAGQuery(BaseModel):
    query: str
    model_id: str
    top_k: int = 3

# Helper to load/save FAISS index
def get_faiss_index():
    index_path = os.path.join(VECTORS_DIR, "faiss_index")
    if os.path.exists(index_path):
        return faiss.read_index(index_path)
    d = 384  # Embedding dim for all-MiniLM-L6-v2
    return faiss.IndexFlatL2(d)

@app.post("/rag/index")
def index_documents(rag: RAGIndex):
    """Index documents for RAG."""
    texts = [doc.content for doc in rag.documents]
    embeddings = embedder.encode(texts)
    index = get_faiss_index()
    index.add(np.array(embeddings).astype('float32'))
    faiss.write_index(index, os.path.join(VECTORS_DIR, "faiss_index"))
    with open(os.path.join(VECTORS_DIR, "texts.pkl"), "wb") as f:
        pickle.dump(texts, f)
    return {"message": "Documents indexed"}

@app.post("/rag/query")
def rag_query(request: RAGQuery):
    """Query with RAG augmentation."""
    query_emb = embedder.encode([request.query])
    index = get_faiss_index()
    D, I = index.search(np.array(query_emb).astype('float32'), request.top_k)
    with open(os.path.join(VECTORS_DIR, "texts.pkl"), "rb") as f:
        texts = pickle.load(f)
    context = "\n".join([texts[i] for i in I[0] if i >= 0])
    
    model_path = os.path.join(MODELS_DIR, request.model_id)
    pipe = pipeline("text-generation", model=model_path, tokenizer=model_path, device=0 if torch.cuda.is_available() else -1)
    prompt = f"Context: {context}\nQuery: {request.query}\nAnswer:"
    result = pipe(prompt, max_new_tokens=100)
    return {"result": result[0]["generated_text"], "context": context}