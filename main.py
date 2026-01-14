from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os
import torch
import shutil
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

app = FastAPI(title="Reg API for Mini LMs")

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

@app.get("/")
def root():
    """Root endpoint with API info."""
    return {
        "message": "RAG FastAPI Kubernetes API",
        "version": "1.0.0",
        "endpoints": {
            "models": "/models",
            "create_model": "/models (POST)",
            "inference": "/inference (POST)",
            "ask": "/ask (POST)",
            "quantize": "/models/quantize (POST)",
            "docs": "/docs"
        }
    }

# RAG components
EMBEDDING_MODEL = None
VECTOR_INDEX = None
DOCUMENTS = []

def init_rag_components():
    global EMBEDDING_MODEL, VECTOR_INDEX, DOCUMENTS
    if EMBEDDING_MODEL is None:
        EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
        VECTOR_INDEX = faiss.IndexFlatL2(384)  # MiniLM dimension
        # Add sample documents
        sample_docs = [
            "FastAPI is a modern, fast web framework for building APIs with Python 3.6+.",
            "RAG combines retrieval and generation to produce more accurate responses.",
            "Transformers library provides pre-trained models for NLP tasks.",
            "Vector databases store embeddings for efficient similarity search.",
            "Kubernetes orchestrates containerized applications at scale."
        ]
        DOCUMENTS = sample_docs
        embeddings = EMBEDDING_MODEL.encode(sample_docs)
        VECTOR_INDEX.add(embeddings.astype(np.float32))

class ModelCreate(BaseModel):
    hf_model_name: str  # e.g., "HuggingFaceTB/SmolLM-135M"

class InferenceRequest(BaseModel):
    text: str
    model_id: str

class Query(BaseModel):
    question: str
    model_id: Optional[str] = None

class Document(BaseModel):
    content: str
    metadata: dict = {}

@app.post("/models")
def create_model(model: ModelCreate):
    """Create/register a mini LM by downloading from Hugging Face."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model.hf_model_name)
        lm_model = AutoModelForCausalLM.from_pretrained(model.hf_model_name)
        model_id = model.hf_model_name.split("/")[-1]
        model_path = os.path.join(MODELS_DIR, model_id)
        lm_model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)
        return {"message": f"Model {model_id} created successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
def list_models():
    """List all registered mini LMs."""
    return {"models": os.listdir(MODELS_DIR)}

@app.post("/inference")
def run_inference(request: InferenceRequest):
    """Run inference on a registered model."""
    model_path = os.path.join(MODELS_DIR, request.model_id)
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model not found")
    pipe = pipeline("text-generation", model=model_path, tokenizer=model_path, device=0 if torch.cuda.is_available() else -1)
    result = pipe(request.text, max_new_tokens=50)
    return {"result": result[0]["generated_text"]}

@app.delete("/models/{model_id}")
def delete_model(model_id: str):
    """Delete a registered model."""
    model_path = os.path.join(MODELS_DIR, model_id)
    if os.path.exists(model_path):
        shutil.rmtree(model_path)
        return {"message": f"Model {model_id} deleted"}
    raise HTTPException(status_code=404, detail="Model not found")


@app.post("/ask")
async def ask_question(q: Query):
    init_rag_components()
    
    # Retrieve relevant documents
    query_embedding = EMBEDDING_MODEL.encode([q.question])
    distances, indices = VECTOR_INDEX.search(query_embedding.astype(np.float32), k=2)
    
    # Get retrieved documents
    retrieved_docs = [DOCUMENTS[i] for i in indices[0]]
    context = "\n".join(retrieved_docs)
    
    # Generate response using available model or default
    model_id = q.model_id or list_models()["models"][0] if list_models()["models"] else None
    
    if model_id and os.path.exists(os.path.join(MODELS_DIR, model_id)):
        model_path = os.path.join(MODELS_DIR, model_id)
        pipe = pipeline("text-generation", model=model_path, tokenizer=model_path, 
                       device=0 if torch.cuda.is_available() else -1)
        
        prompt = f"Context: {context}\n\nQuestion: {q.question}\n\nAnswer:"
        result = pipe(prompt, max_new_tokens=100, do_sample=True, temperature=0.7)
        reply = result[0]["generated_text"].split("Answer:")[-1].strip()
    else:
        # Fallback simple response
        reply = f"Based on the context: {context[:200]}... Here's a response to: {q.question}"
    
    return {"response": reply, "retrieved_docs": retrieved_docs}

class QuantizeRequest(BaseModel):
    model_id: str
    bits: int = 4  # 4 or 8
    new_model_id: str
    
@app.post("/models/quantize")
def quantize_model(request: QuantizeRequest):
    """Quantize a model for optimization."""
    model_path = os.path.join(MODELS_DIR, request.model_id)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=request.bits == 4,
        load_in_8bit=request.bits == 8,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    new_path = os.path.join(MODELS_DIR, request.new_model_id)
    model.save_pretrained(new_path)
    tokenizer.save_pretrained(new_path)
    return {"message": f"Quantized model saved as {request.new_model_id}"}

# def main():
#     print("Hello from rag-fastapi-kubernetes!")

# if __name__ == "__main__":
#     main()
