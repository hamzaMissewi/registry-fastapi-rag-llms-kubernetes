# RAG FastAPI Kubernetes Project Guide

## 🚀 Project Overview

This project implements a Retrieval-Augmented Generation (RAG) API using FastAPI, designed for deployment on Kubernetes. It provides endpoints for model management, inference, and RAG-powered question answering.

### Key Features

- **Model Management**: Download, register, and manage Hugging Face models
- **RAG Pipeline**: Semantic search with vector embeddings and generation
- **Quantization**: Model optimization with 4-bit/8-bit quantization
- **Kubernetes Ready**: Containerized deployment with auto-scaling
- **Vector Storage**: FAISS-based document indexing and retrieval

---

## 📋 Prerequisites

### Local Development

```bash
# Python 3.12+ required
python --version

# Docker & Docker Desktop (for local Kubernetes)
docker --version
docker info

# kubectl
kubectl version --client
```

### Required Python Packages

```bash
pip install fastapi uvicorn transformers torch pydantic
pip install sentence-transformers faiss-cpu numpy
pip install bitsandbytes accelerate
```

---

## 🛠️ Local Development Setup

### 1. Clone and Setup

```bash
cd RAG-fastapi-kubernetes
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Run the API Server

```bash
# Development mode with auto-reload
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 3. Access the API

- **API Root**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **OpenAPI Schema**: http://localhost:8000/openapi.json

---

## 🐳 Docker Deployment

### 1. Build Docker Image

```bash
docker build -t rag-fastapi-api .
```

### 2. Run Docker Container

```bash
# Basic run
docker run -p 8000:8000 -v $(pwd)/models:/app/models rag-fastapi-api

# With GPU support (NVIDIA)
docker run --gpus all -p 8000:8000 -v $(pwd)/models:/app/models rag-fastapi-api
```

### 3. Docker Compose (Optional)

```yaml
# docker-compose.yml
version: "3.8"
services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./vectors:/app/vectors
    environment:
      - CUDA_VISIBLE_DEVICES=0
```

---

## ☸️ Kubernetes Deployment

### 1. Setup Local Kubernetes

```bash
# Using Docker Desktop
# Enable Kubernetes in Docker Desktop settings

# Or using Minikube
minikube start
minikube addons enable ingress
```

### 2. Create Namespace

```bash
kubectl create namespace rag-api
kubectl config set-context --current --namespace=rag-api
```

### 3. Deploy Application

```bash
# Apply all configurations
kubectl apply -f config/

# Check deployment status
kubectl get pods -l app=reg-lm-api
kubectl get services
kubectl get hpa
```

### 4. Verify Deployment

```bash
# Port forward to local
kubectl port-forward service/reg-lm-api-service 8000:80

# Or get external IP (if using LoadBalancer)
kubectl get service reg-lm-api-service
```

---

## 📊 API Endpoints Usage

### Model Management

```bash
# List models
curl http://localhost:8000/models

# Create/Register a model
curl -X POST http://localhost:8000/models \
  -H "Content-Type: application/json" \
  -d '{"hf_model_name": "HuggingFaceTB/SmolLM-135M"}'

# Run inference
curl -X POST http://localhost:8000/inference \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!", "model_id": "SmolLM-135M"}'

# Delete a model
curl -X DELETE http://localhost:8000/models/SmolLM-135M
```

### RAG Pipeline

```bash
# Ask a question with RAG
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is FastAPI?", "model_id": "SmolLM-135M"}'

# Index documents
curl -X POST http://localhost:8000/rag/index \
  -H "Content-Type: application/json" \
  -d '{"documents": [{"content": "FastAPI is a modern web framework"}]}'

# Query with RAG
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is FastAPI?", "model_id": "SmolLM-135M", "top_k": 3}'
```

### Model Quantization

```bash
# Quantize a model
curl -X POST http://localhost:8000/models/quantize \
  -H "Content-Type: application/json" \
  -d '{"model_id": "SmolLM-135M", "bits": 4, "new_model_id": "SmolLM-135M-4bit"}'
```

---

## 🔍 Project Analysis

### Architecture Strengths

1. **Modular Design**: Separation of concerns between model management and RAG functionality
2. **Scalable Infrastructure**: Kubernetes deployment with auto-scaling
3. **Vector Storage**: Efficient FAISS-based semantic search
4. **Model Optimization**: Quantization support for resource efficiency

### Current Limitations

1. **Memory Usage**: Models loaded entirely in memory
2. **Single Point of Failure**: No distributed vector storage
3. **Limited Monitoring**: Basic health checks only
4. **Security**: No authentication/authorization

### Performance Considerations

- **Cold Start**: Model loading time on first request
- **Memory Pressure**: Multiple models loaded simultaneously
- **Vector Index Size**: Linear growth with document count

---

## 🚀 Optimization Strategies

### 1. Performance Optimizations

#### Model Loading

```python
# Implement model caching and lazy loading
class ModelCache:
    def __init__(self, max_models=3):
        self.cache = {}
        self.max_models = max_models

    def get_model(self, model_id):
        if model_id not in self.cache:
            self.load_model(model_id)
        return self.cache[model_id]
```

#### Batch Processing

```python
# Add batch inference endpoint
@app.post("/inference/batch")
def batch_inference(requests: List[InferenceRequest]):
    # Process multiple requests simultaneously
    pass
```

#### Async Operations

```python
# Make endpoints async for better concurrency
@app.post("/inference")
async def run_inference(request: InferenceRequest):
    # Async model loading and inference
    pass
```

### 2. Infrastructure Improvements

#### Distributed Vector Storage

```yaml
# Add Redis for vector caching
apiVersion: apps/v1
kind: Deployment
metadata:
  name: redis
spec:
  replicas: 1
  selector:
    matchLabels:
      app: redis
  template:
    metadata:
      labels:
        app: redis
    spec:
      containers:
        - name: redis
          image: redis:7-alpine
          ports:
            - containerPort: 6379
```

#### Model Storage Optimization

```yaml
# Use Persistent Volume Claims
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-storage
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 100Gi
  storageClassName: fast-ssd
```

### 3. Monitoring & Observability

#### Health Checks

```python
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": len(list_models()["models"]),
        "vector_index_size": get_vector_index_size()
    }
```

#### Metrics Collection

```python
from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter('requests_total', 'Total requests')
INFERENCE_TIME = Histogram('inference_seconds', 'Inference time')

@app.post("/inference")
@INFERENCE_TIME.time()
@REQUEST_COUNT.count_exceptions()
def run_inference(request: InferenceRequest):
    pass
```

### 4. Security Enhancements

#### API Authentication

```python
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer

security = HTTPBearer()

@app.post("/models")
def create_model(model: ModelCreate, token: str = Depends(security)):
    # Validate token
    pass
```

#### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/inference")
@limiter.limit("10/minute")
def run_inference(request: InferenceRequest):
    pass
```

---

## 🔧 Development Roadmap

### Phase 1: Core Improvements

- [ ] Add comprehensive error handling
- [ ] Implement request validation
- [ ] Add logging and monitoring
- [ ] Create unit tests

### Phase 2: Performance

- [ ] Model caching and lazy loading
- [ ] Batch processing endpoints
- [ ] Async operations
- [ ] Connection pooling

### Phase 3: Scalability

- [ ] Distributed vector storage
- [ ] Model versioning
- [ ] Horizontal scaling
- [ ] Load balancing

### Phase 4: Advanced Features

- [ ] Multi-modal support
- [ ] Custom embedding models
- [ ] Streaming responses
- [ ] Webhook integrations

---

## 📈 Monitoring & Maintenance

### Kubernetes Monitoring

```bash
# Check pod health
kubectl get pods -l app=reg-lm-api

# View logs
kubectl logs -f deployment/reg-lm-api

# Monitor resource usage
kubectl top pods -l app=reg-lm-api

# Check HPA status
kubectl get hpa reg-lm-api-hpa
```

### Performance Metrics

- **Response Time**: < 2s for inference
- **Memory Usage**: < 8GB per pod
- **CPU Usage**: < 70% threshold for scaling
- **Error Rate**: < 1%

### Backup Strategies

```bash
# Backup models
kubectl exec deployment/reg-lm-api -- tar czf /backup/models.tar.gz /app/models

# Backup vector index
kubectl exec deployment/reg-lm-api -- tar czf /backup/vectors.tar.gz /app/vectors
```

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Model Loading Errors

```bash
# Check model storage
kubectl exec deployment/reg-lm-api -- ls -la /app/models

# Check disk space
kubectl exec deployment/reg-lm-api -- df -h
```

#### 2. Memory Issues

```bash
# Check memory usage
kubectl top pods

# Restart deployment
kubectl rollout restart deployment/reg-lm-api
```

#### 3. Vector Index Issues

```bash
# Rebuild index
curl -X POST http://localhost:8000/rag/rebuild-index
```

### Debug Commands

```bash
# Port forward for debugging
kubectl port-forward service/reg-lm-api-service 8000:80

# Shell into container
kubectl exec -it deployment/reg-lm-api -- /bin/bash

# Check events
kubectl get events --sort-by=.metadata.creationTimestamp
```

---

## 📚 Additional Resources

### Documentation

- [FastAPI Official Docs](https://fastapi.tiangolo.com/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [FAISS Documentation](https://faiss.ai/)

### Best Practices

- [12-Factor App](https://12factor.net/)
- [Kubernetes Best Practices](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)
- [API Design Guidelines](https://restfulapi.net/)

---

## 🤝 Contributing

### Development Workflow

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

### Code Quality

- Use type hints
- Add docstrings
- Follow PEP 8
- Write unit tests

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

_Last Updated: January 2026_
