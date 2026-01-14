# 🚀 RAG FastAPI Kubernetes - Mini Language Model Registry API

## 📋 Project Overview

This project implements a comprehensive **Registry API (Reg API)** for managing and deploying **Mini Language Models (Mini LMs)** with advanced **Retrieval-Augmented Generation (RAG)** capabilities. Mini LMs are compact, efficient models designed for resource-constrained environments while maintaining high performance.

### 🎯 Key Features

- **🤖 Model Management**: Download, register, and manage Hugging Face models
- **🧠 RAG Pipeline**: Semantic search with vector embeddings and generation
- **⚡ High Performance**: FastAPI endpoints with async support
- **🐳 Container Ready**: Docker-optimized for production deployment
- **☸️ Kubernetes Native**: Auto-scaling and orchestration support
- **📊 Quantization**: 4-bit/8-bit model optimization
- **🔍 Vector Search**: FAISS-based document indexing and retrieval

### 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FastAPI      │    │   RAG Pipeline  │    │  Kubernetes     │
│   Server       │◄──►│   with FAISS    │◄──►│  Cluster       │
│                │    │   & Embeddings  │    │                │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Models       │    │   Vectors      │    │   Monitoring    │
│   Storage     │    │   Storage      │    │   & Logs       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🛠️ Supported Models

### Text Generation Models

- **SmolLM Series**: 135M, 360M, 1.7B parameters
- **GPT-2 Small**: 124M parameters
- **DistilGPT-2**: 82M parameters
- **Custom Models**: Any Hugging Face causal LM

### Embedding Models

- **all-MiniLM-L6-v2**: 384-dimensional embeddings
- **sentence-transformers**: Various sizes and specializations

## 📦 Installation & Setup

### Prerequisites

```bash
# System Requirements
Python 3.12+ (latest stable)
Docker Desktop 4.0+ (for local Kubernetes)
kubectl 1.28+
8GB+ RAM (16GB+ recommended)
10GB+ free disk space

# Optional
NVIDIA GPU with CUDA 12.0+
Hugging Face Pro account (for private models)
```

### Quick Start

```bash
# 1. Clone Repository
git clone <repository-url>
cd RAG-fastapi-kubernetes

# 2. Create Virtual Environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# 3. Install Dependencies
pip install -r requirements.txt

# 4. Start API Server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Dependencies

```bash
# Core Requirements
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.5.0
transformers>=4.36.0
torch>=2.1.0

# RAG & Vector Storage
sentence-transformers>=2.2.0
faiss-cpu>=1.7.0
numpy>=1.24.0

# Optimization & Quantization
bitsandbytes>=0.41.0
accelerate>=0.25.0

# Development
pytest>=7.4.0
black>=23.0.0
mypy>=1.7.0
```

## 🚀 API Endpoints

### Model Management

#### Register New Model

```bash
curl -X POST http://localhost:8000/models \
  -H "Content-Type: application/json" \
  -d '{
    "hf_model_name": "HuggingFaceTB/SmolLM-135M"
  }'
```

#### List Models

```bash
curl http://localhost:8000/models
```

#### Run Inference

```bash
curl -X POST http://localhost:8000/inference \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The future of AI is",
    "model_id": "SmolLM-135M"
  }'
```

#### Delete Model

```bash
curl -X DELETE http://localhost:8000/models/SmolLM-135M
```

### RAG Pipeline

#### Ask Question with RAG

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Retrieval-Augmented Generation?",
    "model_id": "SmolLM-135M"
  }'
```

#### Index Documents

```bash
curl -X POST http://localhost:8000/rag/index \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {"content": "RAG combines retrieval and generation"},
      {"content": "Vector databases enable semantic search"}
    ]
  }'
```

#### Query with Custom RAG

```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does RAG work?",
    "model_id": "SmolLM-135M",
    "top_k": 3
  }'
```

### Model Optimization

#### Quantize Model

```bash
curl -X POST http://localhost:8000/models/quantize \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "SmolLM-135M",
    "bits": 4,
    "new_model_id": "SmolLM-135M-4bit"
  }'
```

## 🐳 Docker Deployment

### Build Image

```bash
# Standard Build
docker build -t rag-fastapi-api .

# GPU Support Build
docker build -f Dockerfile.gpu -t rag-fastapi-api:gpu .
```

### Run Container

```bash
# CPU Only
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/vectors:/app/vectors \
  rag-fastapi-api

# GPU Support
docker run --gpus all \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  rag-fastapi-api:gpu
```

### Docker Compose

```yaml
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
    deploy:
      resources:
        limits:
          memory: 8G
          cpus: "4"
        reservations:
          memory: 4G
          cpus: "2"
```

## ☸️ Kubernetes Deployment

### Prerequisites

```bash
# Local Development
minikube start
minikube addons enable ingress

# Or Docker Desktop with Kubernetes enabled
# Settings → Kubernetes → Enable Kubernetes
```

### Deploy Application

```bash
# Create Namespace
kubectl create namespace rag-api

# Deploy All Resources
kubectl apply -f config/ -n rag-api

# Check Deployment
kubectl get pods -n rag-api
kubectl get services -n rag-api
kubectl get hpa -n rag-api
```

### Access Services

```bash
# Port Forward (Local Testing)
kubectl port-forward service/reg-lm-api-service 8000:80 -n rag-api

# External Access (Cloud)
kubectl get service reg-lm-api-service -n rag-api
# Use the EXTERNAL-IP provided
```

### Scaling Configuration

```yaml
# Horizontal Pod Autoscaler
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: reg-lm-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: reg-lm-api
  minReplicas: 1
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
```

## 📊 Monitoring & Observability

### Health Checks

```bash
# API Health
curl http://localhost:8000/health

# Kubernetes Health
kubectl get pods -n rag-api
kubectl describe pod <pod-name> -n rag-api
```

### Metrics Collection

```bash
# Resource Usage
kubectl top pods -n rag-api
kubectl top nodes

# Logs
kubectl logs -f deployment/reg-lm-api -n rag-api
```

### Performance Monitoring

```python
# Built-in Metrics
GET /metrics
{
  "models_loaded": 3,
  "requests_total": 1250,
  "avg_response_time": 1.2,
  "vector_index_size": 1000
}
```

## 🔧 Configuration

### Environment Variables

```bash
# Model Storage
export MODELS_DIR="/app/models"
export VECTORS_DIR="/app/vectors"

# Performance
export MAX_WORKERS=4
export MODEL_CACHE_SIZE=3
export EMBEDDING_BATCH_SIZE=32

# GPU Settings
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST="8.0"
```

### Model Configuration

```python
# config/models.yaml
models:
  SmolLM-135M:
    path: "models/SmolLM-135M"
    type: "generation"
    quantized: false
    max_tokens: 512

  all-MiniLM-L6-v2:
    path: "models/all-MiniLM-L6-v2"
    type: "embedding"
    dimensions: 384
```

## 🧪 Testing

### Unit Tests

```bash
# Run All Tests
pytest tests/ -v

# Coverage Report
pytest tests/ --cov=main --cov-report=html

# Performance Tests
pytest tests/performance/ -v
```

### Load Testing

```bash
# Install Locust
pip install locust

# Run Load Test
locust -f tests/load_test.py --host=http://localhost:8000
```

### API Testing

```bash
# Using FastAPI's Test Client
python -m pytest tests/test_api.py

# Manual Testing with httpie
http POST localhost:8000/inference text="Hello world" model_id="SmolLM-135M"
```

## 🚀 Performance Optimization

### Model Caching

```python
# Implement LRU Cache for Models
from functools import lru_cache

@lru_cache(maxsize=3)
def get_model(model_id: str):
    return pipeline("text-generation", model=model_id)
```

### Batch Processing

```python
# Batch Inference Endpoint
@app.post("/inference/batch")
async def batch_inference(requests: List[InferenceRequest]):
    results = await asyncio.gather(*[
        run_single_inference(req) for req in requests
    ])
    return {"results": results}
```

### Async Operations

```python
# Async Model Loading
async def load_model_async(model_path: str):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, load_model_sync, model_path)
```

## 🔒 Security Best Practices

### API Security

```python
# Rate Limiting
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/inference")
@limiter.limit("10/minute")
async def run_inference(request: InferenceRequest):
    pass

# Authentication
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer

security = HTTPBearer()

async def verify_token(token: str = Depends(security)):
    # Validate JWT token
    pass
```

### Kubernetes Security

```yaml
# Network Policies
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: rag-api-netpol
spec:
  podSelector:
    matchLabels:
      app: reg-lm-api
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: ingress-nginx
```

## 🐛 Troubleshooting

### Common Issues

#### Model Loading Errors

```bash
# Check Model Storage
kubectl exec deployment/reg-lm-api -- ls -la /app/models

# Check Memory Usage
kubectl top pods -n rag-api

# Restart Deployment
kubectl rollout restart deployment/reg-lm-api -n rag-api
```

#### Performance Issues

```bash
# Check Resource Limits
kubectl describe pod <pod-name> -n rag-api

# Scale Up
kubectl scale deployment reg-lm-api --replicas=3 -n rag-api

# Check Logs
kubectl logs -f deployment/reg-lm-api -n rag-api --tail=100
```

#### Vector Index Issues

```bash
# Rebuild Index
curl -X POST http://localhost:8000/rag/rebuild-index

# Check Vector Storage
kubectl exec deployment/reg-lm-api -- ls -la /app/vectors
```

## 📈 Production Deployment

### Cloud Providers

#### Google Kubernetes Engine (GKE)

```bash
# Create Cluster
gcloud container clusters create rag-api-cluster \
  --num-nodes=3 \
  --machine-type=n1-standard-4 \
  --region=us-central1

# Deploy
kubectl apply -f config/ -n rag-api
```

#### Azure Kubernetes Service (AKS)

```bash
# Create Cluster
az aks create --resource-group rag-api-rg \
  --name rag-api-cluster \
  --node-count=3 \
  --node-vm-size=Standard_D4s_v3

# Deploy
kubectl apply -f config/ -n rag-api
```

#### Amazon EKS

```bash
# Create Cluster
eksctl create cluster --name rag-api-cluster \
  --region us-west-2 \
  --nodegroup-name standard-workers \
  --node-type t3.medium \
  --nodes 3

# Deploy
kubectl apply -f config/ -n rag-api
```

### Production Checklist

- [ ] Enable HTTPS with TLS certificates
- [ ] Set up monitoring and alerting
- [ ] Configure backup strategies
- [ ] Implement rate limiting
- [ ] Add authentication/authorization
- [ ] Set up log aggregation
- [ ] Configure auto-scaling policies
- [ ] Test disaster recovery procedures

## 🤝 Contributing

### Development Workflow

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open Pull Request

### Code Standards

- Follow PEP 8 style guidelines
- Add type hints for all functions
- Include docstrings with examples
- Write unit tests for new features
- Keep functions small and focused

### Testing Requirements

```bash
# Pre-commit Hooks
pre-commit install

# Run Tests
pytest tests/ -v --cov=main

# Code Formatting
black main.py tests/
mypy main.py
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for pre-trained models
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
- [FAISS](https://faiss.ai/) for vector similarity search
- [Kubernetes](https://kubernetes.io/) for orchestration

---

## 📞 Support

- 📧 Email: support@example.com
- 💬 Discord: [Join our community](https://discord.gg/example)
- 📖 Documentation: [Full Docs](https://docs.example.com)
- 🐛 Issues: [GitHub Issues](https://github.com/example/issues)

---

_Built with ❤️ for the AI community_
