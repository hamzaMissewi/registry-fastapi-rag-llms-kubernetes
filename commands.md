# 🚀 RAG FastAPI Kubernetes - Complete Deployment Commands

## 📋 Phase 1: Environment Setup

### Python Virtual Environment
```bash
# Option 1: Using venv (Traditional)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Option 2: Using uv (Modern & Faster)
uv init
uv add fastapi uvicorn transformers torch pydantic
uv add sentence-transformers faiss-cpu numpy
uv add bitsandbytes accelerate
uv add pytest black mypy  # Development dependencies

# Option 3: Using pip (Fallback)
pip install fastapi uvicorn transformers torch pydantic
pip install sentence-transformers faiss-cpu numpy
pip install bitsandbytes accelerate
```

### Environment Verification
```bash
# Verify Python version
python --version  # Should be 3.12+

# Verify installations
python -c "import fastapi, transformers, torch; print('✅ All core dependencies installed')"

# Check GPU support (if available)
python -c "import torch; print(f'🔥 CUDA Available: {torch.cuda.is_available()}')"
```

## 🐳 Phase 2: Docker Build & Push

### Build Docker Image
```bash
# Standard CPU Build
docker build -t rag-fastapi-api:latest .

# GPU-enabled Build
docker build -f Dockerfile.gpu -t rag-fastapi-api:gpu .

# Multi-platform Build (for production)
docker buildx build --platform linux/amd64,linux/arm64 -t your-dockerhub-username/rag-api:latest .
```

### Local Testing
```bash
# Run container locally for testing
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/vectors:/app/vectors \
  --name rag-api-test \
  rag-fastapi-api:latest

# Test API endpoints
curl http://localhost:8000/
curl http://localhost:8000/docs
```

### Docker Hub Operations
```bash
# Login to Docker Hub
docker login

# Tag image for repository
docker tag rag-fastapi-api:latest your-dockerhub-username/rag-api:latest

# Push to Docker Hub
docker push your-dockerhub-username/rag-api:latest

# Push GPU version
docker push your-dockerhub-username/rag-api:gpu
```

## ☸️ Phase 3: Kubernetes Deployment

### Prerequisites Setup
```bash
# Install kubectl (if not installed)
# Linux: curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
# Mac: brew install kubectl
# Windows: choco install kubernetes-cli

# Verify kubectl installation
kubectl version --client

# Setup local cluster (choose one)
minikube start                    # Option 1: Minikube
kind create cluster            # Option 2: Kind
docker desktop enable kubernetes   # Option 3: Docker Desktop
```

### Create Kubernetes Namespace
```bash
# Create dedicated namespace
kubectl create namespace rag-api

# Set default namespace
kubectl config set-context --current --namespace=rag-api

# Verify namespace
kubectl get namespaces
```

### Deploy Application
```bash
# Apply all configurations
kubectl apply -f config/deployment.yaml -f config/service.yaml -f config/hpa.yaml -n rag-api

# Apply individual resources
kubectl apply -f config/deployment.yaml -n rag-api
kubectl apply -f config/service.yaml -n rag-api
kubectl apply -f config/hpa.yaml -n rag-api

# Verify deployment
kubectl get all -n rag-api
```

## 🔍 Phase 4: Verification & Access

### Check Deployment Status
```bash
# Check pod status
kubectl get pods -n rag-api -w

# Check services
kubectl get services -n rag-api

# Check HPA status
kubectl get hpa -n rag-api

# Detailed pod information
kubectl describe pod -l app=reg-lm-api -n rag-api
```

### Access Application
```bash
# Option 1: Port Forward (Local Testing)
kubectl port-forward service/reg-lm-api-service 8000:80 -n rag-api

# Option 2: NodePort (if configured)
kubectl get service reg-lm-api-service -n rag-api
# Access via http://<node-ip>:<node-port>

# Option 3: LoadBalancer (Cloud)
kubectl get service reg-lm-api-service -n rag-api
# Access via http://<external-ip>:80

# Option 4: Ingress (Advanced)
kubectl get ingress -n rag-api
# Access via configured domain
```

### Test Deployed API
```bash
# Test basic endpoints
curl http://localhost:8000/
curl http://localhost:8000/docs
curl http://localhost:8000/models

# Test inference (requires model)
curl -X POST http://localhost:8000/models \
  -H "Content-Type: application/json" \
  -d '{"hf_model_name": "HuggingFaceTB/SmolLM-135M"}'

# Test RAG functionality
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

## 📊 Phase 5: Monitoring & Management

### Resource Monitoring
```bash
# Real-time monitoring
kubectl top pods -n rag-api
kubectl top nodes

# Resource usage details
kubectl describe pod -l app=reg-lm-api -n rag-api

# Events monitoring
kubectl get events -n rag-api --sort-by=.metadata.creationTimestamp
```

### Log Management
```bash
# Stream logs
kubectl logs -f deployment/reg-lm-api -n rag-api

# Logs from specific pod
kubectl logs -f <pod-name> -n rag-api

# Previous container logs
kubectl logs deployment/reg-lm-api -n rag-api --previous

# Logs with tail limit
kubectl logs deployment/reg-lm-api -n rag-api --tail=100
```

### Scaling Operations
```bash
# Manual scaling
kubectl scale deployment reg-lm-api --replicas=3 -n rag-api

# Check HPA activity
kubectl describe hpa reg-lm-api-hpa -n rag-api

# Auto-scaling test
# Generate load to trigger HPA scaling
kubectl apply -f load-test.yaml -n rag-api
```

## 🔧 Phase 6: Configuration Management

### Environment Variables
```bash
# Set environment variables in deployment
kubectl set env deployment/reg-lm-api MODELS_DIR=/app/models -n rag-api
kubectl set env deployment/reg-lm-api VECTORS_DIR=/app/vectors -n rag-api
kubectl set env deployment/reg-lm-api LOG_LEVEL=info -n rag-api

# Update multiple environment variables
kubectl set env deployment/reg-lm-api \
  MODELS_DIR=/app/models \
  VECTORS_DIR=/app/vectors \
  MAX_WORKERS=4 \
  -n rag-api
```

## 🚨 Phase 7: Troubleshooting Commands

### Common Issues & Solutions
```bash
# Pod not starting
kubectl describe pod -l app=reg-lm-api -n rag-api
kubectl logs deployment/reg-lm-api -n rag-api

# Image pull issues
kubectl get events -n rag-api --field-selector type=Warning
kubectl describe pod -l app=reg-lm-api -n rag-api | grep -i image

# Service connectivity issues
kubectl get endpoints -n rag-api
kubectl describe service reg-lm-api-service -n rag-api

# Resource constraints
kubectl top pods -n rag-api
kubectl describe node <node-name>

# HPA not working
kubectl describe hpa reg-lm-api-hpa -n rag-api
kubectl get metrics.server
```

### Recovery Commands
```bash
# Restart deployment
kubectl rollout restart deployment/reg-lm-api -n rag-api

# Rollback to previous version
kubectl rollout undo deployment/reg-lm-api -n rag-api

# Scale to zero (emergency stop)
kubectl scale deployment reg-lm-api --replicas=0 -n rag-api

# Clean restart
kubectl delete deployment reg-lm-api -n rag-api
kubectl apply -f config/deployment.yaml -n rag-api
```

## 📝 Quick Reference

### Essential Commands
```bash
# Quick deployment sequence
kubectl create namespace rag-api
kubectl apply -f config/ -n rag-api
kubectl port-forward service/reg-lm-api-service 8000:80 -n rag-api

# Quick status check
kubectl get pods,services,hpa -n rag-api

# Quick logs
kubectl logs -f deployment/reg-lm-api -n rag-api
```

### URLs & Endpoints
- **API Documentation**: http://localhost:8000/docs
- **OpenAPI Schema**: http://localhost:8000/openapi.json
- **Health Check**: http://localhost:8000/health
- **Metrics**: http://localhost:8000/metrics

---

*Last Updated: January 2026*

