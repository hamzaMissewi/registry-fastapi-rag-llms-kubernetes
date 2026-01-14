"""
🤖 Models Module - Advanced Model Management for RAG FastAPI Kubernetes

This module provides comprehensive model management capabilities including:
- Model registry and metadata management
- Dynamic model loading and caching
- Model versioning and lifecycle management
- Performance monitoring and optimization
- Support for multiple model types (generation, embedding, quantization)
"""

import os
import json
import hashlib
import asyncio
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from datetime import datetime
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer
import pickle
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    id: str
    name: str
    type: str  # 'generation', 'embedding', 'quantized'
    source: str  # 'huggingface', 'local', 'custom'
    path: str
    size_mb: float
    parameters: Optional[int] = None
    created_at: str
    last_used: Optional[str] = None
    usage_count: int = 0
    quantization_bits: Optional[int] = None
    device: str = "cpu"
    tags: List[str] = None
    description: str = ""
    performance_metrics: Dict[str, float] = None

class ModelRegistry:
    """Advanced model registry with caching and metadata management."""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.metadata_file = self.models_dir / "registry.json"
        self._cache: Dict[str, Any] = {}
        self._load_registry()
    
    def _load_registry(self):
        """Load model registry from disk."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                    # Convert loaded data to ModelMetadata objects
                    for model_id, metadata in data.items():
                        self._cache[model_id] = ModelMetadata(**metadata)
                logger.info(f"📚 Loaded {len(self._cache)} models from registry")
            except Exception as e:
                logger.error(f"❌ Error loading registry: {e}")
                self._cache = {}
        else:
            self._cache = {}
            self._save_registry()
    
    def _save_registry(self):
        """Save model registry to disk."""
        try:
            # Convert ModelMetadata objects to dictionaries
            data = {model_id: asdict(metadata) for model_id, metadata in self._cache.items()}
            with open(self.metadata_file, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info("💾 Registry saved to disk")
        except Exception as e:
            logger.error(f"❌ Error saving registry: {e}")
    
    def register_model(self, 
                   model_id: str, 
                   name: str,
                   model_type: str,
                   source: str = "huggingface",
                   path: Optional[str] = None,
                   parameters: Optional[int] = None,
                   quantization_bits: Optional[int] = None,
                   tags: Optional[List[str]] = None,
                   description: str = "") -> bool:
        """Register a new model in the registry."""
        if model_id in self._cache:
            logger.warning(f"⚠️ Model {model_id} already exists")
            return False
        
        # Determine path if not provided
        if path is None:
            path = str(self.models_dir / model_id)
        
        # Calculate model size
        size_mb = self._calculate_model_size(path)
        
        metadata = ModelMetadata(
            id=model_id,
            name=name,
            type=model_type,
            source=source,
            path=path,
            size_mb=size_mb,
            parameters=parameters,
            created_at=datetime.now().isoformat(),
            quantization_bits=quantization_bits,
            tags=tags or [],
            description=description
        )
        
        self._cache[model_id] = metadata
        self._save_registry()
        logger.info(f"✅ Registered model: {model_id}")
        return True
    
    def _calculate_model_size(self, model_path: str) -> float:
        """Calculate model size in MB."""
        try:
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(model_path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.isfile(filepath):
                        total_size += os.path.getsize(filepath)
            return total_size / (1024 * 1024)  # Convert to MB
        except Exception:
            return 0.0
    
    def get_model(self, model_id: str) -> Optional[ModelMetadata]:
        """Get model metadata by ID."""
        return self._cache.get(model_id)
    
    def list_models(self, 
                  model_type: Optional[str] = None,
                  tags: Optional[List[str]] = None) -> List[ModelMetadata]:
        """List models with optional filtering."""
        models = list(self._cache.values())
        
        if model_type:
            models = [m for m in models if m.type == model_type]
        
        if tags:
            models = [m for m in models if any(tag in m.tags for tag in tags)]
        
        return models
    
    def update_usage(self, model_id: str):
        """Update model usage statistics."""
        if model_id in self._cache:
            model = self._cache[model_id]
            model.last_used = datetime.now().isoformat()
            model.usage_count += 1
            self._save_registry()
            logger.info(f"📊 Updated usage for {model_id}")
    
    def get_registry_stats(self) -> Dict[str, Any]:
        """Get registry statistics."""
        models = list(self._cache.values())
        total_size = sum(m.size_mb for m in models)
        type_counts = {}
        for model in models:
            type_counts[model.type] = type_counts.get(model.type, 0) + 1
        
        return {
            "total_models": len(models),
            "total_size_mb": total_size,
            "type_distribution": type_counts,
            "most_used": max(models, key=lambda m: m.usage_count).id if models else None
        }

class ModelManager:
    """Advanced model manager with loading, caching, and optimization."""
    
    def __init__(self, models_dir: str = "models", max_cache_size: int = 3):
        self.registry = ModelRegistry(models_dir)
        self.models_dir = Path(models_dir)
        self.max_cache_size = max_cache_size
        self._loaded_models: Dict[str, Any] = {}
        self._model_locks: Dict[str, asyncio.Lock] = {}
    
    async def load_model(self, model_id: str, device: str = "auto") -> Optional[Any]:
        """Load model with caching and async support."""
        # Check cache first
        if model_id in self._loaded_models:
            logger.info(f"🎯 Cache hit for model: {model_id}")
            return self._loaded_models[model_id]
        
        # Get model metadata
        metadata = self.registry.get_model(model_id)
        if not metadata:
            logger.error(f"❌ Model {model_id} not found in registry")
            return None
        
        # Implement cache size limit
        if len(self._loaded_models) >= self.max_cache_size:
            # Remove least recently used model
            lru_model = min(
                self._loaded_models.items(),
                key=lambda x: self.registry.get_model(x[0]).last_used or ""
            )
            del self._loaded_models[lru_model[0]]
            logger.info(f"🗑️ Evicted model from cache: {lru_model[0]}")
        
        try:
            # Load model based on type
            if metadata.type == "generation":
                model = await self._load_generation_model(model_id, metadata.path, device)
            elif metadata.type == "embedding":
                model = await self._load_embedding_model(model_id, metadata.path)
            else:
                logger.error(f"❌ Unsupported model type: {metadata.type}")
                return None
            
            # Cache the loaded model
            self._loaded_models[model_id] = model
            self.registry.update_usage(model_id)
            
            logger.info(f"🚀 Loaded model: {model_id} on {device}")
            return model
            
        except Exception as e:
            logger.error(f"❌ Error loading model {model_id}: {e}")
            return None
    
    async def _load_generation_model(self, model_id: str, model_path: str, device: str):
        """Load text generation model."""
        device_to_use = device
        if device == "auto":
            device_to_use = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load in thread pool for non-blocking I/O
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: pipeline(
                "text-generation",
                model=model_path,
                device=device_to_use,
                torch_dtype=torch.float16 if device_to_use == "cuda" else torch.float32
            )
        )
    
    async def _load_embedding_model(self, model_id: str, model_path: str):
        """Load embedding model."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: SentenceTransformer(model_path)
        )
    
    def unload_model(self, model_id: str):
        """Unload model from cache."""
        if model_id in self._loaded_models:
            del self._loaded_models[model_id]
            logger.info(f"🗑️ Unloaded model: {model_id}")
    
    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded models."""
        return list(self._loaded_models.keys())
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "loaded_models": len(self._loaded_models),
            "max_cache_size": self.max_cache_size,
            "cache_usage_ratio": len(self._loaded_models) / self.max_cache_size,
            "loaded_model_ids": list(self._loaded_models.keys())
        }

class ModelOptimizer:
    """Model optimization utilities."""
    
    @staticmethod
    def calculate_model_hash(model_path: str) -> str:
        """Calculate SHA-256 hash of model directory."""
        hash_sha256 = hashlib.sha256()
        for root, dirs, files in os.walk(model_path):
            for filename in files:
                filepath = os.path.join(root, filename)
                if os.path.isfile(filepath):
                    with open(filepath, 'rb') as f:
                        hash_sha256.update(f.read())
        return hash_sha256.hexdigest()
    
    @staticmethod
    def estimate_memory_usage(model_metadata: ModelMetadata) -> Dict[str, float]:
        """Estimate memory usage for a model."""
        base_memory = {
            "generation": 500.0,  # MB for small generation models
            "embedding": 1000.0,  # MB for embedding models
            "quantized": 250.0   # MB for quantized models
        }
        
        # Adjust based on parameters
        if model_metadata.parameters:
            param_factor = model_metadata.parameters / 1000.0  # Normalize to billions
            base_memory[model_metadata.type] *= (1 + param_factor * 0.5)
        
        # Apply quantization reduction
        if model_metadata.quantization_bits:
            reduction_factor = model_metadata.quantization_bits / 16.0  # 16-bit baseline
            base_memory[model_metadata.type] *= reduction_factor
        
        return {
            "estimated_memory_mb": base_memory.get(model_metadata.type, 0),
            "confidence": 0.8  # 80% confidence in estimate
        }
    
    @staticmethod
    def suggest_optimization(model_metadata: ModelMetadata) -> List[str]:
        """Suggest optimizations for a model."""
        suggestions = []
        
        if model_metadata.type == "generation" and not model_metadata.quantization_bits:
            suggestions.append("Consider 4-bit or 8-bit quantization to reduce memory usage")
        
        if model_metadata.size_mb > 2000:
            suggestions.append("Large model detected, consider model pruning or distillation")
        
        if model_metadata.usage_count > 100 and "cached" not in model_metadata.tags:
            suggestions.append("Frequently used model - add to cache for faster loading")
        
        if model_metadata.device == "cpu" and torch.cuda.is_available():
            suggestions.append("GPU available - consider GPU acceleration for better performance")
        
        return suggestions

# Global instances
model_registry = ModelRegistry()
model_manager = ModelManager()

# Convenience functions
def register_huggingface_model(hf_model_name: str, 
                           model_type: str = "generation",
                           description: str = "") -> bool:
    """Register a Hugging Face model."""
    model_id = hf_model_name.split("/")[-1]
    return model_registry.register_model(
        model_id=model_id,
        name=hf_model_name,
        model_type=model_type,
        source="huggingface",
        description=description
    )

def get_model_info(model_id: str) -> Optional[Dict[str, Any]]:
    """Get comprehensive model information."""
    metadata = model_registry.get_model(model_id)
    if not metadata:
        return None
    
    return {
        "metadata": asdict(metadata),
        "memory_estimate": ModelOptimizer.estimate_memory_usage(metadata),
        "optimizations": ModelOptimizer.suggest_optimization(metadata),
        "is_loaded": model_id in model_manager.get_loaded_models()
    }

def list_available_models(filter_type: Optional[str] = None) -> Dict[str, Any]:
    """List available models with detailed information."""
    models = model_registry.list_models(model_type=filter_type)
    return {
        "models": [asdict(m) for m in models],
        "count": len(models),
        "registry_stats": model_registry.get_registry_stats(),
        "cache_stats": model_manager.get_cache_stats()
    }

# CLI utilities
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Management CLI")
    parser.add_argument("action", choices=["list", "register", "info", "stats"])
    parser.add_argument("--model-id", help="Model ID for specific actions")
    parser.add_argument("--name", help="Model name for registration")
    parser.add_argument("--type", choices=["generation", "embedding"], default="generation")
    parser.add_argument("--description", default="", help="Model description")
    
    args = parser.parse_args()
    
    if args.action == "list":
        models = list_available_models()
        print(f"📚 Found {models['count']} models:")
        for model in models["models"]:
            print(f"  • {model['id']} ({model['type']}) - {model['name']}")
    
    elif args.action == "register" and args.name:
        success = register_huggingface_model(args.name, args.type, args.description)
        if success:
            print(f"✅ Registered model: {args.name}")
        else:
            print(f"❌ Failed to register model: {args.name}")
    
    elif args.action == "info" and args.model_id:
        info = get_model_info(args.model_id)
        if info:
            print(f"📊 Model Information for {args.model_id}:")
            print(json.dumps(info, indent=2))
        else:
            print(f"❌ Model {args.model_id} not found")
    
    elif args.action == "stats":
        stats = model_registry.get_registry_stats()
        cache_stats = model_manager.get_cache_stats()
        print("📈 Registry Statistics:")
        print(json.dumps({**stats, **cache_stats}, indent=2))