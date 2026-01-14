"""
🔧 Utilities Module - Common utilities for RAG FastAPI Kubernetes

This module provides utility functions for:
- Configuration management
- Logging setup
- Performance monitoring
- Health checks
- File operations
- System information
"""

import os
import json
import logging
import time
import psutil
import asyncio
from typing import Dict, Any, Optional, List
from pathlib import Path
from datetime import datetime
import hashlib
import torch

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/app.log')
    ]
)
logger = logging.getLogger(__name__)

class ConfigManager:
    """Advanced configuration management with environment support."""
    
    def __init__(self, config_file: str = "config/models.yaml"):
        self.config_file = Path(config_file)
        self._config: Dict[str, Any] = {}
        self._load_config()
    
    def _load_config(self):
        """Load configuration from YAML file and environment variables."""
        # Load from YAML if exists
        if self.config_file.exists():
            try:
                import yaml
                with open(self.config_file, 'r') as f:
                    self._config = yaml.safe_load(f) or {}
                logger.info(f"📄 Loaded config from {self.config_file}")
            except Exception as e:
                logger.error(f"❌ Error loading config: {e}")
                self._config = {}
        
        # Override with environment variables
        env_overrides = {
            'MODELS_DIR': os.getenv('MODELS_DIR', 'models'),
            'VECTORS_DIR': os.getenv('VECTORS_DIR', 'vectors'),
            'LOG_LEVEL': os.getenv('LOG_LEVEL', 'INFO'),
            'MAX_WORKERS': int(os.getenv('MAX_WORKERS', '4')),
            'MODEL_CACHE_SIZE': int(os.getenv('MODEL_CACHE_SIZE', '3')),
            'ENABLE_METRICS': os.getenv('ENABLE_METRICS', 'true').lower() == 'true',
            'CUDA_VISIBLE_DEVICES': os.getenv('CUDA_VISIBLE_DEVICES', '0'),
        }
        
        self._config.update(env_overrides)
        logger.info("🔧 Configuration loaded with environment overrides")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self._config.get(key, default)
    
    def get_all(self) -> Dict[str, Any]:
        """Get all configuration."""
        return self._config.copy()
    
    def update(self, key: str, value: Any):
        """Update configuration value."""
        self._config[key] = value
        logger.info(f"📝 Updated config: {key} = {value}")

class PerformanceMonitor:
    """Performance monitoring and metrics collection."""
    
    def __init__(self):
        self.start_time = time.time()
        self.request_count = 0
        self.response_times: List[float] = []
        self.error_count = 0
    
    def start_request(self):
        """Start timing a request."""
        self.request_count += 1
    
    def end_request(self, response_time: float, success: bool = True):
        """End timing a request."""
        self.response_times.append(response_time)
        if not success:
            self.error_count += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if not self.response_times:
            return {"error": "No data collected"}
        
        avg_response_time = sum(self.response_times) / len(self.response_times)
        uptime = time.time() - self.start_time
        
        return {
            "uptime_seconds": uptime,
            "total_requests": self.request_count,
            "error_count": self.error_count,
            "avg_response_time_ms": avg_response_time * 1000,
            "max_response_time_ms": max(self.response_times) * 1000,
            "min_response_time_ms": min(self.response_times) * 1000,
            "requests_per_second": self.request_count / uptime if uptime > 0 else 0,
            "error_rate": (self.error_count / self.request_count) * 100 if self.request_count > 0 else 0
        }
    
    def reset(self):
        """Reset performance metrics."""
        self.start_time = time.time()
        self.request_count = 0
        self.response_times = []
        self.error_count = 0

class SystemInfo:
    """System information and health checks."""
    
    @staticmethod
    def get_system_info() -> Dict[str, Any]:
        """Get comprehensive system information."""
        return {
            "cpu_count": psutil.cpu_count(),
            "memory_total_gb": psutil.virtual_memory().total / (1024**3),
            "memory_available_gb": psutil.virtual_memory().available / (1024**3),
            "disk_usage_percent": psutil.disk_usage('/').percent,
            "python_version": f"{psutil.sys.version_info.major}.{psutil.sys.version_info.minor}.{psutil.sys.version_info.micro}",
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpu_memory_total": torch.cuda.get_device_properties(0).total_memory / (1024**2) if torch.cuda.is_available() else 0,
        }
    
    @staticmethod
    def check_disk_space(path: str, required_mb: float = 1000) -> Dict[str, Any]:
        """Check disk space for a given path."""
        try:
            stat = os.statvfs(path)
            free_space_mb = (stat.f_bavail * stat.f_frsize) / (1024 * 1024)
            total_space_mb = (stat.f_blocks * stat.f_frsize) / (1024 * 1024)
            
            return {
                "path": path,
                "free_space_mb": free_space_mb,
                "total_space_mb": total_space_mb,
                "required_mb": required_mb,
                "sufficient": free_space_mb >= required_mb,
                "usage_percent": ((total_space_mb - free_space_mb) / total_space_mb) * 100
            }
        except Exception as e:
            return {"error": str(e), "path": path}
    
    @staticmethod
    def check_memory_usage() -> Dict[str, Any]:
        """Check current memory usage."""
        memory = psutil.virtual_memory()
        return {
            "total_gb": memory.total / (1024**3),
            "available_gb": memory.available / (1024**3),
            "used_gb": memory.used / (1024**3),
            "usage_percent": memory.percent,
            "available_for_models_gb": memory.available / (1024**3) * 0.8  # 80% available for models
        }

class FileManager:
    """Advanced file management utilities."""
    
    @staticmethod
    def ensure_directory(path: str, description: str = "directory") -> bool:
        """Ensure directory exists, create if necessary."""
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            logger.info(f"📁 Ensured {description}: {path}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to create {description} {path}: {e}")
            return False
    
    @staticmethod
    def calculate_file_hash(filepath: str) -> str:
        """Calculate SHA-256 hash of a file."""
        hash_sha256 = hashlib.sha256()
        try:
            with open(filepath, 'rb') as f:
                hash_sha256.update(f.read())
            return hash_sha256.hexdigest()
        except Exception as e:
            logger.error(f"❌ Error calculating hash for {filepath}: {e}")
            return ""
    
    @staticmethod
    def get_directory_size(path: str) -> Dict[str, Any]:
        """Get directory size statistics."""
        try:
            total_size = 0
            file_count = 0
            for dirpath, dirnames, filenames in os.walk(path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.isfile(filepath):
                        total_size += os.path.getsize(filepath)
                        file_count += 1
            
            return {
                "path": path,
                "total_size_mb": total_size / (1024 * 1024),
                "file_count": file_count,
                "size_human": FileManager._format_bytes(total_size)
            }
        except Exception as e:
            return {"error": str(e), "path": path}
    
    @staticmethod
    def _format_bytes(bytes_size: int) -> str:
        """Format bytes in human readable format."""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_size < 1024.0:
                return f"{bytes_size:.2f} {unit}"
            bytes_size /= 1024.0
            if bytes_size < 1024.0:
                return f"{bytes_size:.2f} {unit}"
            bytes_size /= 1024.0
            if bytes_size < 1024.0:
                return f"{bytes_size:.2f} {unit}"
            bytes_size /= 1024.0
        return f"{bytes_size:.2f} PB"

class HealthChecker:
    """Health check utilities for the application."""
    
    def __init__(self):
        self.checks = {}
    
    def add_check(self, name: str, check_func):
        """Add a health check function."""
        self.checks[name] = check_func
    
    async def run_health_checks(self) -> Dict[str, Any]:
        """Run all registered health checks."""
        results = {}
        
        for name, check_func in self.checks.items():
            try:
                if asyncio.iscoroutinefunction(check_func):
                    result = await check_func()
                else:
                    result = check_func()
                results[name] = {
                    "status": "healthy" if result.get("healthy", False) else "unhealthy",
                    "details": result,
                    "timestamp": datetime.now().isoformat()
                }
            except Exception as e:
                results[name] = {
                    "status": "error",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }
        
        return results
    
    @staticmethod
    def check_models_directory() -> Dict[str, Any]:
        """Check models directory health."""
        models_dir = Path("models")
        if not models_dir.exists():
            return {"healthy": False, "reason": "Models directory does not exist"}
        
        try:
            model_files = list(models_dir.glob("*"))
            return {
                "healthy": True,
                "model_count": len(model_files),
                "models": [f.name for f in model_files],
                "total_size_mb": sum(f.stat().st_size for f in model_files if f.is_file()) / (1024 * 1024)
            }
        except Exception as e:
            return {"healthy": False, "error": str(e)}
    
    @staticmethod
    def check_vector_index() -> Dict[str, Any]:
        """Check vector index health."""
        vectors_dir = Path("vectors")
        index_file = vectors_dir / "faiss_index"
        
        if not index_file.exists():
            return {"healthy": False, "reason": "Vector index does not exist"}
        
        try:
            index_size = index_file.stat().st_size
            texts_file = vectors_dir / "texts.pkl"
            texts_exists = texts_file.exists()
            
            return {
                "healthy": True,
                "index_size_mb": index_size / (1024 * 1024),
                "texts_file_exists": texts_exists,
                "last_modified": datetime.fromtimestamp(index_file.stat().st_mtime).isoformat()
            }
        except Exception as e:
            return {"healthy": False, "error": str(e)}
    
    @staticmethod
    def check_memory_usage() -> Dict[str, Any]:
        """Check memory usage."""
        memory = psutil.virtual_memory()
        usage_percent = memory.percent
        
        return {
            "healthy": usage_percent < 90,
            "usage_percent": usage_percent,
            "available_gb": memory.available / (1024**3),
            "warning_threshold": 90,
            "critical_threshold": 95
        }

# Global instances
config_manager = ConfigManager()
performance_monitor = PerformanceMonitor()
health_checker = HealthChecker()

# Add default health checks
health_checker.add_check("models_directory", HealthChecker.check_models_directory)
health_checker.add_check("vector_index", HealthChecker.check_vector_index)
health_checker.add_check("memory_usage", HealthChecker.check_memory_usage)

# Convenience functions
def get_config() -> ConfigManager:
    """Get global configuration manager."""
    return config_manager

def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor."""
    return performance_monitor

def get_health_checker() -> HealthChecker:
    """Get global health checker."""
    return health_checker

def setup_logging(log_level: str = "INFO"):
    """Setup logging with specified level."""
    logging.getLogger().setLevel(getattr(logging, log_level.upper()))
    logger.info(f"📝 Logging level set to {log_level}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG FastAPI Utilities")
    parser.add_argument("action", choices=["system-info", "health-check", "config-test"])
    parser.add_argument("--config", default="config/models.yaml", help="Configuration file path")
    
    args = parser.parse_args()
    
    if args.action == "system-info":
        info = SystemInfo.get_system_info()
        print("🖥 System Information:")
        print(json.dumps(info, indent=2))
    
    elif args.action == "health-check":
        import asyncio
        async def run_checks():
            results = await health_checker.run_health_checks()
            print("🏥 Health Check Results:")
            print(json.dumps(results, indent=2))
        
        asyncio.run(run_checks())
    
    elif args.action == "config-test":
        test_config = ConfigManager(args.config)
        print("⚙️ Configuration Test:")
        print(json.dumps(test_config.get_all(), indent=2))
