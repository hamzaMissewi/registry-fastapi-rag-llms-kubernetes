"""
🧪 Tests for Models Module - Comprehensive test suite for model management

Tests cover:
- Model registry operations
- Model loading and caching
- Configuration management
- Performance monitoring
- Health checks
- Error handling
"""

import pytest
import asyncio
import tempfile
import shutil
from pathlib import Path
import json
import os

from models import (
    ModelRegistry, ModelManager, ModelMetadata, 
    model_registry, model_manager, ModelOptimizer
)
from utils import ConfigManager, SystemInfo, HealthChecker

class TestModelRegistry:
    """Test cases for ModelRegistry class."""
    
    def setup_method(self):
        """Setup for test methods."""
        self.temp_dir = tempfile.mkdtemp()
        self.registry = ModelRegistry(self.temp_dir)
    
    def teardown_method(self):
        """Cleanup after test methods."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_register_model(self):
        """Test model registration."""
        # Test successful registration
        assert self.registry.register_model(
            model_id="test-model",
            name="Test Model",
            model_type="generation",
            description="Test model for unit testing"
        ) == True
        
        # Test duplicate registration
        assert not self.registry.register_model(
            model_id="test-model",
            name="Test Model",
            model_type="generation"
        )
        
        # Verify model exists in registry
        metadata = self.registry.get_model("test-model")
        assert metadata is not None
        assert metadata.id == "test-model"
        assert metadata.name == "Test Model"
        assert metadata.type == "generation"
    
    def test_list_models(self):
        """Test model listing."""
        # Add test models
        self.registry.register_model("model1", "Model 1", "generation")
        self.registry.register_model("model2", "Model 2", "embedding")
        self.registry.register_model("model3", "Model 3", "quantized", quantization_bits=4)
        
        # Test listing all models
        all_models = self.registry.list_models()
        assert len(all_models) == 3
        
        # Test filtering by type
        gen_models = self.registry.list_models(model_type="generation")
        assert len(gen_models) == 2
        
        embed_models = self.registry.list_models(model_type="embedding")
        assert len(embed_models) == 1
        
        # Test filtering by tags
        tagged_models = self.registry.list_models(tags=["test"])
        assert len(tagged_models) == 0
    
    def test_update_usage(self):
        """Test usage tracking."""
        self.registry.register_model("usage-test", "Usage Test", "generation")
        
        # Check initial usage
        metadata = self.registry.get_model("usage-test")
        assert metadata.usage_count == 0
        
        # Update usage
        self.registry.update_usage("usage-test")
        
        # Check updated usage
        updated_metadata = self.registry.get_model("usage-test")
        assert updated_metadata.usage_count == 1
        assert updated_metadata.last_used is not None
    
    def test_registry_stats(self):
        """Test registry statistics."""
        # Add test models
        self.registry.register_model("stats1", "Stats Model 1", "generation")
        self.registry.register_model("stats2", "Stats Model 2", "embedding")
        
        stats = self.registry.get_registry_stats()
        assert stats["total_models"] == 2
        assert "generation" in stats["type_distribution"]
        assert "embedding" in stats["type_distribution"]
        assert stats["total_size_mb"] >= 0

class TestModelManager:
    """Test cases for ModelManager class."""
    
    def setup_method(self):
        """Setup async test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = ModelManager(self.temp_dir)
    
    def teardown_method(self):
        """Cleanup async test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @pytest.mark.asyncio
    async def test_load_model(self):
        """Test async model loading."""
        # Create a mock model file
        model_dir = Path(self.temp_dir) / "test-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "generation"}')
        
        # Test loading non-existent model
        result = await self.manager.load_model("non-existent")
        assert result is None
        
        # Test loading existing model
        # Note: This would require actual model files for full testing
        # For now, we test the caching mechanism
        
        # Test cache empty initially
        assert len(self.manager.get_loaded_models()) == 0
        
        # Test cache management
        cache_stats = self.manager.get_cache_stats()
        assert cache_stats["loaded_models"] == 0
        assert cache_stats["max_cache_size"] == 3
    
    def test_unload_model(self):
        """Test model unloading."""
        # This test would require actual model loading
        # For now, we test the mechanism
        loaded_models = self.manager.get_loaded_models()
        
        # Test unloading non-existent model
        self.manager.unload_model("non-existent")
        # Should not raise error
        
        # Test cache stats
        cache_stats = self.manager.get_cache_stats()
        assert cache_stats["loaded_models"] == len(loaded_models)

class TestModelOptimizer:
    """Test cases for ModelOptimizer class."""
    
    def test_calculate_model_hash(self):
        """Test model hash calculation."""
        # Create temporary test file
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            test_content = "test model content"
            f.write(test_content)
            f.flush()
            
            # Calculate hash
            hash1 = ModelOptimizer.calculate_model_hash(f.name)
            hash2 = ModelOptimizer.calculate_model_hash(f.name)
            
            # Hashes should be identical
            assert hash1 == hash2
            assert len(hash1) == 64  # SHA-256 hex length
        
        # Cleanup
        os.unlink(f.name)
    
    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        # Test generation model
        gen_metadata = ModelMetadata(
            id="test-gen",
            name="Test Gen Model",
            type="generation",
            parameters=1000000000,  # 1B parameters
            size_mb=2000.0
        )
        
        gen_memory = ModelOptimizer.estimate_memory_usage(gen_metadata)
        assert gen_memory["estimated_memory_mb"] > 1000  # Should be significant
        
        # Test embedding model
        embed_metadata = ModelMetadata(
            id="test-embed",
            name="Test Embed Model",
            type="embedding",
            parameters=None,
            size_mb=500.0
        )
        
        embed_memory = ModelOptimizer.estimate_memory_usage(embed_metadata)
        assert embed_memory["estimated_memory_mb"] > 500
        
        # Test quantized model
        quant_metadata = ModelMetadata(
            id="test-quant",
            name="Test Quant Model",
            type="quantized",
            parameters=1000000000,
            quantization_bits=4,
            size_mb=1000.0
        )
        
        quant_memory = ModelOptimizer.estimate_memory_usage(quant_metadata)
        assert quant_memory["estimated_memory_mb"] < gen_memory["estimated_memory_mb"]
    
    def test_suggest_optimization(self):
        """Test optimization suggestions."""
        # Large unquantized model
        large_metadata = ModelMetadata(
            id="large-model",
            name="Large Model",
            type="generation",
            parameters=8000000000,  # 8B parameters
            size_mb=16000.0,
            usage_count=150
        )
        
        suggestions = ModelOptimizer.suggest_optimization(large_metadata)
        assert "quantization" in " ".join(suggestions).lower()
        assert "pruning" in " ".join(suggestions).lower()
        
        # Small quantized model
        small_quant_metadata = ModelMetadata(
            id="small-quant",
            name="Small Quant Model",
            type="quantized",
            parameters=135000000,
            quantization_bits=4,
            size_mb=250.0,
            tags=["cached", "optimized"]
        )
        
        suggestions = ModelOptimizer.suggest_optimization(small_quant_metadata)
        # Should not suggest quantization (already quantized)
        assert not any("quantization" in s.lower() for s in suggestions)

class TestConfigManager:
    """Test cases for ConfigManager class."""
    
    def setup_method(self):
        """Setup config test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_file = Path(self.temp_dir) / "test_config.yaml"
        self.config_file.write_text("""
models:
  test-model:
    name: "Test Model"
    type: "generation"
    parameters: 135000000
""")
    
    def teardown_method(self):
        """Cleanup config test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_load_config(self):
        """Test configuration loading."""
        config = ConfigManager(str(self.config_file))
        
        # Test default values
        assert config.get("MODELS_DIR") == "models"
        assert config.get("MAX_WORKERS") == 4
        
        # Test loaded values
        all_config = config.get_all()
        assert "test-model" in str(all_config)
    
    def test_environment_override(self):
        """Test environment variable overrides."""
        # Set environment variable
        os.environ["TEST_OVERRIDE"] = "test_value"
        
        config = ConfigManager(str(self.config_file))
        assert config.get("TEST_OVERRIDE") == "test_value"
        
        # Cleanup
        del os.environ["TEST_OVERRIDE"]

class TestHealthChecker:
    """Test cases for HealthChecker class."""
    
    @pytest.mark.asyncio
    async def test_health_checks(self):
        """Test health check functionality."""
        checker = HealthChecker()
        
        # Test with non-existent directory
        with tempfile.TemporaryDirectory() as temp_dir:
            non_existent = str(Path(temp_dir) / "non_existent")
            
            # Override models directory for testing
            original_models_dir = os.environ.get("MODELS_DIR", "models")
            os.environ["MODELS_DIR"] = non_existent
            
            try:
                results = await checker.run_health_checks()
                
                # Should have unhealthy status for models directory
                assert results["models_directory"]["status"] == "unhealthy"
                assert "does not exist" in results["models_directory"]["reason"]
                
            finally:
                # Restore original environment
                os.environ["MODELS_DIR"] = original_models_dir

# Pytest fixtures
@pytest.fixture
def temp_models_dir():
    """Provide temporary models directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture
def sample_model_metadata():
    """Provide sample model metadata for testing."""
    return ModelMetadata(
        id="test-model",
        name="Test Model",
        type="generation",
        source="huggingface",
        path="test/path",
        size_mb=500.0,
        parameters=135000000,
        description="Test model for unit testing"
    )

if __name__ == "__main__":
    pytest.main([__file__])
