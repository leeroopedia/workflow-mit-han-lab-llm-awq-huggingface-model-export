"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.config.loader import ExportConfig, QuantizationConfig, UploadConfig, load_config


def test_default_quantization_config():
    cfg = QuantizationConfig()
    assert cfg.bits == 4
    assert cfg.group_size == 128
    assert cfg.zero_point is True
    assert cfg.backend == "llm-awq"
    assert cfg.version == "gemv"


def test_export_config_validate_missing_model_path():
    cfg = ExportConfig(quantized_model_path="/tmp/fake.pt", hub_repo_id="user/repo")
    with pytest.raises(ValueError, match="model_path"):
        cfg.validate()


def test_export_config_validate_missing_hub_repo():
    cfg = ExportConfig(model_path="meta-llama/Llama-2-7b-hf", quantized_model_path="/tmp/fake.pt")
    with pytest.raises(ValueError, match="hub_repo_id"):
        cfg.validate()


def test_export_config_validate_missing_quantized_path():
    cfg = ExportConfig(model_path="meta-llama/Llama-2-7b-hf", hub_repo_id="user/repo")
    with pytest.raises(ValueError, match="quantized_model_path"):
        cfg.validate()


def test_export_config_validate_file_not_found():
    cfg = ExportConfig(
        model_path="meta-llama/Llama-2-7b-hf",
        quantized_model_path="/nonexistent/path.pt",
        hub_repo_id="user/repo",
    )
    with pytest.raises(FileNotFoundError):
        cfg.validate()


def test_export_config_validate_invalid_bits():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        cfg = ExportConfig(
            model_path="meta-llama/Llama-2-7b-hf",
            quantized_model_path=f.name,
            hub_repo_id="user/repo",
            quantization=QuantizationConfig(bits=5),
        )
        with pytest.raises(ValueError, match="bit width"):
            cfg.validate()


def test_load_config_from_yaml():
    data = {
        "model_path": "my-org/my-model",
        "quantized_model_path": "/tmp/model.pt",
        "hub_repo_id": "my-org/my-model-awq",
        "quantization": {"bits": 4, "group_size": 64},
        "upload": {"weights_filename": "model.safetensors"},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        cfg = load_config(f.name)

    assert cfg.model_path == "my-org/my-model"
    assert cfg.quantization.group_size == 64
    assert cfg.upload.weights_filename == "model.safetensors"


def test_load_config_missing_file():
    cfg = load_config("/nonexistent/config.yaml")
    assert cfg.model_path == ""
    assert cfg.quantization.bits == 4
