"""Load and validate export configuration from YAML files or CLI arguments."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"


@dataclass
class QuantizationConfig:
    """Parameters describing the AWQ quantization that was applied."""

    bits: int = 4
    group_size: int = 128
    zero_point: bool = True
    backend: str = "llm-awq"
    version: str = "gemv"


@dataclass
class UploadConfig:
    """Settings for uploading artifacts to the HuggingFace Hub."""

    weights_filename: str = "pytorch_model.bin"
    repo_type: str = "model"


@dataclass
class ExportConfig:
    """Complete configuration for the export workflow."""

    model_path: str = ""
    quantized_model_path: str = ""
    hub_repo_id: str = ""
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    upload: UploadConfig = field(default_factory=UploadConfig)

    def validate(self) -> None:
        """Raise ``ValueError`` if required fields are missing or invalid."""
        if not self.model_path:
            raise ValueError("model_path is required (path to original HF model)")
        if not self.quantized_model_path:
            raise ValueError("quantized_model_path is required (path to AWQ .pt checkpoint)")
        if not self.hub_repo_id:
            raise ValueError("hub_repo_id is required (e.g. 'username/model-name-awq')")

        quant_path = Path(self.quantized_model_path)
        if not quant_path.exists():
            raise FileNotFoundError(f"Quantized model not found: {quant_path}")

        if self.quantization.bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported bit width: {self.quantization.bits}")
        if self.quantization.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.quantization.group_size}")


def load_config(config_path: Optional[str] = None) -> ExportConfig:
    """Load configuration from a YAML file, falling back to defaults.

    Args:
        config_path: Path to a YAML config file. If ``None``, loads
            ``config/default.yaml``.

    Returns:
        Populated ``ExportConfig`` instance.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        logger.warning("Config file %s not found, using built-in defaults", path)
        return ExportConfig()

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    quant_raw = raw.get("quantization", {})
    upload_raw = raw.get("upload", {})

    return ExportConfig(
        model_path=raw.get("model_path", ""),
        quantized_model_path=raw.get("quantized_model_path", ""),
        hub_repo_id=raw.get("hub_repo_id", ""),
        quantization=QuantizationConfig(**quant_raw),
        upload=UploadConfig(**upload_raw),
    )
