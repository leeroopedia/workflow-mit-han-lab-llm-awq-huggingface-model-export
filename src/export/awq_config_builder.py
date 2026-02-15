"""Step 2: Create an AwqConfig describing the quantization parameters."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from transformers import AwqConfig

if TYPE_CHECKING:
    from src.config.loader import QuantizationConfig

logger = logging.getLogger(__name__)


def build_awq_config(quant_cfg: QuantizationConfig) -> AwqConfig:
    """Construct a ``transformers.AwqConfig`` from export configuration.

    Args:
        quant_cfg: Quantization parameters (bits, group_size, etc.).

    Returns:
        An ``AwqConfig`` object that can be attached to a model's
        ``config.json`` so that HuggingFace Transformers can auto-detect
        and load the quantized model.
    """
    awq_config = AwqConfig(
        bits=quant_cfg.bits,
        group_size=quant_cfg.group_size,
        zero_point=quant_cfg.zero_point,
        backend=quant_cfg.backend,
        version=quant_cfg.version,
    )
    logger.info(
        "Built AwqConfig: bits=%d, group_size=%d, zero_point=%s, backend=%s, version=%s",
        quant_cfg.bits,
        quant_cfg.group_size,
        quant_cfg.zero_point,
        quant_cfg.backend,
        quant_cfg.version,
    )
    return awq_config
