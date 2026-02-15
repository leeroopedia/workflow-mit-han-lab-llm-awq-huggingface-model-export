"""Step 5: Verify that the exported Hub repository is loadable."""

from __future__ import annotations

import logging

from huggingface_hub import HfApi, hf_hub_url
from transformers import AutoConfig

logger = logging.getLogger(__name__)


def verify_hub_repo(hub_repo_id: str, expected_bits: int = 4) -> bool:
    """Check that the Hub repository contains the expected artifacts and that
    the config includes a valid ``quantization_config``.

    Args:
        hub_repo_id: Hub repository to verify (e.g. ``"user/model-awq"``).
        expected_bits: Expected quantization bit width.

    Returns:
        ``True`` if verification passes.

    Raises:
        RuntimeError: If any verification check fails.
    """
    api = HfApi()

    # Check that required files exist
    logger.info("Listing files in %s", hub_repo_id)
    files = api.list_repo_files(repo_id=hub_repo_id, repo_type="model")
    required = {"config.json", "pytorch_model.bin"}
    missing = required - set(files)
    if missing:
        raise RuntimeError(f"Missing files in Hub repo: {missing}")
    logger.info("Found required files: %s", required)

    # Check that config has quantization_config
    logger.info("Loading config from Hub to verify quantization_config")
    config = AutoConfig.from_pretrained(hub_repo_id)
    quant_cfg = getattr(config, "quantization_config", None)
    if quant_cfg is None:
        raise RuntimeError("config.json is missing 'quantization_config'")

    # AwqConfig stores values as a dict or object depending on transformers version
    if hasattr(quant_cfg, "bits"):
        bits = quant_cfg.bits
    elif isinstance(quant_cfg, dict):
        bits = quant_cfg.get("bits")
    else:
        bits = None

    if bits != expected_bits:
        raise RuntimeError(
            f"Expected quantization bits={expected_bits}, got bits={bits}"
        )

    logger.info("Verification passed: %s has valid AWQ config (bits=%d)", hub_repo_id, expected_bits)
    return True
