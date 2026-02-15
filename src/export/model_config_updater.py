"""Step 3: Load original model config/tokenizer, attach AwqConfig, and push to Hub."""

from __future__ import annotations

import logging

from transformers import AutoConfig, AutoTokenizer, AwqConfig

logger = logging.getLogger(__name__)


def load_and_push_config_and_tokenizer(
    original_model_path: str,
    hub_repo_id: str,
    awq_config: AwqConfig,
) -> None:
    """Load config and tokenizer from the original model, attach quantization
    metadata, and push both to the HuggingFace Hub.

    Args:
        original_model_path: Local path or HF Hub ID of the original
            (unquantized) model.
        hub_repo_id: Target Hub repository (e.g. ``"user/model-awq"``).
        awq_config: The ``AwqConfig`` object to embed in the model config.
    """
    logger.info("Loading config from %s", original_model_path)
    config = AutoConfig.from_pretrained(original_model_path)
    config.quantization_config = awq_config

    logger.info("Loading tokenizer from %s", original_model_path)
    tokenizer = AutoTokenizer.from_pretrained(original_model_path)

    logger.info("Pushing config to %s", hub_repo_id)
    config.push_to_hub(hub_repo_id)

    logger.info("Pushing tokenizer to %s", hub_repo_id)
    tokenizer.push_to_hub(hub_repo_id)

    logger.info("Config and tokenizer pushed successfully")
