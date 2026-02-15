"""Step 4: Upload quantized weight files to the HuggingFace Hub."""

from __future__ import annotations

import logging
from pathlib import Path

from huggingface_hub import HfApi

logger = logging.getLogger(__name__)


def upload_weights(
    quantized_model_path: str,
    hub_repo_id: str,
    weights_filename: str = "pytorch_model.bin",
    repo_type: str = "model",
) -> str:
    """Upload the quantized ``.pt`` checkpoint to the Hub repository.

    The file is stored under ``weights_filename`` (default
    ``pytorch_model.bin``) so that ``from_pretrained`` can locate it
    automatically.

    Args:
        quantized_model_path: Local path to the AWQ ``.pt`` checkpoint.
        hub_repo_id: Target Hub repository (e.g. ``"user/model-awq"``).
        weights_filename: Destination filename inside the Hub repo.
        repo_type: Repository type on the Hub (``"model"``).

    Returns:
        The URL of the uploaded file on the Hub.
    """
    path = Path(quantized_model_path)
    if not path.exists():
        raise FileNotFoundError(f"Quantized weights not found: {path}")

    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info("Uploading %s (%.1f MB) to %s/%s", path.name, size_mb, hub_repo_id, weights_filename)

    api = HfApi()
    url = api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=weights_filename,
        repo_id=hub_repo_id,
        repo_type=repo_type,
    )

    logger.info("Upload complete: %s", url)
    return url
