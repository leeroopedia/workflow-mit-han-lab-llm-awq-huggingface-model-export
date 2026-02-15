#!/usr/bin/env python3
"""
Verify that an exported AWQ model on the HuggingFace Hub is valid.

Checks:
  - Required files exist (config.json, pytorch_model.bin)
  - config.json contains quantization_config with expected bit width

Usage:
    python scripts/verify_export.py --hub_repo_id username/model-awq
    python scripts/verify_export.py --hub_repo_id username/model-awq --expected_bits 4
    python scripts/verify_export.py --help
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.verification.hub_checker import verify_hub_repo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--hub_repo_id",
        type=str,
        required=True,
        help="HuggingFace Hub repo to verify (e.g. 'username/model-awq')",
    )
    parser.add_argument(
        "--expected_bits",
        type=int,
        default=4,
        help="Expected quantization bit width (default: 4)",
    )
    args = parser.parse_args()

    logger.info("Verifying Hub repository: %s", args.hub_repo_id)

    try:
        verify_hub_repo(args.hub_repo_id, expected_bits=args.expected_bits)
        logger.info("All checks passed.")
    except RuntimeError as exc:
        logger.error("Verification failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
