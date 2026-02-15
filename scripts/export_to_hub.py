#!/usr/bin/env python3
"""
Export an AWQ-quantized model to the HuggingFace Hub.

This script runs the full export pipeline:
  1. Build an AwqConfig from quantization parameters
  2. Load and update the model configuration with AWQ metadata
  3. Push config and tokenizer to the Hub
  4. Upload quantized weights

Usage:
    python scripts/export_to_hub.py \
        --model_path meta-llama/Llama-2-7b-hf \
        --quantized_model_path ./llama-2-7b-awq.pt \
        --hub_repo_id username/llama-2-7b-awq

    python scripts/export_to_hub.py \
        --model_path meta-llama/Llama-2-7b-hf \
        --quantized_model_path ./llama-2-7b-awq.pt \
        --hub_repo_id username/llama-2-7b-awq \
        --bits 4 --group_size 128 --no_zero_point

    python scripts/export_to_hub.py --help
"""

import argparse
import logging
import os
import sys

# Restrict to single GPU (matches upstream convention)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config.loader import ExportConfig, QuantizationConfig, UploadConfig
from src.export.awq_config_builder import build_awq_config
from src.export.model_config_updater import load_and_push_config_and_tokenizer
from src.export.weight_uploader import upload_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path or HF Hub ID of the original (unquantized) model",
    )
    parser.add_argument(
        "--quantized_model_path",
        type=str,
        required=True,
        help="Local path to the AWQ-quantized .pt checkpoint",
    )
    parser.add_argument(
        "--hub_repo_id",
        type=str,
        required=True,
        help="Target HuggingFace Hub repo (e.g. 'username/model-awq')",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        help="Quantization bit width (default: 4)",
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=128,
        help="Quantization group size (default: 128)",
    )
    parser.add_argument(
        "--no_zero_point",
        action="store_true",
        help="Disable zero-point (use symmetric quantization)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="llm-awq",
        help="AWQ backend identifier (default: llm-awq)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="gemv",
        help="GEMM kernel variant (default: gemv)",
    )
    parser.add_argument(
        "--weights_filename",
        type=str,
        default="pytorch_model.bin",
        help="Filename for weights in the Hub repo (default: pytorch_model.bin)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = ExportConfig(
        model_path=args.model_path,
        quantized_model_path=args.quantized_model_path,
        hub_repo_id=args.hub_repo_id,
        quantization=QuantizationConfig(
            bits=args.bits,
            group_size=args.group_size,
            zero_point=not args.no_zero_point,
            backend=args.backend,
            version=args.version,
        ),
        upload=UploadConfig(
            weights_filename=args.weights_filename,
        ),
    )
    config.validate()

    logger.info("Starting AWQ HuggingFace Model Export")
    logger.info("  Original model : %s", config.model_path)
    logger.info("  Quantized ckpt : %s", config.quantized_model_path)
    logger.info("  Hub repo       : %s", config.hub_repo_id)

    # Step 2: Build AwqConfig
    awq_config = build_awq_config(config.quantization)

    # Step 3: Push config and tokenizer
    load_and_push_config_and_tokenizer(
        original_model_path=config.model_path,
        hub_repo_id=config.hub_repo_id,
        awq_config=awq_config,
    )

    # Step 4: Upload weights
    upload_weights(
        quantized_model_path=config.quantized_model_path,
        hub_repo_id=config.hub_repo_id,
        weights_filename=config.upload.weights_filename,
        repo_type=config.upload.repo_type,
    )

    logger.info("Export complete! Model available at: https://huggingface.co/%s", config.hub_repo_id)


if __name__ == "__main__":
    main()
