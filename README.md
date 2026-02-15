# AWQ HuggingFace Model Export

> Convert AWQ-quantized LLM checkpoints to HuggingFace-compatible format and publish them to the HuggingFace Hub.

## Overview

### What is this?

This workflow takes a quantized language model checkpoint produced by [AWQ (Activation-aware Weight Quantization)](https://github.com/mit-han-lab/llm-awq) and packages it into the standard HuggingFace model format. The result is a Hub repository that anyone can load with a single `from_pretrained()` call.

### Why use this?

AWQ produces compact INT4 model checkpoints, but they are stored as raw `.pt` files that aren't directly compatible with the HuggingFace ecosystem. Without this workflow, users would need to manually construct the correct `config.json` with quantization metadata, copy tokenizer files, and upload everything by hand. This workflow automates the entire process, ensuring the exported model integrates seamlessly with HuggingFace Transformers (>= 4.34), vLLM, TGI, and other tools that support the AWQ format.

### When to use this?

Use this workflow when you have:

- A `.pt` checkpoint from the AWQ quantization pipeline and want to share it publicly or within your organization
- A quantized model that needs to work with HuggingFace-native inference backends (vLLM, TGI, Transformers pipelines)
- Multiple quantized model variants to publish in a consistent, discoverable format

**Example use cases:**

- Publishing a Llama-2-7B AWQ-quantized model to the Hub for community use
- Distributing quantized models across your team via private Hub repos
- Making AWQ models available for vLLM or TGI serving deployments

---

## Quick Start

### Prerequisites

- Python 3.10+
- HuggingFace account with a [write-access token](https://huggingface.co/settings/tokens)
- An AWQ-quantized `.pt` checkpoint (produced by `llm-awq`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mit-han-lab-llm-awq-huggingface-model-export.git
cd workflow-mit-han-lab-llm-awq-huggingface-model-export
pip install -r requirements.txt
```

### Authentication

Log in to HuggingFace before running the export:

```bash
huggingface-cli login
```

### Basic Usage

```bash
python scripts/export_to_hub.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --quantized_model_path ./llama-2-7b-awq.pt \
    --hub_repo_id your-username/llama-2-7b-awq
```

After export, anyone can load the model with:

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("your-username/llama-2-7b-awq")
```

---

## Project Structure

```
workflow-mit-han-lab-llm-awq-huggingface-model-export/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default quantization and upload settings
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── loader.py             # YAML config loading and validation
│   ├── export/
│   │   ├── __init__.py
│   │   ├── awq_config_builder.py # Build AwqConfig metadata object
│   │   ├── model_config_updater.py # Load config/tokenizer and push to Hub
│   │   └── weight_uploader.py    # Upload .pt weights via HfApi
│   └── verification/
│       ├── __init__.py
│       └── hub_checker.py        # Verify exported Hub repo integrity
├── scripts/
│   ├── export_to_hub.py          # Main export entry point
│   └── verify_export.py          # Post-export verification
└── tests/
    ├── __init__.py
    └── test_config.py            # Unit tests for configuration
```

**Why this structure?** This is a model export/distribution pipeline with a clear linear flow (configure → export → verify). The `src/export/` directory separates each pipeline stage into its own module, while `src/verification/` isolates the post-export check. The `scripts/` directory provides CLI entry points. This separation makes each step independently testable and reusable.

---

## Configuration

### CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path or Hub ID of the original (unquantized) model | *required* |
| `--quantized_model_path` | Local path to the AWQ `.pt` checkpoint | *required* |
| `--hub_repo_id` | Target Hub repository (e.g. `user/model-awq`) | *required* |
| `--bits` | Quantization bit width | `4` |
| `--group_size` | Quantization group size | `128` |
| `--no_zero_point` | Use symmetric quantization (disable zero-point) | `false` |
| `--backend` | AWQ backend identifier | `llm-awq` |
| `--version` | GEMM kernel variant | `gemv` |
| `--weights_filename` | Filename for weights in the Hub repo | `pytorch_model.bin` |

### YAML Config

Default parameters can also be set in `config/default.yaml`:

```yaml
quantization:
  bits: 4
  group_size: 128
  zero_point: true
  backend: "llm-awq"
  version: "gemv"

upload:
  weights_filename: "pytorch_model.bin"
  repo_type: "model"
```

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 — Authenticate with HuggingFace Hub**

```bash
huggingface-cli login
# Enter your write-access token when prompted
```

**Step 2 — Run the export**

```bash
python scripts/export_to_hub.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --quantized_model_path /path/to/llama-2-7b-w4-g128.pt \
    --hub_repo_id your-username/llama-2-7b-awq \
    --bits 4 \
    --group_size 128
```

The script will:
1. Create an `AwqConfig` with your quantization parameters
2. Load the original model's `config.json` and attach the AWQ metadata
3. Push `config.json` and tokenizer files to the Hub
4. Upload the quantized weights as `pytorch_model.bin`

**Step 3 — Verify the export**

```bash
python scripts/verify_export.py \
    --hub_repo_id your-username/llama-2-7b-awq \
    --expected_bits 4
```

### Advanced Options

**Symmetric quantization** (no zero-point):

```bash
python scripts/export_to_hub.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --quantized_model_path ./model.pt \
    --hub_repo_id your-username/model-awq \
    --no_zero_point
```

**Custom weights filename** (e.g. for safetensors):

```bash
python scripts/export_to_hub.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --quantized_model_path ./model.safetensors \
    --hub_repo_id your-username/model-awq \
    --weights_filename model.safetensors
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

- [llm-awq](https://github.com/mit-han-lab/llm-awq) — Original AWQ quantization library by MIT Han Lab
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) — Research paper
- [HuggingFace AWQ Integration](https://huggingface.co/docs/transformers/main/en/quantization/awq) — Transformers documentation for AWQ support

---

## License

This project follows the license of the original [llm-awq](https://github.com/mit-han-lab/llm-awq) repository. See the original repository for details.
