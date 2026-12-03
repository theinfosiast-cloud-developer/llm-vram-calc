# llm-vram-calc

Zero-dependency Python 3.9+ CLI for sizing local LLM GPU VRAM across weight quantization tiers (`FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `IQ3_XS`, `IQ2_XXS`), Grouped-Query Attention (GQA) vs. Multi-Head Latent Attention (MLA) KV-cache memory, GPU fit / PCIe spillover thresholds, and runnable **Ollama** and **`llama.cpp`** flags.

Prefer an interactive visual GPU tier & token-speed calculator? Use the companion browser tool and open benchmark dataset on The Infosiast:
- **Interactive Calculator & Hardware Guide:** [Running Local LLMs on Consumer Hardware in 2026](https://theinfosiast.com/running-local-llms-consumer-hardware-2026/)
- **Open LLM VRAM Matrix API (`CC-BY-4.0`, `CORS: *`):** [`https://theinfosiast.com/api/v1/llm-vram-matrix.json`](https://theinfosiast.com/api/v1/llm-vram-matrix.json)

## Features

- **Offline-First + Live API Sync (`--fetch-live`):** Ships with the built-in `2026.12` benchmark matrix (`1.5B` through `671B MoE`) and optionally pulls live updates from `/api/v1/llm-vram-matrix.json` with automatic offline fallback.
- **GQA & MLA KV-Cache Math:** Scales KV-cache across arbitrary context lengths (`8K`, `32K`, `128K`), batch sizes, and KV quantization (`fp16`, `q8_0`, `q4_0`), supporting both standard GQA and compressed MLA latent caches.
- **PCIe Spillover Guard & Runtime Flags:** Evaluates headroom against your `--vram-gb` budget, estimates optimal `-ngl` GPU offload layers, and prints copy-ready `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=...` and `llama-server` invocations.

## Quick Start

```bash
# List all built-in benchmark models
python llm_vram_calc.py --list-models

# Check DeepSeek-R1 14B at 32K context on a 12 GB GPU with Q8_0 KV-cache
python llm_vram_calc.py --model "DeepSeek-R1-Distill-Qwen-14B" --quant Q4_K_M --context 32768 --kv-quant q8_0 --vram-gb 12

# Sync live dataset from theinfosiast.com and emit JSON
python llm_vram_calc.py --fetch-live --model "Llama-3.1-8B" --vram-gb 8 --json

# Size a custom 24B GQA or MLA transformer directly
python llm_vram_calc.py --params-b 24 --layers 48 --kv-heads 8 --head-dim 128 --attention gqa --context 16384 --vram-gb 16
```

Or install locally as an editable console script:

```bash
pip install --no-build-isolation --no-deps -e .
llm-vram-calc --model "Gemma-3-27B" --vram-gb 24
```

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

## License & Author

Licensed under the **MIT License** (`LICENSE`).
Written and prepared by [Kshitij Gupta](https://www.linkedin.com/in/kshitij-gupta-855535134/) at [The Infosiast](https://theinfosiast.com/).
