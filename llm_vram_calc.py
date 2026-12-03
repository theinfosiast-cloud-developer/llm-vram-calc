#!/usr/bin/env python3
"""Zero-dependency Local LLM GPU VRAM, GQA/MLA KV-Cache & Runtime Flags CLI.

Calculates quantized weight memory, Grouped-Query Attention (GQA) or Multi-Head
Latent Attention (MLA) KV-cache usage, GPU fit/PCIe spillover guidance, and
ready-to-run Ollama / llama.cpp flags.

Supports --fetch-live against the open CC-BY-4.0 JSON matrix at:
https://theinfosiast.com/api/v1/llm-vram-matrix.json
with a complete built-in offline fallback dataset.

Companion CLI to:
https://theinfosiast.com/running-local-llms-consumer-hardware-2026/

License: MIT
Author: Kshitij Gupta (https://theinfosiast.com/about-us/)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

__version__ = "1.0.0"
LIVE_API_URL = "https://theinfosiast.com/api/v1/llm-vram-matrix.json"
CANONICAL_GUIDE_URL = "https://theinfosiast.com/running-local-llms-consumer-hardware-2026/"

KV_QUANT_BYTES: Dict[str, float] = {
    "fp16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

# Built-in offline fallback mirroring https://theinfosiast.com/api/v1/llm-vram-matrix.json (schema 2026.12)
# enriched with default layer counts and Ollama tags for runtime flag generation.
OFFLINE_DATASET: Dict[str, Any] = {
    "schema_version": "2026.12",
    "dataset_id": "llm-vram-matrix",
    "license": "CC-BY-4.0",
    "canonical_guide_url": CANONICAL_GUIDE_URL,
    "quantization_bpp": {
        "FP16": 2.00,
        "Q8_0": 1.06,
        "Q5_K_M": 0.72,
        "Q4_K_M": 0.61,
        "IQ3_XS": 0.44,
        "IQ2_XXS": 0.26,
    },
    "models": [
        {
            "model": "DeepSeek-R1-Distill-Qwen-1.5B",
            "params_b": 1.78,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 1.12,
            "q8_0_weights_gb": 1.89,
            "kv_cache_8k_fp16_gb": 0.22,
            "kv_cache_32k_fp16_gb": 0.88,
            "min_vram_tier_gb": 4,
            "recommended_runtime": "llama.cpp / Ollama",
        },
        {
            "model": "DeepSeek-R1-Distill-Qwen-7B",
            "params_b": 7.6,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 4.7,
            "q8_0_weights_gb": 8.1,
            "kv_cache_8k_fp16_gb": 0.45,
            "kv_cache_32k_fp16_gb": 1.79,
            "min_vram_tier_gb": 8,
            "rtx_4070_est_tok_s": 78,
        },
        {
            "model": "Llama-3.1-8B-Instruct",
            "params_b": 8.03,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 4.92,
            "q8_0_weights_gb": 8.54,
            "kv_cache_8k_fp16_gb": 1.07,
            "kv_cache_32k_fp16_gb": 4.29,
            "min_vram_tier_gb": 8,
            "rtx_4070_est_tok_s": 74,
        },
        {
            "model": "DeepSeek-R1-Distill-Qwen-14B",
            "params_b": 14.8,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 9.0,
            "q8_0_weights_gb": 15.7,
            "kv_cache_8k_fp16_gb": 0.78,
            "kv_cache_32k_fp16_gb": 3.12,
            "min_vram_tier_gb": 12,
            "rtx_4070_est_tok_s": 44,
        },
        {
            "model": "Gemma-3-27B-Instruct",
            "params_b": 27.4,
            "attention_type": "GQA (Sliding Window)",
            "q4_k_m_weights_gb": 16.8,
            "q8_0_weights_gb": 29.1,
            "kv_cache_8k_fp16_gb": 0.96,
            "kv_cache_32k_fp16_gb": 3.84,
            "min_vram_tier_gb": 24,
            "rtx_4090_est_tok_s": 42,
        },
        {
            "model": "DeepSeek-R1-Distill-Qwen-32B",
            "params_b": 32.8,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 19.9,
            "q8_0_weights_gb": 34.8,
            "kv_cache_8k_fp16_gb": 1.05,
            "kv_cache_32k_fp16_gb": 4.19,
            "min_vram_tier_gb": 24,
            "rtx_4090_est_tok_s": 38,
        },
        {
            "model": "Llama-3.3-70B-Instruct",
            "params_b": 70.6,
            "attention_type": "GQA",
            "q4_k_m_weights_gb": 42.5,
            "q8_0_weights_gb": 74.9,
            "kv_cache_8k_fp16_gb": 1.31,
            "kv_cache_32k_fp16_gb": 5.24,
            "min_vram_tier_gb": 48,
            "dual_3090_est_tok_s": 22,
        },
        {
            "model": "DeepSeek-R1-671B-MoE (37B Active)",
            "params_b": 671.0,
            "active_params_b": 37.0,
            "attention_type": "MLA (~93.3% KV reduction)",
            "iq2_xxs_weights_gb": 175.0,
            "q4_k_m_weights_gb": 404.0,
            "kv_cache_8k_mla_gb": 0.56,
            "kv_cache_32k_mla_gb": 2.24,
            "min_unified_memory_gb": 192,
            "mac_studio_ultra_tok_s": 19,
        },
    ],
}

MODEL_RUNTIME_HINTS: Dict[str, Dict[str, Any]] = {
    "deepseek-r1-distill-qwen-1.5b": {"layers": 28, "ollama_tag": "deepseek-r1:1.5b"},
    "deepseek-r1-distill-qwen-7b": {"layers": 28, "ollama_tag": "deepseek-r1:7b"},
    "llama-3.1-8b-instruct": {"layers": 32, "ollama_tag": "llama3.1:8b"},
    "deepseek-r1-distill-qwen-14b": {"layers": 48, "ollama_tag": "deepseek-r1:14b"},
    "gemma-3-27b-instruct": {"layers": 62, "ollama_tag": "gemma3:27b"},
    "deepseek-r1-distill-qwen-32b": {"layers": 64, "ollama_tag": "deepseek-r1:32b"},
    "llama-3.3-70b-instruct": {"layers": 80, "ollama_tag": "llama3.3:70b"},
    "deepseek-r1-671b-moe (37b active)": {"layers": 61, "ollama_tag": "deepseek-r1:671b"},
}


def load_dataset(
    fetch_live: bool = False,
    api_url: str = LIVE_API_URL,
    timeout_sec: float = 8.0,
) -> Tuple[Dict[str, Any], str, Optional[str]]:
    """Load the LLM VRAM matrix from live API (if requested) with offline fallback."""
    if not fetch_live:
        return OFFLINE_DATASET, "offline_builtin", None

    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"llm-vram-calc/{__version__} (+{CANONICAL_GUIDE_URL})",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict) or "models" not in payload or "quantization_bpp" not in payload:
            raise ValueError("Remote JSON missing expected 'models' or 'quantization_bpp' keys.")
        return payload, "live_api", None
    except Exception as exc:
        return OFFLINE_DATASET, "offline_fallback", str(exc)


def find_model(dataset: Dict[str, Any], query: str) -> Optional[Dict[str, Any]]:
    """Find a model entry by exact or case-insensitive substring match."""
    q = query.strip().lower()
    models = dataset.get("models", [])
    for entry in models:
        if entry["model"].lower() == q:
            return entry
    matches = [m for m in models if q in m["model"].lower()]
    return matches[0] if len(matches) == 1 else None


def estimate_activation_overhead_gb(weights_gb: float, explicit: Optional[float]) -> float:
    if explicit is not None:
        return max(0.0, float(explicit))
    return round(min(2.5, max(0.5, 0.45 + 0.03 * weights_gb)), 2)


def compute_custom_kv_cache_gb(
    layers: int,
    kv_heads: int,
    head_dim: int,
    context_len: int,
    kv_quant: str = "fp16",
    batch_size: int = 1,
    attention: str = "gqa",
    mla_latent_dim: int = 576,
) -> float:
    """Compute exact KV-cache size in GB for GQA or DeepSeek-style MLA attention."""
    kv_bytes = KV_QUANT_BYTES[kv_quant.lower()]
    if attention.lower() == "mla":
        # MLA caches a single compressed latent vector (kv_lora_rank + qk_rope_head_dim, e.g. 512 + 64 = 576).
        total_bytes = layers * mla_latent_dim * context_len * kv_bytes * batch_size
    else:
        # Standard GQA/MHA: 2 (K & V) * layers * kv_heads * head_dim * context_len * kv_bytes * batch_size.
        total_bytes = 2 * layers * kv_heads * head_dim * context_len * kv_bytes * batch_size
    return round(total_bytes / 1e9, 3)


def calculate_vram(
    *,
    dataset: Dict[str, Any],
    model_name: Optional[str] = None,
    quant: str = "Q4_K_M",
    context_len: int = 8192,
    kv_quant: str = "fp16",
    batch_size: int = 1,
    vram_gb: Optional[float] = None,
    overhead_gb: Optional[float] = None,
    params_b: Optional[float] = None,
    layers: Optional[int] = None,
    kv_heads: int = 8,
    head_dim: int = 128,
    attention: str = "gqa",
    mla_latent_dim: int = 576,
) -> Dict[str, Any]:
    """Calculate total VRAM breakdown, GPU fit status, and Ollama / llama.cpp flags."""
    bpp_map: Dict[str, float] = dataset.get("quantization_bpp", OFFLINE_DATASET["quantization_bpp"])
    quant_upper = quant.upper()
    if quant_upper not in bpp_map:
        raise ValueError(f"Unsupported quantization '{quant}'. Choose from: {', '.join(bpp_map.keys())}")
    kv_key = kv_quant.lower()
    if kv_key not in KV_QUANT_BYTES:
        raise ValueError(f"Unsupported kv_quant '{kv_quant}'. Choose from: {', '.join(KV_QUANT_BYTES.keys())}")
    if context_len <= 0 or batch_size <= 0:
        raise ValueError("context_len and batch_size must be positive integers.")

    bpp = float(bpp_map[quant_upper])
    kv_factor = KV_QUANT_BYTES[kv_key] / KV_QUANT_BYTES["fp16"]

    if model_name:
        entry = find_model(dataset, model_name)
        if entry is None:
            names = ", ".join(m["model"] for m in dataset.get("models", []))
            raise ValueError(f"Model '{model_name}' not uniquely matched. Available: {names}")

        resolved_name = entry["model"]
        resolved_params = float(entry["params_b"])
        attn_label = str(entry.get("attention_type", "GQA"))
        is_mla = "mla" in attn_label.lower()
        hints = MODEL_RUNTIME_HINTS.get(resolved_name.lower(), {})
        total_layers = layers or int(hints.get("layers", 32))
        ollama_tag = str(hints.get("ollama_tag", resolved_name.lower().replace(" ", "-")))

        preset_weight_key = f"{quant_upper.lower()}_weights_gb"
        if preset_weight_key in entry:
            weights_gb = round(float(entry[preset_weight_key]), 2)
            weight_source = "benchmark_matrix"
        else:
            weights_gb = round(resolved_params * bpp, 2)
            weight_source = "bpp_formula"

        base_8k_kv = float(entry.get("kv_cache_8k_mla_gb", entry.get("kv_cache_8k_fp16_gb", 0.5)))
        kv_gb = round(base_8k_kv * (context_len / 8192.0) * kv_factor * batch_size, 3)
        min_tier = entry.get("min_vram_tier_gb", entry.get("min_unified_memory_gb"))
    else:
        if params_b is None or params_b <= 0:
            raise ValueError("Specify either --model NAME or --params-b FLOAT.")
        resolved_name = f"Custom-{params_b:g}B"
        resolved_params = float(params_b)
        is_mla = attention.lower() == "mla"
        attn_label = "MLA" if is_mla else "GQA"
        total_layers = layers or (32 if resolved_params <= 10 else (48 if resolved_params <= 20 else 64))
        ollama_tag = f"custom-{params_b:g}b"
        weights_gb = round(resolved_params * bpp, 2)
        weight_source = "bpp_formula"
        kv_gb = compute_custom_kv_cache_gb(
            layers=total_layers,
            kv_heads=kv_heads,
            head_dim=head_dim,
            context_len=context_len,
            kv_quant=kv_key,
            batch_size=batch_size,
            attention=attention,
            mla_latent_dim=mla_latent_dim,
        )
        min_tier = None

    act_overhead_gb = estimate_activation_overhead_gb(weights_gb, overhead_gb)
    total_vram_gb = round(weights_gb + kv_gb + act_overhead_gb, 2)

    recommended_gpu_tier_gb = next(
        (tier for tier in (4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 512) if tier >= total_vram_gb),
        int(math.ceil(total_vram_gb)),
    )

    gpu_fit: Dict[str, Any] = {
        "target_vram_gb": vram_gb,
        "status": "NOT_EVALUATED",
        "headroom_gb": None,
        "recommended_gpu_layers": total_layers,
        "pcie_spillover_risk": False,
        "advice": f"Requires at least {recommended_gpu_tier_gb} GB VRAM / unified memory for full GPU residency.",
    }
    if vram_gb is not None and vram_gb > 0:
        headroom = round(vram_gb - total_vram_gb, 2)
        gpu_fit["headroom_gb"] = headroom
        if headroom >= 0:
            gpu_fit["status"] = "FITS_FULL_GPU"
            gpu_fit["recommended_gpu_layers"] = total_layers
            gpu_fit["pcie_spillover_risk"] = False
            gpu_fit["advice"] = (
                f"Fits fully inside {vram_gb:g} GB VRAM with {headroom:.2f} GB headroom "
                "(no PCIe DDR5 spillover)."
            )
        else:
            usable_for_weights = max(0.0, vram_gb - kv_gb - act_overhead_gb)
            ratio = min(1.0, usable_for_weights / max(weights_gb, 0.01))
            offload_layers = max(0, int(math.floor(ratio * total_layers)))
            gpu_fit["recommended_gpu_layers"] = offload_layers
            gpu_fit["pcie_spillover_risk"] = True
            if offload_layers > 0:
                gpu_fit["status"] = "PARTIAL_OFFLOAD_PCIE_SPILLOVER"
                gpu_fit["advice"] = (
                    f"Exceeds {vram_gb:g} GB VRAM by {abs(headroom):.2f} GB. Offload ~{offload_layers}/{total_layers} "
                    "layers to GPU, or enable --kv-quant q8_0 / lower context or quantization to avoid PCIe bandwidth collapse."
                )
            else:
                gpu_fit["status"] = "INSUFFICIENT_VRAM"
                gpu_fit["advice"] = (
                    f"Total requirement ({total_vram_gb:.2f} GB) far exceeds {vram_gb:g} GB VRAM; "
                    "choose a smaller model or lower quantization."
                )

    kv_flag = "f16" if kv_key == "fp16" else kv_key
    ngl_flag = "999" if gpu_fit["recommended_gpu_layers"] >= total_layers else str(gpu_fit["recommended_gpu_layers"])
    ollama_env = (
        f"OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={kv_flag} "
        f"ollama run {ollama_tag}"
    )
    llama_cpp_cmd = (
        f"llama-server -m {resolved_name.lower().replace(' ', '-')}-{quant_upper}.gguf "
        f"-c {context_len} -ngl {ngl_flag} -fa -ctk {kv_flag} -ctv {kv_flag}"
    )

    return {
        "model": resolved_name,
        "params_b": resolved_params,
        "attention_type": attn_label,
        "quantization": quant_upper,
        "bytes_per_param": bpp,
        "context_length": context_len,
        "kv_cache_quant": kv_key,
        "batch_size": batch_size,
        "layers": total_layers,
        "memory_gb": {
            "weights_gb": weights_gb,
            "weight_source": weight_source,
            "kv_cache_gb": kv_gb,
            "activation_overhead_gb": act_overhead_gb,
            "total_vram_gb": total_vram_gb,
            "recommended_gpu_tier_gb": recommended_gpu_tier_gb,
            "matrix_min_tier_gb": min_tier,
        },
        "gpu_fit": gpu_fit,
        "runtime_commands": {
            "ollama": ollama_env,
            "ollama_modelfile_ctx": f"PARAMETER num_ctx {context_len}",
            "llama_cpp": llama_cpp_cmd,
        },
    }


def format_text_output(result: Dict[str, Any], source: str, fetch_err: Optional[str]) -> str:
    mem = result["memory_gb"]
    fit = result["gpu_fit"]
    cmds = result["runtime_commands"]
    lines = [
        f"Model:          {result['model']} ({result['params_b']}B | {result['attention_type']})",
        f"Config:         Quant={result['quantization']} ({result['bytes_per_param']} B/param) | Context={result['context_length']} | KV={result['kv_cache_quant']} | Batch={result['batch_size']}",
        f"Data Source:    {source}" + (f" (fallback reason: {fetch_err})" if fetch_err else ""),
        "",
        "VRAM Breakdown:",
        f"  Weights:      {mem['weights_gb']:.2f} GB ({mem['weight_source']})",
        f"  KV-Cache:     {mem['kv_cache_gb']:.3f} GB",
        f"  Runtime Buf:  {mem['activation_overhead_gb']:.2f} GB",
        f"  TOTAL VRAM:   {mem['total_vram_gb']:.2f} GB (Recommended Tier: {mem['recommended_gpu_tier_gb']} GB)",
        "",
        f"GPU Fit Status: {fit['status']}",
        f"  Guidance:     {fit['advice']}",
        "",
        "Ready-to-Run Commands:",
        f"  Ollama:       {cmds['ollama']}   # Set '{cmds['ollama_modelfile_ctx']}' in Modelfile",
        f"  llama.cpp:    {cmds['llama_cpp']}",
    ]
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-vram-calc",
        description=(
            "Calculate Local LLM quantized weights, GQA/MLA KV-cache VRAM, "
            "GPU fit / PCIe spillover, and Ollama / llama.cpp runtime flags."
        ),
    )
    parser.add_argument(
        "--model",
        "-m",
        help="Preset model name or unique substring (use --list-models to view all).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all preset models from the benchmark matrix and exit.",
    )
    parser.add_argument(
        "--quant",
        "-q",
        default="Q4_K_M",
        help="Weight quantization tier (FP16, Q8_0, Q5_K_M, Q4_K_M, IQ3_XS, IQ2_XXS; default: Q4_K_M).",
    )
    parser.add_argument(
        "--context",
        "-c",
        type=int,
        default=8192,
        help="Context window length in tokens (default: 8192).",
    )
    parser.add_argument(
        "--kv-quant",
        default="fp16",
        choices=sorted(KV_QUANT_BYTES.keys()),
        help="KV-cache precision (fp16, q8_0, q4_0; default: fp16).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Concurrent sequence slots / batch size (default: 1).",
    )
    parser.add_argument(
        "--vram-gb",
        type=float,
        help="Available GPU VRAM or unified memory in GB to evaluate fit and offload layers.",
    )
    parser.add_argument(
        "--overhead-gb",
        type=float,
        help="Override runtime activation/CUDA buffer overhead in GB.",
    )
    parser.add_argument(
        "--params-b",
        type=float,
        help="Custom model parameter count in billions (used when --model is omitted).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="Transformer layer count (optional override).",
    )
    parser.add_argument(
        "--kv-heads",
        type=int,
        default=8,
        help="Number of GQA key/value heads for custom models (default: 8).",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=128,
        help="Attention head dimension for custom models (default: 128).",
    )
    parser.add_argument(
        "--attention",
        choices=["gqa", "mla"],
        default="gqa",
        help="Attention architecture for custom models (gqa or mla; default: gqa).",
    )
    parser.add_argument(
        "--fetch-live",
        action="store_true",
        help=f"Fetch live dataset from {LIVE_API_URL} (falls back offline on error).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON report.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dataset, data_source, fetch_err = load_dataset(fetch_live=args.fetch_live)

    if args.list_models:
        if args.json:
            print(
                json.dumps(
                    {
                        "data_source": data_source,
                        "schema_version": dataset.get("schema_version"),
                        "models": dataset.get("models", []),
                    },
                    indent=2,
                )
            )
        else:
            print(f"Dataset source: {data_source} (schema {dataset.get('schema_version', 'unknown')})")
            for m in dataset.get("models", []):
                w = m.get("q4_k_m_weights_gb", m.get("iq2_xxs_weights_gb", "-"))
                tier = m.get("min_vram_tier_gb", m.get("min_unified_memory_gb", "-"))
                print(f"  - {m['model']} ({m['params_b']}B, {m['attention_type']}, Q4/IQ2={w} GB, min tier={tier} GB)")
        return 0

    if not args.model and args.params_b is None:
        parser.error("Provide --model NAME, --params-b FLOAT, or --list-models.")

    try:
        result = calculate_vram(
            dataset=dataset,
            model_name=args.model,
            quant=args.quant,
            context_len=args.context,
            kv_quant=args.kv_quant,
            batch_size=args.batch_size,
            vram_gb=args.vram_gb,
            overhead_gb=args.overhead_gb,
            params_b=args.params_b,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            attention=args.attention,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result["data_source"] = data_source
    if fetch_err:
        result["fetch_fallback_reason"] = fetch_err

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        sys.stdout.write(format_text_output(result, data_source, fetch_err))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
