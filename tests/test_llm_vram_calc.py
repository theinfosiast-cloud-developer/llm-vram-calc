"""Unit tests for llm_vram_calc."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm_vram_calc as lvc  # noqa: E402


class TestLlmVramCalc(unittest.TestCase):
    def test_preset_14b_fits_12gb_at_8k_and_spills_at_32k_fp16(self) -> None:
        res_8k = lvc.calculate_vram(
            dataset=lvc.OFFLINE_DATASET,
            model_name="DeepSeek-R1-Distill-Qwen-14B",
            quant="Q4_K_M",
            context_len=8192,
            kv_quant="fp16",
            vram_gb=12,
        )
        self.assertEqual(res_8k["memory_gb"]["weights_gb"], 9.0)
        self.assertEqual(res_8k["memory_gb"]["kv_cache_gb"], 0.78)
        self.assertEqual(res_8k["gpu_fit"]["status"], "FITS_FULL_GPU")
        self.assertIn("OLLAMA_FLASH_ATTENTION=1", res_8k["runtime_commands"]["ollama"])
        self.assertIn("-ngl 999", res_8k["runtime_commands"]["llama_cpp"])

        # 32K FP16 KV jumps to 3.12 GB -> 9.0 + 3.12 + 0.72 = 12.84 GB -> partial offload on 12 GB.
        res_32k = lvc.calculate_vram(
            dataset=lvc.OFFLINE_DATASET,
            model_name="DeepSeek-R1-Distill-Qwen-14B",
            quant="Q4_K_M",
            context_len=32768,
            kv_quant="fp16",
            vram_gb=12,
        )
        self.assertEqual(res_32k["memory_gb"]["kv_cache_gb"], 3.12)
        self.assertEqual(res_32k["gpu_fit"]["status"], "PARTIAL_OFFLOAD_PCIE_SPILLOVER")
        self.assertLess(res_32k["gpu_fit"]["recommended_gpu_layers"], res_32k["layers"])

        # Quantizing KV cache to q8_0 brings 32K back inside 12 GB VRAM.
        res_32k_q8 = lvc.calculate_vram(
            dataset=lvc.OFFLINE_DATASET,
            model_name="DeepSeek-R1-Distill-Qwen-14B",
            quant="Q4_K_M",
            context_len=32768,
            kv_quant="q8_0",
            vram_gb=12,
        )
        self.assertEqual(res_32k_q8["gpu_fit"]["status"], "FITS_FULL_GPU")
        self.assertIn("OLLAMA_KV_CACHE_TYPE=q8_0", res_32k_q8["runtime_commands"]["ollama"])

    def test_custom_gqa_vs_mla_kv_reduction(self) -> None:
        gqa_kv = lvc.compute_custom_kv_cache_gb(
            layers=61,
            kv_heads=128,
            head_dim=128,
            context_len=8192,
            kv_quant="fp16",
            attention="gqa",
        )
        mla_kv = lvc.compute_custom_kv_cache_gb(
            layers=61,
            kv_heads=128,
            head_dim=128,
            context_len=8192,
            kv_quant="fp16",
            attention="mla",
            mla_latent_dim=576,
        )
        # MLA achieves >95% reduction versus 128-head MHA.
        self.assertLess(mla_kv, gqa_kv * 0.05)
        self.assertAlmostEqual(mla_kv, 0.576, delta=0.02)

    def test_deepseek_671b_moe_iq2_xxs(self) -> None:
        res = lvc.calculate_vram(
            dataset=lvc.OFFLINE_DATASET,
            model_name="DeepSeek-R1-671B",
            quant="IQ2_XXS",
            context_len=32768,
            vram_gb=192,
        )
        self.assertEqual(res["memory_gb"]["weights_gb"], 175.0)
        self.assertEqual(res["memory_gb"]["kv_cache_gb"], 2.24)
        self.assertEqual(res["gpu_fit"]["status"], "FITS_FULL_GPU")

    def test_fetch_live_success_and_offline_fallback(self) -> None:
        fake_payload = json.dumps(lvc.OFFLINE_DATASET).encode("utf-8")

        class _FakeResp(io.BytesIO):
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(fake_payload)):
            ds, src, err = lvc.load_dataset(fetch_live=True)
            self.assertEqual(src, "live_api")
            self.assertIsNone(err)
            self.assertEqual(ds["dataset_id"], "llm-vram-matrix")

        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("offline test"),
        ):
            ds_fb, src_fb, err_fb = lvc.load_dataset(fetch_live=True)
            self.assertEqual(src_fb, "offline_fallback")
            self.assertIn("offline test", err_fb or "")
            self.assertEqual(len(ds_fb["models"]), len(lvc.OFFLINE_DATASET["models"]))

    def test_cli_list_and_json_output(self) -> None:
        script = str(ROOT / "llm_vram_calc.py")
        proc_list = subprocess.run(
            [sys.executable, script, "--list-models", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        listed = json.loads(proc_list.stdout)
        self.assertGreaterEqual(len(listed["models"]), 8)

        proc_calc = subprocess.run(
            [
                sys.executable,
                script,
                "--model",
                "Llama-3.1-8B",
                "--quant",
                "Q4_K_M",
                "--context",
                "8192",
                "--vram-gb",
                "8",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        calc = json.loads(proc_calc.stdout)
        self.assertEqual(calc["gpu_fit"]["status"], "FITS_FULL_GPU")
        self.assertEqual(calc["memory_gb"]["weights_gb"], 4.92)


if __name__ == "__main__":
    unittest.main()
