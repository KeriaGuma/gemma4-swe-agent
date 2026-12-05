"""Tests for safetensors I/O, vLLM K->V export, 4090 runtime alias repair, live probe, and FP32 comparison."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_swe_agent.serving.alias_repair import add_runtime_aliases
from gemma4_swe_agent.serving.fp32_verification import compare_buffers, compare_logit_vectors
from gemma4_swe_agent.serving.numerical_probe import evaluate_probe_logprobs, run_live_numerical_gate
from gemma4_swe_agent.serving.safetensors_io import TensorRecord, read_safetensors, write_safetensors
from gemma4_swe_agent.serving.vllm_export import export_vllm_kv_mirror


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


class TestServingVerification(unittest.TestCase):
    def test_vllm_kv_mirror_and_runtime_alias_repair_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "adapter-native"
            src.mkdir()
            (src / "adapter_config.json").write_text(
                json.dumps({"r": 20, "lora_alpha": 40, "target_modules": ["q_proj", "k_proj", "v_proj"]}),
                encoding="utf-8",
            )
            tensors = {
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": TensorRecord(
                    "F32", (2, 2), _f32_bytes([1.0, 2.0, 3.0, 4.0])
                ),
                "base_model.model.model.language_model.layers.1.self_attn.k_proj.lora_A.weight": TensorRecord(
                    "F32", (2, 2), _f32_bytes([0.5, -0.5, 0.25, 0.75])
                ),
                "base_model.model.model.language_model.layers.1.self_attn.k_proj.lora_B.weight": TensorRecord(
                    "F32", (2, 2), _f32_bytes([0.1, 0.2, 0.3, 0.4])
                ),
            }
            write_safetensors(src / "adapter_model.safetensors", tensors, metadata={"format": "pt"})

            model_cfg = root / "config.json"
            model_cfg.write_text(
                json.dumps(
                    {
                        "text_config": {
                            "attention_k_eq_v": True,
                            "layer_types": ["sliding_attention", "full_attention"],
                        }
                    }
                ),
                encoding="utf-8",
            )

            vllm_dir = root / "adapter-vllm"
            kv_manifest = export_vllm_kv_mirror(src, vllm_dir, model_cfg, expected_full_layers=1)
            self.assertEqual(kv_manifest["source_tensor_count"], 3)
            self.assertEqual(kv_manifest["exported_tensor_count"], 5)
            self.assertEqual(kv_manifest["mirrored_pair_count"], 2)

            vllm_tensors, _ = read_safetensors(vllm_dir / "adapter_model.safetensors")
            k_key = "base_model.model.model.language_model.layers.1.self_attn.k_proj.lora_A.weight"
            v_key = "base_model.model.model.language_model.layers.1.self_attn.v_proj.lora_A.weight"
            self.assertEqual(vllm_tensors[k_key], vllm_tensors[v_key])

            alias_dir = root / "adapter-aliased"
            alias_proof = add_runtime_aliases(
                vllm_dir, alias_dir, expected_source_sha256=kv_manifest["exported_sha256"]
            )
            self.assertTrue(alias_proof["passed"])
            self.assertEqual(alias_proof["original_tensors"], 5)
            self.assertEqual(alias_proof["alias_tensors"], 5)
            self.assertEqual(alias_proof["output_tensors"], 10)

            aliased_tensors, _ = read_safetensors(alias_dir / "adapter_model.safetensors")
            alias_v_key = "base_model.model.model.self_decoder.decoder_layers.1.self_attn.v_proj.lora_A.weight"
            self.assertIn(alias_v_key, aliased_tensors)
            self.assertEqual(aliased_tensors[v_key], aliased_tensors[alias_v_key])

    def test_live_numerical_probe_catches_silent_fallback_and_passes_active_adapter(self) -> None:
        # Silent fallback: adapter matches base within noise -> must fail
        silent = evaluate_probe_logprobs(
            {"a": -0.10, "b": -2.30},
            {"a": -0.11, "b": -2.31},
            {"a": -0.105, "b": -2.305},
            {"a": -0.10, "b": -2.30},
        )
        self.assertFalse(silent["passed"])

        # Active adapter: clear shift > 5x base noise -> must pass
        active = evaluate_probe_logprobs(
            {"a": -0.10, "b": -2.30},
            {"a": -0.11, "b": -2.31},
            {"a": -1.95, "b": -0.40},
            {"a": -0.10, "b": -2.30},
        )
        self.assertTrue(active["passed"])
        self.assertGreater(active["adapter_effect"], 1.8)

        # Mocked OpenAI-compatible vLLM endpoint
        def fake_request(_url: str, route: str, body: dict | None, _timeout: float) -> dict:
            if route == "/v1/models":
                return {"data": [{"id": "base-qat"}, {"id": "stage2-v4-r20"}]}
            if route == "/v1/chat/completions/render":
                return {"token_ids": [1, 2, 3, 4]}
            assert body is not None
            model = body["model"]
            lp = {"def": -0.2, "class": -2.1} if model == "base-qat" else {"def": -1.9, "class": -0.3}
            return {"model": model, "choices": [{"logprobs": {"top_logprobs": [lp]}}]}

        report = run_live_numerical_gate(
            base_url="http://127.0.0.1:8000",
            base_model="base-qat",
            adapter_model="stage2-v4-r20",
            request_fn=fake_request,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["probes"]), 2)

    def test_fp32_logit_comparison_and_buffer_comparison(self) -> None:
        comp = compare_logit_vectors(
            [[1.0, 3.0, 2.0], [0.5, 0.1, 0.9]],
            [[1.00003, 2.99998, 2.00001], [0.50002, 0.10001, 0.89999]],
            ["probe_1", "probe_2"],
        )
        self.assertTrue(comp["strict_1e4_passed"])
        self.assertTrue(comp["all_top1_equal"])

        fail_comp = compare_logit_vectors([[1.0, 3.0]], [[1.0, 2.99]], ["probe_1"])
        self.assertFalse(fail_comp["strict_1e4_passed"])

        buf_before = {"rotary.inv_freq": {"dtype": "torch.float32", "shape": [64], "numeric_sha256": "abc"}}
        buf_after = {"rotary.inv_freq": {"dtype": "torch.bfloat16", "shape": [64], "numeric_sha256": "abc"}}
        diff = compare_buffers(buf_before, buf_after)
        self.assertTrue(diff["all_numeric_values_exact"])
        self.assertIn("rotary.inv_freq", diff["dtype_or_storage_differences"])


if __name__ == "__main__":
    unittest.main()
