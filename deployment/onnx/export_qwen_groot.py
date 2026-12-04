# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""CLI entrypoint to export, verify, and benchmark a ``QwenGR00T`` checkpoint in ONNX."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from deployment.onnx.qwen_groot import (
    QwenGR00TActionHeadStepWrapper,
    _build_sample_inputs,
    _resolve_torch_dtype,
    benchmark_qwen_groot_onnx,
    export_qwen_groot_onnx,
    verify_qwen_groot_onnx,
)
from starVLA.model.framework.base_framework import baseframework


def _benchmark_pytorch(
    framework: torch.nn.Module,
    qwen_inputs: Dict[str, torch.Tensor],
    state: torch.Tensor | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
    use_state: bool,
    num_steps: int,
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, Any]:
    """Benchmark native PyTorch QwenGR00T inference (matching predict_action)."""
    framework.eval()
    framework.to(device=device, dtype=dtype)
    action_wrapper = QwenGR00TActionHeadStepWrapper(
        framework.action_model,
        use_state=use_state,
    ).to(device=device, dtype=dtype)
    action_wrapper.eval()

    batch_size = qwen_inputs["input_ids"].shape[0]
    enc_mask = qwen_inputs["attention_mask"].to(device=device, dtype=torch.bool)
    init_noise = torch.zeros(
        (batch_size, int(framework.action_model.action_horizon), int(framework.action_model.action_dim)),
        device=device,
        dtype=dtype,
    )
    state_t = state.to(device=device, dtype=dtype) if state is not None else None
    num_buckets = int(framework.action_model.num_timestep_buckets)

    vlm_kwargs: Dict[str, Any] = {
        "input_ids": qwen_inputs["input_ids"].to(device=device, dtype=torch.long),
        "attention_mask": qwen_inputs["attention_mask"].to(device=device, dtype=torch.long),
        "use_cache": False,
        "output_attentions": False,
        "output_hidden_states": True,
        "return_dict": True,
    }
    if "pixel_values" in qwen_inputs:
        vlm_kwargs["pixel_values"] = qwen_inputs["pixel_values"].to(device=device, dtype=dtype)
        vlm_kwargs["image_grid_thw"] = qwen_inputs["image_grid_thw"].to(device=device, dtype=torch.long)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    dt = 1.0 / float(num_steps)
    with torch.no_grad():
        for _ in range(warmup):
            vl_embs = framework.qwen_vl_interface.model(**vlm_kwargs).hidden_states[-1]
            actions = init_noise.clone()
            for step_idx in range(num_steps):
                t_tensor = torch.full(
                    (batch_size,), int((step_idx / float(num_steps)) * num_buckets), device=device, dtype=torch.long
                )
                actions = actions + dt * action_wrapper(vl_embs, enc_mask, actions, t_tensor, state_t)
        _sync()

        vlm_ms: List[float] = []
        action_ms: List[float] = []
        e2e_ms: List[float] = []
        for _ in range(iters):
            _sync()
            t0 = time.perf_counter()
            vl_embs = framework.qwen_vl_interface.model(**vlm_kwargs).hidden_states[-1]
            _sync()
            t1 = time.perf_counter()
            actions = init_noise.clone()
            for step_idx in range(num_steps):
                t_tensor = torch.full(
                    (batch_size,), int((step_idx / float(num_steps)) * num_buckets), device=device, dtype=torch.long
                )
                actions = actions + dt * action_wrapper(vl_embs, enc_mask, actions, t_tensor, state_t)
            _sync()
            t2 = time.perf_counter()
            vlm_ms.append((t1 - t0) * 1000.0)
            action_ms.append((t2 - t1) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)

    def _stats(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {"mean_ms": float(a.mean()), "p50_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95))}

    return {
        "backend": f"PyTorch ({device.type})",
        "num_inference_timesteps": num_steps,
        "vlm_encoder": _stats(vlm_ms),
        "action_head_total": _stats(action_ms),
        "e2e": _stats(e2e_ms),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a StarVLA QwenGR00T checkpoint to two-stage ONNX.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to StarVLA checkpoint (.pt / .safetensors).")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for exported ONNX files and metadata.")
    parser.add_argument("--config-override", action="append", default=[], help="Optional OmegaConf KEY=VALUE overrides.")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224], metavar=("H", "W"))
    parser.add_argument("--num-views", type=int, default=1, help="Number of camera views per observation.")
    parser.add_argument("--instruction", type=str, default="pick up the object and place it on the plate")
    parser.add_argument(
        "--use-state", action="store_true", default=None, help="Include robot state input in action head."
    )
    parser.add_argument(
        "--no-state", dest="use_state", action="store_false", help="Omit robot state input in action head."
    )
    parser.add_argument("--state-seq-len", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vlm-attn", type=str, default="eager", choices=["eager", "sdpa"])
    parser.add_argument("--verify", action="store_true", help="Verify PyTorch vs ONNX Runtime parity after export.")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark PyTorch vs ONNX Runtime latencies.")
    parser.add_argument(
        "--trt",
        action="store_true",
        help="Also verify/benchmark with TensorrtExecutionProvider (hybrid + full TRT).",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def _make_trt_providers(output_dir: str, fp16_enable: bool, cache_subdir: str) -> List[Any]:
    cache_dir = Path(output_dir) / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return [
        (
            "TensorrtExecutionProvider",
            {
                "trt_fp16_enable": bool(fp16_enable),
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
            },
        ),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def main() -> None:
    args = parse_args()
    framework = baseframework.from_pretrained(args.ckpt, config_overrides=args.config_override or None)
    if getattr(framework.config.framework, "name", "") != "QwenGR00T":
        raise ValueError(
            f"This scoped exporter targets `QwenGR00T`, got `{getattr(framework.config.framework, 'name', None)}`."
        )

    result = export_qwen_groot_onnx(
        framework,
        output_dir=args.output_dir,
        image_size=tuple(args.image_size),
        num_views=args.num_views,
        instruction=args.instruction,
        use_state=args.use_state,
        state_seq_len=args.state_seq_len,
        dtype=args.dtype,
        opset_version=args.opset,
        device=args.device,
        vlm_attn_implementation=args.vlm_attn,
    )
    summary: Dict[str, Any] = {"export": asdict_safe(result)}

    if args.verify or args.benchmark:
        target_dtype, _ = _resolve_torch_dtype(args.dtype)
        target_device = torch.device(args.device)
        qwen_inputs = _build_sample_inputs(
            framework=framework,
            image_size=tuple(args.image_size),
            num_views=args.num_views,
            instruction=args.instruction,
            device=target_device,
        )
        use_state = bool(result.metadata["use_state"])
        state = (
            torch.zeros(
                (1, args.state_seq_len, int(result.metadata["state_dim"])),
                device=target_device,
                dtype=target_dtype,
            )
            if use_state
            else None
        )
        ort_providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if target_device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        # For Qwen-VL VLM backbones, keep trt_fp16_enable=False so TRT preserves FP32
        # accumulation on sensitive RMSNorm/residual outlier activations while still
        # running exported fp16 weights fast; DiT action head safely uses trt_fp16_enable=True.
        trt_vlm_providers = _make_trt_providers(args.output_dir, False, "trt_cache_vlm") if args.trt else None
        trt_action_providers = (
            _make_trt_providers(args.output_dir, args.dtype == "fp16", "trt_cache_action") if args.trt else None
        )

        if args.verify:
            report = verify_qwen_groot_onnx(
                framework,
                args.output_dir,
                qwen_inputs=qwen_inputs,
                state=state,
                providers=ort_providers,
                device=target_device,
            )
            summary["verify_ort"] = report.to_dict()

            if args.trt:
                hybrid_report = verify_qwen_groot_onnx(
                    framework,
                    args.output_dir,
                    qwen_inputs=qwen_inputs,
                    state=state,
                    vlm_providers=ort_providers,
                    action_providers=trt_action_providers,
                    device=target_device,
                )
                summary["verify_hybrid_ort_vlm_trt_action"] = hybrid_report.to_dict()

                full_trt_report = verify_qwen_groot_onnx(
                    framework,
                    args.output_dir,
                    qwen_inputs=qwen_inputs,
                    state=state,
                    vlm_providers=trt_vlm_providers,
                    action_providers=trt_action_providers,
                    device=target_device,
                )
                summary["verify_trt_full"] = full_trt_report.to_dict()

        if args.benchmark:
            num_steps = int(result.metadata["num_inference_timesteps"])
            summary["benchmark_pytorch"] = _benchmark_pytorch(
                framework,
                qwen_inputs,
                state,
                dtype=target_dtype,
                device=target_device,
                use_state=use_state,
                num_steps=num_steps,
                warmup=args.warmup,
                iters=args.iters,
            )
            summary["benchmark_ort"] = benchmark_qwen_groot_onnx(
                args.output_dir,
                qwen_inputs,
                state=state,
                providers=ort_providers,
                warmup=args.warmup,
                iters=args.iters,
                num_inference_timesteps=num_steps,
            )
            if args.trt:
                summary["benchmark_hybrid_ort_vlm_trt_action"] = benchmark_qwen_groot_onnx(
                    args.output_dir,
                    qwen_inputs,
                    state=state,
                    vlm_providers=ort_providers,
                    action_providers=trt_action_providers,
                    warmup=args.warmup,
                    iters=args.iters,
                    num_inference_timesteps=num_steps,
                )
                summary["benchmark_trt_full"] = benchmark_qwen_groot_onnx(
                    args.output_dir,
                    qwen_inputs,
                    state=state,
                    vlm_providers=trt_vlm_providers,
                    action_providers=trt_action_providers,
                    warmup=args.warmup,
                    iters=args.iters,
                    num_inference_timesteps=num_steps,
                )

    print(json.dumps(summary, indent=2))


def asdict_safe(res) -> Dict[str, Any]:
    return {
        "output_dir": res.output_dir,
        "vlm_onnx_path": res.vlm_onnx_path,
        "action_head_onnx_path": res.action_head_onnx_path,
        "meta_path": res.meta_path,
    }


if __name__ == "__main__":
    main()
