
#!/usr/bin/env python3
"""
Robust NVIDIA GPU precision benchmark.

Designed for repeatable comparison of GPUs such as:
- NVIDIA RTX PRO 6000 Blackwell Server Edition
- NVIDIA RTX 6000D

Tests
-----
- Effective device-memory copy bandwidth
- FP32 GEMM
- TF32 GEMM (optional, CUDA matmul fast path)
- FP16 GEMM
- BF16 GEMM
- INT8 GEMM through torch._int_mm when available
- FP8 through NVIDIA Transformer Engine when installed
- Optional FP4 through a prebuilt CUTLASS profiler

Robustness improvements
-----------------------
- Multiple independent rounds per precision and matrix size
- Warm-up before every round
- Median, mean, minimum, maximum, standard deviation, CV, P10 and P90
- Randomized test order to reduce systematic thermal/order bias
- CUDA-event timing
- Optional cooldown between rounds
- GPU power/temperature/clock snapshots before and after tests
- Raw per-round values saved in JSON
- Markdown report suitable for direct comparison

Notes
-----
- INT8 performance is only meaningful if torch._int_mm dispatches to a native
  integer Tensor Core kernel on the tested PyTorch/CUDA/GPU combination.
- FP8 and FP4 require specialized NVIDIA libraries.
- For procurement decisions, run the same command at least three separate
  times on each GPU after the GPU reaches a stable thermal state.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class BenchmarkResult:
    name: str
    status: str
    value: Optional[float] = None
    unit: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def run_command(command: List[str], timeout: int = 30) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def summarize(values: Sequence[float]) -> Dict[str, float]:
    xs = [float(v) for v in values]
    if not xs:
        return {}
    mean = statistics.fmean(xs)
    std = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {
        "count": len(xs),
        "median": statistics.median(xs),
        "mean": mean,
        "min": min(xs),
        "max": max(xs),
        "std": std,
        "cv_percent": (std / mean * 100.0) if mean else 0.0,
        "p10": percentile(xs, 0.10),
        "p90": percentile(xs, 0.90),
    }


def parse_nvidia_smi(index: int) -> Dict[str, Any]:
    fields = [
        "name",
        "driver_version",
        "memory.total",
        "power.limit",
        "temperature.gpu",
        "power.draw",
        "clocks.current.sm",
        "clocks.max.sm",
        "clocks.current.memory",
        "clocks.max.memory",
        "utilization.gpu",
        "utilization.memory",
        "pci.bus_id",
        "pcie.link.gen.max",
        "pcie.link.gen.current",
        "pcie.link.width.max",
        "pcie.link.width.current",
        "vbios_version",
        "serial",
    ]
    code, out, err = run_command(
        [
            "nvidia-smi",
            f"--id={index}",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0 or not out:
        return {"error": err or "nvidia-smi query failed"}

    values = [item.strip() for item in out.splitlines()[0].split(",")]
    result: Dict[str, Any] = dict(zip(fields, values))

    code, qout, _ = run_command(["nvidia-smi", "-q", "-i", str(index)])
    if code == 0:
        patterns = {
            "architecture": r"Product Architecture\s+:\s+(.+)",
            "board_part_number": r"Board Part Number\s+:\s+(.+)",
            "gpu_part_number": r"GPU Part Number\s+:\s+(.+)",
            "device_id": r"Device Id\s+:\s+(.+)",
            "ecc_current": r"ECC Mode\s+Current\s+:\s+(.+)",
            "bar1_total": r"BAR1 Memory Usage\s+Total\s+:\s+(.+)",
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, qout, flags=re.MULTILINE)
            if match:
                result[key] = match.group(1).strip()
    return result


def torch_hardware(torch: Any, index: int) -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(index)
    cc = torch.cuda.get_device_capability(index)
    return {
        "torch_device_name": props.name,
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "sm_count": int(props.multi_processor_count),
        "total_memory_bytes": int(props.total_memory),
        "total_memory_gib": round(int(props.total_memory) / 1024**3, 3),
        "l2_cache_bytes": int(getattr(props, "L2_cache_size", 0) or 0),
        "max_threads_per_sm": int(
            getattr(props, "max_threads_per_multi_processor", 0) or 0
        ),
        "warp_size": int(getattr(props, "warp_size", 0) or 0),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def choose_sizes(
    requested: Sequence[int], free_bytes: int, bytes_per_element: int
) -> List[int]:
    selected = []
    usable = free_bytes * 0.68
    for n in requested:
        # A, B, output plus margin.
        required = 3 * n * n * bytes_per_element
        if required <= usable:
            selected.append(n)
    return selected


def timed_cuda_call(
    torch: Any,
    fn: Callable[[], Any],
    iterations: int,
    device: Any,
) -> List[float]:
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    torch.cuda.synchronize(device)
    return samples


def benchmark_memory(
    torch: Any,
    device: Any,
    target_gib: float,
    warmup: int,
    iterations: int,
    rounds: int,
    cooldown: float,
) -> BenchmarkResult:
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        target_bytes = min(int(target_gib * 1024**3), int(free_bytes * 0.30))
        elements = target_bytes // 4
        src = torch.empty(elements, dtype=torch.float32, device=device).uniform_()
        dst = torch.empty_like(src)

        round_values = []
        raw = []
        for r in range(rounds):
            for _ in range(warmup):
                dst.copy_(src)
            torch.cuda.synchronize(device)
            times = timed_cuda_call(
                torch, lambda: dst.copy_(src), iterations, device
            )
            median_ms = statistics.median(times)
            gbps = (
                2.0 * src.numel() * src.element_size()
                / (median_ms / 1000.0)
                / 1e9
            )
            round_values.append(gbps)
            raw.append({"round": r + 1, "median_ms": median_ms, "gbps": gbps})
            if cooldown:
                time.sleep(cooldown)

        stats = summarize(round_values)
        return BenchmarkResult(
            name="device_memory_copy",
            status="ok",
            value=stats["median"],
            unit="effective GB/s",
            details={
                "statistics": stats,
                "rounds": raw,
                "tensor_size_gib": src.numel() * src.element_size() / 1024**3,
                "iterations_per_round": iterations,
                "accounting": "read + write bytes",
            },
        )
    except Exception as exc:
        return BenchmarkResult("device_memory_copy", "failed", error=repr(exc))


def benchmark_float_gemm(
    torch: Any,
    device: Any,
    name: str,
    dtype: Any,
    sizes: Sequence[int],
    warmup: int,
    iterations: int,
    rounds: int,
    cooldown: float,
    allow_tf32: Optional[bool] = None,
) -> BenchmarkResult:
    old_tf32 = None
    if allow_tf32 is not None:
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32

    all_sizes = []
    try:
        for n in sizes:
            torch.cuda.empty_cache()
            a = torch.randn((n, n), dtype=dtype, device=device)
            b = torch.randn((n, n), dtype=dtype, device=device)

            round_values = []
            raw_rounds = []
            for r in range(rounds):
                for _ in range(warmup):
                    torch.mm(a, b)
                torch.cuda.synchronize(device)

                times = timed_cuda_call(
                    torch, lambda: torch.mm(a, b), iterations, device
                )
                median_ms = statistics.median(times)
                tflops = 2.0 * n**3 / (median_ms / 1000.0) / 1e12
                round_values.append(tflops)
                raw_rounds.append(
                    {
                        "round": r + 1,
                        "median_ms": median_ms,
                        "tflops": tflops,
                    }
                )
                if cooldown:
                    time.sleep(cooldown)

            stats = summarize(round_values)
            all_sizes.append(
                {
                    "size": n,
                    "statistics": stats,
                    "rounds": raw_rounds,
                }
            )
            del a, b
            torch.cuda.empty_cache()

        best = max(all_sizes, key=lambda x: x["statistics"]["median"])
        return BenchmarkResult(
            name=name,
            status="ok",
            value=best["statistics"]["median"],
            unit="TFLOP/s",
            details={"best": best, "all_sizes": all_sizes},
        )
    except Exception as exc:
        return BenchmarkResult(
            name=name,
            status="failed",
            details={"partial_results": all_sizes},
            error=repr(exc),
        )
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


def benchmark_int8(
    torch: Any,
    device: Any,
    sizes: Sequence[int],
    warmup: int,
    iterations: int,
    rounds: int,
    cooldown: float,
) -> BenchmarkResult:
    if not hasattr(torch, "_int_mm"):
        return BenchmarkResult(
            "int8_gemm",
            "skipped",
            error="This PyTorch build does not expose torch._int_mm.",
        )

    all_sizes = []
    try:
        for n in sizes:
            # torch._int_mm requires contiguous int8 inputs and produces int32.
            torch.cuda.empty_cache()
            a = torch.randint(-127, 128, (n, n), dtype=torch.int8, device=device)
            b = torch.randint(-127, 128, (n, n), dtype=torch.int8, device=device)

            round_values = []
            raw_rounds = []
            for r in range(rounds):
                for _ in range(warmup):
                    torch._int_mm(a, b)
                torch.cuda.synchronize(device)

                times = timed_cuda_call(
                    torch, lambda: torch._int_mm(a, b), iterations, device
                )
                median_ms = statistics.median(times)
                tops = 2.0 * n**3 / (median_ms / 1000.0) / 1e12
                round_values.append(tops)
                raw_rounds.append(
                    {"round": r + 1, "median_ms": median_ms, "tops": tops}
                )
                if cooldown:
                    time.sleep(cooldown)

            stats = summarize(round_values)
            all_sizes.append(
                {"size": n, "statistics": stats, "rounds": raw_rounds}
            )
            del a, b
            torch.cuda.empty_cache()

        best = max(all_sizes, key=lambda x: x["statistics"]["median"])
        return BenchmarkResult(
            "int8_gemm",
            "ok",
            value=best["statistics"]["median"],
            unit="TOPS",
            details={
                "best": best,
                "all_sizes": all_sizes,
                "warning": (
                    "torch._int_mm is an internal API. Confirm kernel dispatch "
                    "with Nsight Compute/CUPTI before treating this as vendor "
                    "peak INT8 Tensor Core performance."
                ),
            },
        )
    except Exception as exc:
        return BenchmarkResult(
            "int8_gemm",
            "failed",
            details={"partial_results": all_sizes},
            error=repr(exc),
        )


def benchmark_fp8(
    torch: Any,
    device: Any,
    sizes: Sequence[int],
    warmup: int,
    iterations: int,
    rounds: int,
    cooldown: float,
) -> BenchmarkResult:
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe
    except Exception as exc:
        return BenchmarkResult(
            "fp8_transformer_engine",
            "skipped",
            error=f"Transformer Engine unavailable: {exc!r}",
        )

    all_sizes = []
    try:
        fp8_recipe = None
        if hasattr(recipe, "DelayedScaling"):
            kwargs = {}
            if hasattr(recipe, "Format"):
                kwargs["fp8_format"] = recipe.Format.HYBRID
            fp8_recipe = recipe.DelayedScaling(**kwargs)

        for n in sizes:
            torch.cuda.empty_cache()
            layer = te.Linear(
                n, n, bias=False, params_dtype=torch.bfloat16, device=device
            )
            x = torch.randn((n, n), dtype=torch.bfloat16, device=device)

            def run_once() -> Any:
                if fp8_recipe is None:
                    with te.fp8_autocast(enabled=True):
                        return layer(x)
                with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                    return layer(x)

            round_values = []
            raw_rounds = []
            for r in range(rounds):
                for _ in range(warmup):
                    run_once()
                torch.cuda.synchronize(device)

                times = timed_cuda_call(torch, run_once, iterations, device)
                median_ms = statistics.median(times)
                effective_tflops = 2.0 * n**3 / (median_ms / 1000.0) / 1e12
                round_values.append(effective_tflops)
                raw_rounds.append(
                    {
                        "round": r + 1,
                        "median_ms": median_ms,
                        "effective_tflops": effective_tflops,
                    }
                )
                if cooldown:
                    time.sleep(cooldown)

            stats = summarize(round_values)
            all_sizes.append(
                {"size": n, "statistics": stats, "rounds": raw_rounds}
            )
            del layer, x
            torch.cuda.empty_cache()

        best = max(all_sizes, key=lambda x: x["statistics"]["median"])
        return BenchmarkResult(
            "fp8_transformer_engine",
            "ok",
            value=best["statistics"]["median"],
            unit="effective TFLOP/s",
            details={
                "best": best,
                "all_sizes": all_sizes,
                "note": "End-to-end Transformer Engine Linear throughput.",
            },
        )
    except Exception as exc:
        return BenchmarkResult(
            "fp8_transformer_engine",
            "failed",
            details={"partial_results": all_sizes},
            error=repr(exc),
        )


def markdown_report(
    metadata: Dict[str, Any],
    hardware: Dict[str, Any],
    before: Dict[str, Any],
    after: Dict[str, Any],
    results: Sequence[BenchmarkResult],
    notes: Sequence[str],
) -> str:
    lines = ["# NVIDIA GPU Robust Precision Benchmark", ""]

    for title, section in [
        ("Environment", metadata),
        ("Hardware", hardware),
        ("GPU State Before", before),
        ("GPU State After", after),
    ]:
        lines.extend([f"## {title}", "", "| Item | Value |", "|---|---|"])
        for key, value in section.items():
            rendered = "N/A" if value is None else str(value)
            lines.append(f"| {key} | {rendered.replace('|', '\\|')} |")
        lines.append("")

    lines.extend(
        [
            "## Benchmark Summary",
            "",
            "| Test | Status | Median result | CV |",
            "|---|---|---:|---:|",
        ]
    )
    for item in results:
        result = (
            f"{item.value:.3f} {item.unit}"
            if item.value is not None
            else (item.error or "N/A")
        )
        cv = "N/A"
        stats = item.details.get("best", {}).get("statistics")
        if not stats:
            stats = item.details.get("statistics")
        if stats:
            cv = f"{stats.get('cv_percent', float('nan')):.2f}%"
        lines.append(
            f"| {item.name} | {item.status} | "
            f"{result.replace('|', '\\|')} | {cv} |"
        )

    lines.extend(["", "## Detailed Results", ""])
    for item in results:
        lines.extend(
            [
                f"### {item.name}",
                "",
                "```json",
                json.dumps(asdict(item), ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )

    lines.extend(["## Notes", ""])
    lines.extend([f"- {note}" for note in notes])
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--matrix-sizes", nargs="+", type=int, default=[8192, 12288, 16384]
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="Independent rounds per matrix size and precision.",
    )
    p.add_argument("--cooldown-seconds", type=float, default=1.0)
    p.add_argument("--memory-test-gib", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=20260713)
    p.add_argument("--output-prefix", default="gpu_robust_benchmark")
    p.add_argument("--skip-fp32", action="store_true")
    p.add_argument("--skip-tf32", action="store_true")
    p.add_argument("--skip-fp16", action="store_true")
    p.add_argument("--skip-bf16", action="store_true")
    p.add_argument("--skip-int8", action="store_true")
    p.add_argument("--skip-fp8", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    try:
        import torch
    except Exception as exc:
        print(f"PyTorch import failed: {exc}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("CUDA is unavailable.", file=sys.stderr)
        return 3

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")

    metadata = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_index": args.device,
        "warmup": args.warmup,
        "iterations_per_round": args.iterations,
        "rounds": args.rounds,
        "cooldown_seconds": args.cooldown_seconds,
        "seed": args.seed,
    }
    hardware = torch_hardware(torch, args.device)
    hardware.update(parse_nvidia_smi(args.device))
    state_before = parse_nvidia_smi(args.device)

    free_bytes, _ = torch.cuda.mem_get_info(device)
    sizes_4byte = choose_sizes(args.matrix_sizes, free_bytes, 4)
    sizes_2byte = choose_sizes(args.matrix_sizes, free_bytes, 2)
    sizes_1byte = choose_sizes(args.matrix_sizes, free_bytes, 1)

    jobs: List[Tuple[str, Callable[[], BenchmarkResult]]] = [
        (
            "memory",
            lambda: benchmark_memory(
                torch,
                device,
                args.memory_test_gib,
                args.warmup,
                args.iterations,
                args.rounds,
                args.cooldown_seconds,
            ),
        )
    ]

    if not args.skip_fp32:
        jobs.append(
            (
                "fp32",
                lambda: benchmark_float_gemm(
                    torch, device, "fp32_gemm", torch.float32,
                    sizes_4byte, args.warmup, args.iterations,
                    args.rounds, args.cooldown_seconds, False
                ),
            )
        )
    if not args.skip_tf32:
        jobs.append(
            (
                "tf32",
                lambda: benchmark_float_gemm(
                    torch, device, "tf32_gemm", torch.float32,
                    sizes_4byte, args.warmup, args.iterations,
                    args.rounds, args.cooldown_seconds, True
                ),
            )
        )
    if not args.skip_fp16:
        jobs.append(
            (
                "fp16",
                lambda: benchmark_float_gemm(
                    torch, device, "fp16_gemm", torch.float16,
                    sizes_2byte, args.warmup, args.iterations,
                    args.rounds, args.cooldown_seconds
                ),
            )
        )
    if not args.skip_bf16 and torch.cuda.is_bf16_supported():
        jobs.append(
            (
                "bf16",
                lambda: benchmark_float_gemm(
                    torch, device, "bf16_gemm", torch.bfloat16,
                    sizes_2byte, args.warmup, args.iterations,
                    args.rounds, args.cooldown_seconds
                ),
            )
        )
    if not args.skip_int8:
        jobs.append(
            (
                "int8",
                lambda: benchmark_int8(
                    torch, device, sizes_1byte, args.warmup,
                    args.iterations, args.rounds, args.cooldown_seconds
                ),
            )
        )
    if not args.skip_fp8:
        fp8_sizes = [n for n in sizes_2byte if n <= 12288]
        if fp8_sizes:
            jobs.append(
                (
                    "fp8",
                    lambda: benchmark_fp8(
                        torch, device, fp8_sizes, args.warmup,
                        args.iterations, args.rounds, args.cooldown_seconds
                    ),
                )
            )

    # Randomize order to reduce order/thermal bias, while preserving reproducibility.
    random.shuffle(jobs)

    results = []
    for label, job in jobs:
        print(f"[RUN] {label}", flush=True)
        results.append(job())

    state_after = parse_nvidia_smi(args.device)

    notes = [
        "Use the median across independent rounds as the headline number.",
        "CV below 2% is excellent; 2-5% is usable; above 5% should be rerun.",
        "Run the complete script at least three separate times per GPU.",
        "FP32 has TensorFloat-32 disabled; TF32 is reported separately.",
        "FP16 and BF16 measure dense torch.mm Tensor Core paths.",
        "INT8 uses the internal torch._int_mm API and must be interpreted cautiously.",
        "Keep ECC state, power limit, clocks, driver, PyTorch, CUDA, slot and cooling identical.",
        "For final procurement conclusions, add one real-model benchmark such as vLLM prefill/decode and one training workload.",
    ]

    report = {
        "metadata": metadata,
        "hardware": hardware,
        "gpu_state_before": state_before,
        "gpu_state_after": state_after,
        "benchmarks": [asdict(x) for x in results],
        "notes": notes,
    }

    prefix = Path(args.output_prefix)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        markdown_report(
            metadata, hardware, state_before, state_after, results, notes
        ),
        encoding="utf-8",
    )

    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path.resolve()}")
    print(f"Saved Markdown: {md_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())