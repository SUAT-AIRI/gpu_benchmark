#!/usr/bin/env python3
"""
Native Transformers LLM benchmark for single-GPU comparison.

Target model:
    assets/models/Qwen--Qwen2.5-7B-Instruct

Purpose:
- Compare GPUs under the same native PyTorch / Transformers workload.
- Separate model loading, prefill, time-to-first-token, and autoregressive decode.
- Test:
    1) short prompt + long decode
    2) long prompt + short decode
    3) batch-size scaling
- Record latency distributions, throughput, peak CUDA memory, and GPU telemetry.

Important measurement definitions
---------------------------------
prefill_ms:
    One full forward pass over all input tokens with use_cache=True.

ttft_ms:
    In this offline/native benchmark, TTFT is approximated as the prefill
    forward latency plus greedy selection of the first generated token.
    It excludes tokenization, CPU-side request queuing, and text decoding.

decode_ms:
    Time for the remaining generated tokens after the first token, using the
    KV cache and one-token-at-a-time autoregressive forward passes.

output_tokens_per_second:
    Total generated tokens across the batch divided by generation wall time
    (prefill + all decode steps).

decode_tokens_per_second:
    Tokens generated after the first token across the batch divided by
    decode_ms. This isolates steady autoregressive decode more closely.

input_tokens_per_second:
    Total input tokens across the batch divided by prefill_ms.

Power statistics:
    nvidia-smi is sampled only during each measured scenario. tokens/s/W is
    computed using that scenario's mean sampled power. Sampling is asynchronous,
    so treat power efficiency as an engineering estimate rather than a
    laboratory-grade electrical measurement.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class Scenario:
    group: str
    name: str
    input_length: int
    output_length: int
    batch_size: int


@dataclass
class RunResult:
    round: int
    status: str
    input_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: Optional[float] = None
    ttft_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    total_generation_ms: Optional[float] = None
    end_to_end_ms: Optional[float] = None
    input_tokens_per_second: Optional[float] = None
    output_tokens_per_second: Optional[float] = None
    decode_tokens_per_second: Optional[float] = None
    tpot_ms: Optional[float] = None
    peak_allocated_gib: Optional[float] = None
    peak_reserved_gib: Optional[float] = None
    power_mean_w: Optional[float] = None
    power_peak_w: Optional[float] = None
    temperature_peak_c: Optional[float] = None
    sm_clock_mean_mhz: Optional[float] = None
    gpu_util_mean_percent: Optional[float] = None
    output_tokens_per_second_per_watt: Optional[float] = None
    error: Optional[str] = None


@dataclass
class ScenarioResult:
    scenario: Dict[str, Any]
    status: str
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(float(x) for x in values)
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(values: Sequence[Optional[float]]) -> Dict[str, float]:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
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
        "p50": percentile(xs, 0.50),
        "p90": percentile(xs, 0.90),
        "p95": percentile(xs, 0.95),
        "p99": percentile(xs, 0.99),
    }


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


def parse_scalar(value: str) -> Optional[float]:
    value = value.strip()
    if value in {"", "N/A", "[N/A]", "Not Supported"}:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    return float(match.group(0)) if match else None


def query_gpu_state(device_index: int) -> Dict[str, Any]:
    fields = [
        "name",
        "driver_version",
        "memory.total",
        "memory.used",
        "power.limit",
        "power.draw",
        "temperature.gpu",
        "clocks.current.sm",
        "clocks.max.sm",
        "clocks.current.memory",
        "utilization.gpu",
        "utilization.memory",
        "pci.bus_id",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    ]
    code, out, err = run_command([
        "nvidia-smi",
        f"--id={device_index}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ])
    if code != 0 or not out:
        return {"error": err or "nvidia-smi query failed"}
    values = [x.strip() for x in out.splitlines()[0].split(",")]
    return dict(zip(fields, values))


class TelemetrySampler:
    FIELDS = [
        "timestamp",
        "power.draw",
        "temperature.gpu",
        "clocks.current.sm",
        "clocks.current.memory",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
    ]

    def __init__(self, device_index: int, interval_seconds: float) -> None:
        self.device_index = device_index
        self.interval_seconds = interval_seconds
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[Dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
        return self.samples

    def _loop(self) -> None:
        while not self._stop.is_set():
            code, out, _ = run_command([
                "nvidia-smi",
                f"--id={self.device_index}",
                f"--query-gpu={','.join(self.FIELDS)}",
                "--format=csv,noheader,nounits",
            ], timeout=5)
            if code == 0 and out:
                row = [x.strip() for x in out.splitlines()[0].split(",")]
                item = dict(zip(self.FIELDS, row))
                item["monotonic_time"] = time.perf_counter()
                self.samples.append(item)
            self._stop.wait(self.interval_seconds)


def summarize_telemetry(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    mapping = {
        "power.draw": "power_w",
        "temperature.gpu": "temperature_c",
        "clocks.current.sm": "sm_clock_mhz",
        "clocks.current.memory": "memory_clock_mhz",
        "utilization.gpu": "gpu_util_percent",
        "utilization.memory": "memory_util_percent",
        "memory.used": "memory_used_mib",
    }
    result: Dict[str, Any] = {"sample_count": len(samples)}
    for source, target in mapping.items():
        values = [parse_scalar(str(s.get(source, ""))) for s in samples]
        result[target] = summarize(values)
    return result


def cuda_elapsed_ms(torch: Any, start: Any, end: Any) -> float:
    end.synchronize()
    return float(start.elapsed_time(end))


def choose_safe_content_token(tokenizer: Any) -> int:
    forbidden = {
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        getattr(tokenizer, "unk_token_id", None),
    }
    candidates = [
        tokenizer.encode(" benchmark", add_special_tokens=False),
        tokenizer.encode(" test", add_special_tokens=False),
        tokenizer.encode(" data", add_special_tokens=False),
        tokenizer.encode(" hello", add_special_tokens=False),
    ]
    for ids in candidates:
        for token_id in ids:
            if token_id not in forbidden:
                return int(token_id)
    for token_id in range(min(len(tokenizer), 10000)):
        if token_id not in forbidden:
            return token_id
    raise RuntimeError("Could not find a safe non-special token ID.")


def build_fixed_inputs(
    torch: Any,
    tokenizer: Any,
    batch_size: int,
    input_length: int,
    device: Any,
    content_token_id: int,
) -> Tuple[Any, Any]:
    if input_length < 1:
        raise ValueError("input_length must be >= 1")

    input_ids = torch.full(
        (batch_size, input_length),
        fill_value=content_token_id,
        dtype=torch.long,
        device=device,
    )

    bos_id = tokenizer.bos_token_id
    if bos_id is not None:
        input_ids[:, 0] = int(bos_id)

    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    return input_ids, attention_mask


def extract_past_key_values(outputs: Any) -> Any:
    past = getattr(outputs, "past_key_values", None)
    if past is None:
        raise RuntimeError(
            "Model output did not contain past_key_values. Ensure use_cache=True."
        )
    return past


def greedy_next_token(logits: Any) -> Any:
    return logits[:, -1, :].argmax(dim=-1, keepdim=True)


def one_benchmark_round(
    torch: Any,
    model: Any,
    tokenizer: Any,
    device: Any,
    device_index: int,
    scenario: Scenario,
    content_token_id: int,
    telemetry_interval: float,
    round_index: int,
) -> Tuple[RunResult, Dict[str, Any], List[Dict[str, Any]]]:
    sampler = TelemetrySampler(device_index, telemetry_interval)
    try:
        input_ids, attention_mask = build_fixed_inputs(
            torch=torch,
            tokenizer=tokenizer,
            batch_size=scenario.batch_size,
            input_length=scenario.input_length,
            device=device,
            content_token_id=content_token_id,
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        wall_start = time.perf_counter()
        sampler.start()

        # Prefill. CUDA event timing excludes Python/CPU overhead.
        prefill_start = torch.cuda.Event(enable_timing=True)
        prefill_end = torch.cuda.Event(enable_timing=True)
        prefill_start.record()
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )
            first_token = greedy_next_token(outputs.logits)
        prefill_end.record()
        prefill_ms = cuda_elapsed_ms(torch, prefill_start, prefill_end)

        past_key_values = extract_past_key_values(outputs)
        del outputs

        # First generated token is produced from the prefill logits.
        ttft_ms = prefill_ms
        generated_tokens = scenario.batch_size

        # Decode the remaining output tokens one token at a time.
        remaining_steps = max(0, scenario.output_length - 1)
        decode_ms = 0.0

        if remaining_steps > 0:
            current_token = first_token
            current_attention_mask = attention_mask

            decode_start = torch.cuda.Event(enable_timing=True)
            decode_end = torch.cuda.Event(enable_timing=True)
            decode_start.record()

            with torch.inference_mode():
                for _ in range(remaining_steps):
                    current_attention_mask = torch.cat(
                        [
                            current_attention_mask,
                            torch.ones(
                                (scenario.batch_size, 1),
                                dtype=current_attention_mask.dtype,
                                device=device,
                            ),
                        ],
                        dim=1,
                    )
                    outputs = model(
                        input_ids=current_token,
                        attention_mask=current_attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                    current_token = greedy_next_token(outputs.logits)
                    past_key_values = extract_past_key_values(outputs)
                    generated_tokens += scenario.batch_size
                    del outputs

            decode_end.record()
            decode_ms = cuda_elapsed_ms(torch, decode_start, decode_end)

        torch.cuda.synchronize(device)
        end_to_end_ms = (time.perf_counter() - wall_start) * 1000.0
        telemetry_samples = sampler.stop()
        telemetry = summarize_telemetry(telemetry_samples)

        total_generation_ms = prefill_ms + decode_ms
        total_input_tokens = scenario.batch_size * scenario.input_length
        expected_generated_tokens = scenario.batch_size * scenario.output_length

        if generated_tokens != expected_generated_tokens:
            raise RuntimeError(
                f"Generated token accounting mismatch: got {generated_tokens}, "
                f"expected {expected_generated_tokens}"
            )

        input_tps = total_input_tokens / (prefill_ms / 1000.0)
        output_tps = generated_tokens / (total_generation_ms / 1000.0)

        decode_token_count = scenario.batch_size * remaining_steps
        decode_tps = (
            decode_token_count / (decode_ms / 1000.0)
            if decode_token_count > 0 and decode_ms > 0
            else None
        )
        tpot_ms = (
            decode_ms / remaining_steps
            if remaining_steps > 0
            else None
        )

        peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3

        power_stats = telemetry.get("power_w", {})
        temperature_stats = telemetry.get("temperature_c", {})
        sm_clock_stats = telemetry.get("sm_clock_mhz", {})
        util_stats = telemetry.get("gpu_util_percent", {})
        power_mean = power_stats.get("mean")

        run = RunResult(
            round=round_index,
            status="ok",
            input_tokens=total_input_tokens,
            generated_tokens=generated_tokens,
            prefill_ms=prefill_ms,
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
            total_generation_ms=total_generation_ms,
            end_to_end_ms=end_to_end_ms,
            input_tokens_per_second=input_tps,
            output_tokens_per_second=output_tps,
            decode_tokens_per_second=decode_tps,
            tpot_ms=tpot_ms,
            peak_allocated_gib=peak_allocated_gib,
            peak_reserved_gib=peak_reserved_gib,
            power_mean_w=power_mean,
            power_peak_w=power_stats.get("max"),
            temperature_peak_c=temperature_stats.get("max"),
            sm_clock_mean_mhz=sm_clock_stats.get("mean"),
            gpu_util_mean_percent=util_stats.get("mean"),
            output_tokens_per_second_per_watt=(
                output_tps / power_mean if power_mean and power_mean > 0 else None
            ),
        )

        del input_ids, attention_mask, first_token, past_key_values
        if "current_token" in locals():
            del current_token
        if "current_attention_mask" in locals():
            del current_attention_mask
        gc.collect()
        torch.cuda.empty_cache()
        return run, telemetry, telemetry_samples

    except Exception as exc:
        try:
            telemetry_samples = sampler.stop()
        except Exception:
            telemetry_samples = []
        return (
            RunResult(
                round=round_index,
                status="failed",
                error=repr(exc),
            ),
            summarize_telemetry(telemetry_samples),
            telemetry_samples,
        )


def summarize_runs(runs: List[RunResult]) -> Dict[str, Any]:
    successful = [r for r in runs if r.status == "ok"]
    metrics = [
        "prefill_ms",
        "ttft_ms",
        "decode_ms",
        "total_generation_ms",
        "end_to_end_ms",
        "input_tokens_per_second",
        "output_tokens_per_second",
        "decode_tokens_per_second",
        "tpot_ms",
        "peak_allocated_gib",
        "peak_reserved_gib",
        "power_mean_w",
        "power_peak_w",
        "temperature_peak_c",
        "sm_clock_mean_mhz",
        "gpu_util_mean_percent",
        "output_tokens_per_second_per_watt",
    ]
    return {
        "successful_rounds": len(successful),
        "failed_rounds": len(runs) - len(successful),
        "metrics": {
            metric: summarize([getattr(r, metric) for r in successful])
            for metric in metrics
        },
    }


def build_scenarios(args: argparse.Namespace) -> List[Scenario]:
    scenarios: List[Scenario] = []

    for output_length in args.decode_output_lengths:
        scenarios.append(Scenario(
            group="short_input_long_output",
            name=f"decode_in{args.decode_input_length}_out{output_length}_bs1",
            input_length=args.decode_input_length,
            output_length=output_length,
            batch_size=1,
        ))

    for input_length in args.prefill_input_lengths:
        scenarios.append(Scenario(
            group="long_input_short_output",
            name=f"prefill_in{input_length}_out{args.prefill_output_length}_bs1",
            input_length=input_length,
            output_length=args.prefill_output_length,
            batch_size=1,
        ))

    for batch_size in args.batch_sizes:
        scenarios.append(Scenario(
            group="batch_scaling",
            name=(
                f"batch_in{args.batch_input_length}_"
                f"out{args.batch_output_length}_bs{batch_size}"
            ),
            input_length=args.batch_input_length,
            output_length=args.batch_output_length,
            batch_size=batch_size,
        ))

    return scenarios


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Native Transformers LLM Benchmark",
        "",
        "## Environment",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    for key, value in report["environment"].items():
        lines.append(f"| {key} | {str(value).replace('|', chr(92) + '|')} |")

    lines.extend([
        "",
        "## GPU",
        "",
        "| Item | Value |",
        "|---|---|",
    ])
    for key, value in report["gpu"].items():
        lines.append(f"| {key} | {str(value).replace('|', chr(92) + '|')} |")

    lines.extend([
        "",
        "## Scenario Summary",
        "",
        "| Group | Scenario | Input | Output | Batch | Prefill ms | TTFT ms | Decode tok/s | Output tok/s | Peak alloc GiB | Mean W | tok/s/W | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    def med(metrics: Dict[str, Any], name: str) -> str:
        value = metrics.get(name, {}).get("median")
        return f"{value:.3f}" if isinstance(value, (int, float)) else "N/A"

    for item in report["scenarios"]:
        scenario = item["scenario"]
        metrics = item.get("summary", {}).get("metrics", {})
        lines.append(
            "| {group} | {name} | {inp} | {out} | {bs} | {prefill} | "
            "{ttft} | {decode_tps} | {out_tps} | {mem} | {power} | "
            "{eff} | {status} |".format(
                group=scenario["group"],
                name=scenario["name"],
                inp=scenario["input_length"],
                out=scenario["output_length"],
                bs=scenario["batch_size"],
                prefill=med(metrics, "prefill_ms"),
                ttft=med(metrics, "ttft_ms"),
                decode_tps=med(metrics, "decode_tokens_per_second"),
                out_tps=med(metrics, "output_tokens_per_second"),
                mem=med(metrics, "peak_allocated_gib"),
                power=med(metrics, "power_mean_w"),
                eff=med(metrics, "output_tokens_per_second_per_watt"),
                status=item["status"],
            )
        )

    lines.extend([
        "",
        "## Metric Definitions",
        "",
        "- `prefill_ms`: full prompt forward latency with KV cache construction.",
        "- `ttft_ms`: offline approximation equal to prefill latency plus first-token greedy selection.",
        "- `decode_tokens_per_second`: tokens after the first generated token, divided by decode time.",
        "- `output_tokens_per_second`: all generated tokens divided by prefill plus decode GPU time.",
        "- `tpot_ms`: mean per decode step after the first token.",
        "- Peak CUDA memory is measured with PyTorch allocator statistics.",
        "- Power telemetry is sampled asynchronously using `nvidia-smi` during each measured round.",
        "",
        "## Detailed JSON",
        "",
        "```json",
        json.dumps(report["scenarios"], ensure_ascii=False, indent=2),
        "```",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Native Transformers benchmark for Qwen2.5-7B-Instruct."
    )
    parser.add_argument(
        "--model-path",
        default="assets/models/Qwen--Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16"],
        default="bfloat16",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--telemetry-interval", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--output-prefix", default="qwen25_native_benchmark")

    parser.add_argument("--decode-input-length", type=int, default=128)
    parser.add_argument(
        "--decode-output-lengths",
        nargs="+",
        type=int,
        default=[512, 1024],
    )

    parser.add_argument(
        "--prefill-input-lengths",
        nargs="+",
        type=int,
        default=[1024, 4096, 8192, 16384],
    )
    parser.add_argument("--prefill-output-length", type=int, default=8)

    parser.add_argument("--batch-input-length", type=int, default=1024)
    parser.add_argument("--batch-output-length", type=int, default=256)
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 4, 8, 16],
    )

    parser.add_argument(
        "--skip-decode-scenarios",
        action="store_true",
    )
    parser.add_argument(
        "--skip-prefill-scenarios",
        action="store_true",
    )
    parser.add_argument(
        "--skip-batch-scenarios",
        action="store_true",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        print(f"Dependency import failed: {exc!r}", file=sys.stderr)
        print(
            "Install with: pip install -U torch transformers accelerate safetensors",
            file=sys.stderr,
        )
        return 2

    if not torch.cuda.is_available():
        print("CUDA is unavailable.", file=sys.stderr)
        return 3

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Model path does not exist: {model_path}", file=sys.stderr)
        return 4

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    dtype = (
        torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    )

    tokenizer_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    tokenizer_load_seconds = time.perf_counter() - tokenizer_start

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has neither pad_token_id nor eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "local_files_only": True,
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    gpu_before_load = query_gpu_state(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    model_load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        **model_kwargs,
    )
    model.to(device)
    model.eval()
    torch.cuda.synchronize(device)
    model_load_seconds = time.perf_counter() - model_load_start

    model_memory_allocated_gib = torch.cuda.memory_allocated(device) / 1024**3
    model_memory_reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
    model_load_peak_allocated_gib = (
        torch.cuda.max_memory_allocated(device) / 1024**3
    )

    content_token_id = choose_safe_content_token(tokenizer)

    scenarios = build_scenarios(args)
    if args.skip_decode_scenarios:
        scenarios = [s for s in scenarios if s.group != "short_input_long_output"]
    if args.skip_prefill_scenarios:
        scenarios = [s for s in scenarios if s.group != "long_input_short_output"]
    if args.skip_batch_scenarios:
        scenarios = [s for s in scenarios if s.group != "batch_scaling"]

    environment = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "model_path": str(model_path.resolve()),
        "dtype": str(dtype),
        "device_index": args.device,
        "rounds": args.rounds,
        "warmup_rounds": args.warmup_rounds,
        "telemetry_interval_seconds": args.telemetry_interval,
        "seed": args.seed,
        "attn_implementation_requested": args.attn_implementation,
        "tokenizer_load_seconds": tokenizer_load_seconds,
        "model_load_seconds": model_load_seconds,
        "model_memory_allocated_gib": model_memory_allocated_gib,
        "model_memory_reserved_gib": model_memory_reserved_gib,
        "model_load_peak_allocated_gib": model_load_peak_allocated_gib,
        "content_token_id": content_token_id,
    }

    gpu = query_gpu_state(args.device)
    gpu["torch_device_name"] = torch.cuda.get_device_name(args.device)
    gpu["compute_capability"] = ".".join(
        str(x) for x in torch.cuda.get_device_capability(args.device)
    )
    gpu["gpu_before_model_load"] = gpu_before_load

    scenario_results: List[ScenarioResult] = []

    for index, scenario in enumerate(scenarios, start=1):
        print(
            f"[{index}/{len(scenarios)}] {scenario.name}: "
            f"input={scenario.input_length}, output={scenario.output_length}, "
            f"batch={scenario.batch_size}",
            flush=True,
        )

        # Warm-up rounds are intentionally not included in reported statistics.
        warmup_failed = False
        for warmup_index in range(args.warmup_rounds):
            warmup_run, _, _ = one_benchmark_round(
                torch=torch,
                model=model,
                tokenizer=tokenizer,
                device=device,
                device_index=args.device,
                scenario=scenario,
                content_token_id=content_token_id,
                telemetry_interval=args.telemetry_interval,
                round_index=-(warmup_index + 1),
            )
            if warmup_run.status != "ok":
                warmup_failed = True
                print(
                    f"  Warm-up failed: {warmup_run.error}",
                    file=sys.stderr,
                )
                break

        if warmup_failed:
            scenario_results.append(ScenarioResult(
                scenario=asdict(scenario),
                status="failed",
                error="Warm-up round failed.",
            ))
            continue

        runs: List[RunResult] = []
        telemetry_summaries: List[Dict[str, Any]] = []
        raw_telemetry: List[List[Dict[str, Any]]] = []

        for round_index in range(1, args.rounds + 1):
            run, telemetry_summary, telemetry_samples = one_benchmark_round(
                torch=torch,
                model=model,
                tokenizer=tokenizer,
                device=device,
                device_index=args.device,
                scenario=scenario,
                content_token_id=content_token_id,
                telemetry_interval=args.telemetry_interval,
                round_index=round_index,
            )
            runs.append(run)
            telemetry_summaries.append(telemetry_summary)
            raw_telemetry.append(telemetry_samples)
            if run.status != "ok":
                print(
                    f"  Round {round_index} failed: {run.error}",
                    file=sys.stderr,
                )

        successful = [r for r in runs if r.status == "ok"]
        status = "ok" if len(successful) == args.rounds else (
            "partial" if successful else "failed"
        )
        scenario_results.append(ScenarioResult(
            scenario=asdict(scenario),
            status=status,
            rounds=[asdict(r) for r in runs],
            summary={
                **summarize_runs(runs),
                "telemetry_by_round": telemetry_summaries,
                "raw_telemetry_by_round": raw_telemetry,
            },
            error=None if successful else "All measured rounds failed.",
        ))

    report = {
        "environment": environment,
        "gpu": gpu,
        "measurement_notes": [
            "Inputs are exact token counts built from a repeated non-special token.",
            "Generation is greedy and manually stepped; EOS does not stop the run.",
            "Prefill and decode are measured separately with CUDA events.",
            "TTFT excludes tokenizer time, CPU scheduling, network, and detokenization.",
            "Peak memory is reported from the PyTorch CUDA allocator.",
            "nvidia-smi power sampling is asynchronous and scenario-local.",
            "Use identical software, clocks, ECC state, power limit, and cooling across GPUs.",
        ],
        "scenarios": [asdict(x) for x in scenario_results],
    }

    prefix = Path(args.output_prefix)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"Saved JSON: {json_path.resolve()}")
    print(f"Saved Markdown: {md_path.resolve()}")
    print(md_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
