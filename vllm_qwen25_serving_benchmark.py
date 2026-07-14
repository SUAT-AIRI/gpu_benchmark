#!/usr/bin/env python3
"""
vLLM online serving benchmark for comparing RTX 6000D and RTX PRO 6000.

The script:
1. Starts a local `vllm serve` OpenAI-compatible server.
2. Builds prompts with approximately exact tokenizer lengths.
3. Sends streaming completion requests to measure TTFT, TPOT, E2E latency.
4. Tests:
   - Prefill: 128/1024/4096/8192/16384 input, 8 output, concurrency 1
   - Decode: 128 input, 128/512/1024 output, concurrency 1
   - Concurrency: 1024 input, 256 output, concurrency 1/4/8/16/32/64
5. Samples nvidia-smi during every measured round.
6. Writes JSON and Markdown reports.

Recommended use:
    python vllm_qwen25_serving_benchmark.py \
      --model-path assets/models/Qwen--Qwen2.5-7B-Instruct \
      --device 0 \
      --output-prefix vllm_qwen25_pro6000

The same command and environment should be used on both GPUs.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.request import urlopen, Request
from urllib.error import URLError


@dataclass
class Scenario:
    group: str
    name: str
    input_length: int
    output_length: int
    concurrency: int


@dataclass
class RequestResult:
    status: str
    request_id: int
    prompt_tokens: int
    output_tokens: int = 0
    ttft_ms: Optional[float] = None
    e2e_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    error: Optional[str] = None


@dataclass
class RoundResult:
    round: int
    status: str
    wall_time_ms: Optional[float] = None
    requests_per_second: Optional[float] = None
    input_tokens_per_second: Optional[float] = None
    output_tokens_per_second: Optional[float] = None
    total_tokens_per_second: Optional[float] = None
    power_mean_w: Optional[float] = None
    power_peak_w: Optional[float] = None
    temperature_peak_c: Optional[float] = None
    sm_clock_mean_mhz: Optional[float] = None
    gpu_util_mean_percent: Optional[float] = None
    memory_used_peak_mib: Optional[float] = None
    output_tokens_per_second_per_watt: Optional[float] = None
    requests: List[Dict[str, Any]] = field(default_factory=list)
    telemetry_summary: Dict[str, Any] = field(default_factory=dict)
    raw_telemetry: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


def percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(float(x) for x in values)
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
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
        "cv_percent": std / mean * 100.0 if mean else 0.0,
        "p10": percentile(xs, 0.10),
        "p50": percentile(xs, 0.50),
        "p90": percentile(xs, 0.90),
        "p95": percentile(xs, 0.95),
        "p99": percentile(xs, 0.99),
    }


def parse_scalar(value: str) -> Optional[float]:
    if value is None:
        return None
    value = str(value).strip()
    if value in {"", "N/A", "[N/A]", "Not Supported"}:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    return float(match.group(0)) if match else None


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
    row = [x.strip() for x in out.splitlines()[0].split(",")]
    return dict(zip(fields, row))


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
        values = [parse_scalar(s.get(source, "")) for s in samples]
        result[target] = summarize(values)
    return result


def find_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    last_error = ""
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited early with code {process.returncode}."
            )
        try:
            req = Request(f"{base_url}/health", method="GET")
            with urlopen(req, timeout=2) as response:
                if 200 <= response.status < 300:
                    return
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1.0)
    raise TimeoutError(
        f"vLLM server did not become healthy within {timeout}s. "
        f"Last error: {last_error}"
    )


def terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            process.kill()


def build_exact_length_prompt(tokenizer: Any, target_tokens: int) -> Tuple[str, int]:
    """
    Construct a deterministic text prompt that tokenizes to exactly target_tokens
    whenever possible. Falls back to the closest length not exceeding target.
    """
    if target_tokens < 1:
        raise ValueError("target_tokens must be >= 1")

    unit = " benchmark"
    lo, hi = 1, max(2, target_tokens * 2)
    best_text = unit
    best_len = len(tokenizer.encode(best_text, add_special_tokens=False))

    while lo <= hi:
        mid = (lo + hi) // 2
        text = unit * mid
        length = len(tokenizer.encode(text, add_special_tokens=False))
        if length == target_tokens:
            return text, length
        if length < target_tokens:
            if length > best_len:
                best_text, best_len = text, length
            lo = mid + 1
        else:
            hi = mid - 1

    # Fill the remaining gap with small deterministic fragments.
    fragments = [" test", " data", " hello", " a", "."]
    text = best_text
    current = best_len
    for _ in range(target_tokens * 2):
        if current >= target_tokens:
            break
        improved = False
        for fragment in fragments:
            candidate = text + fragment
            length = len(tokenizer.encode(candidate, add_special_tokens=False))
            if current < length <= target_tokens:
                text, current = candidate, length
                improved = True
                if current == target_tokens:
                    return text, current
                break
        if not improved:
            break
    return text, current


async def consume_streaming_completion(
    session: Any,
    url: str,
    model_name: str,
    prompt: str,
    prompt_tokens: int,
    output_length: int,
    request_id: int,
    timeout_seconds: float,
) -> RequestResult:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": output_length,
        "min_tokens": output_length,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }
    start = time.perf_counter()
    first_token_time: Optional[float] = None
    output_tokens = 0

    try:
        async with session.post(
            url,
            json=payload,
            timeout=timeout_seconds,
        ) as response:
            if response.status != 200:
                body = await response.text()
                return RequestResult(
                    status="failed",
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    error=f"HTTP {response.status}: {body[:1000]}",
                )

            buffer = ""
            async for chunk in response.content.iter_any():
                if not chunk:
                    continue
                buffer += chunk.decode("utf-8", errors="replace")
                while "\n\n" in buffer:
                    event, buffer = buffer.split("\n\n", 1)
                    for line in event.splitlines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choices = obj.get("choices", [])
                        if not choices:
                            continue
                        text = choices[0].get("text", "")
                        if text:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            # Streaming completion chunks are usually one token,
                            # but count is finalized from the requested fixed length.
                            output_tokens += 1

        end = time.perf_counter()
        if first_token_time is None:
            first_token_time = end

        # Because ignore_eos + min_tokens=max_tokens is requested, use the
        # expected output length for stable cross-GPU accounting.
        output_tokens = output_length
        ttft_ms = (first_token_time - start) * 1000.0
        e2e_ms = (end - start) * 1000.0
        tpot_ms = (
            (e2e_ms - ttft_ms) / (output_tokens - 1)
            if output_tokens > 1
            else None
        )
        return RequestResult(
            status="ok",
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            tpot_ms=tpot_ms,
        )
    except Exception as exc:
        return RequestResult(
            status="failed",
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            error=repr(exc),
        )


async def run_concurrent_requests(
    base_url: str,
    model_name: str,
    prompt: str,
    prompt_tokens: int,
    output_length: int,
    concurrency: int,
    timeout_seconds: float,
) -> Tuple[List[RequestResult], float]:
    import aiohttp

    connector = aiohttp.TCPConnector(limit=max(1, concurrency))
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
    ) as session:
        start = time.perf_counter()
        tasks = [
            consume_streaming_completion(
                session=session,
                url=f"{base_url}/v1/completions",
                model_name=model_name,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                output_length=output_length,
                request_id=i,
                timeout_seconds=timeout_seconds,
            )
            for i in range(concurrency)
        ]
        results = await asyncio.gather(*tasks)
        wall_ms = (time.perf_counter() - start) * 1000.0
        return results, wall_ms


def run_round(
    scenario: Scenario,
    prompt: str,
    actual_prompt_tokens: int,
    base_url: str,
    model_name: str,
    device_index: int,
    telemetry_interval: float,
    timeout_seconds: float,
    round_index: int,
) -> RoundResult:
    sampler = TelemetrySampler(device_index, telemetry_interval)
    try:
        sampler.start()
        results, wall_ms = asyncio.run(run_concurrent_requests(
            base_url=base_url,
            model_name=model_name,
            prompt=prompt,
            prompt_tokens=actual_prompt_tokens,
            output_length=scenario.output_length,
            concurrency=scenario.concurrency,
            timeout_seconds=timeout_seconds,
        ))
        raw_telemetry = sampler.stop()
        telemetry = summarize_telemetry(raw_telemetry)

        successful = [r for r in results if r.status == "ok"]
        if not successful:
            return RoundResult(
                round=round_index,
                status="failed",
                wall_time_ms=wall_ms,
                requests=[asdict(r) for r in results],
                telemetry_summary=telemetry,
                raw_telemetry=raw_telemetry,
                error="All requests failed.",
            )

        total_input = sum(r.prompt_tokens for r in successful)
        total_output = sum(r.output_tokens for r in successful)
        wall_seconds = wall_ms / 1000.0
        power = telemetry.get("power_w", {})
        temp = telemetry.get("temperature_c", {})
        clock = telemetry.get("sm_clock_mhz", {})
        util = telemetry.get("gpu_util_percent", {})
        mem = telemetry.get("memory_used_mib", {})
        mean_power = power.get("mean")
        output_tps = total_output / wall_seconds

        return RoundResult(
            round=round_index,
            status="ok" if len(successful) == len(results) else "partial",
            wall_time_ms=wall_ms,
            requests_per_second=len(successful) / wall_seconds,
            input_tokens_per_second=total_input / wall_seconds,
            output_tokens_per_second=output_tps,
            total_tokens_per_second=(total_input + total_output) / wall_seconds,
            power_mean_w=mean_power,
            power_peak_w=power.get("max"),
            temperature_peak_c=temp.get("max"),
            sm_clock_mean_mhz=clock.get("mean"),
            gpu_util_mean_percent=util.get("mean"),
            memory_used_peak_mib=mem.get("max"),
            output_tokens_per_second_per_watt=(
                output_tps / mean_power if mean_power and mean_power > 0 else None
            ),
            requests=[asdict(r) for r in results],
            telemetry_summary=telemetry,
            raw_telemetry=raw_telemetry,
        )
    except Exception as exc:
        try:
            raw_telemetry = sampler.stop()
        except Exception:
            raw_telemetry = []
        return RoundResult(
            round=round_index,
            status="failed",
            telemetry_summary=summarize_telemetry(raw_telemetry),
            raw_telemetry=raw_telemetry,
            error=repr(exc),
        )


def summarize_rounds(rounds: List[RoundResult]) -> Dict[str, Any]:
    successful = [r for r in rounds if r.status in {"ok", "partial"}]
    throughput_metrics = [
        "wall_time_ms",
        "requests_per_second",
        "input_tokens_per_second",
        "output_tokens_per_second",
        "total_tokens_per_second",
        "power_mean_w",
        "power_peak_w",
        "temperature_peak_c",
        "sm_clock_mean_mhz",
        "gpu_util_mean_percent",
        "memory_used_peak_mib",
        "output_tokens_per_second_per_watt",
    ]

    request_results = [
        req
        for rnd in successful
        for req in rnd.requests
        if req.get("status") == "ok"
    ]

    return {
        "successful_rounds": len(successful),
        "failed_rounds": len(rounds) - len(successful),
        "round_metrics": {
            metric: summarize([getattr(r, metric) for r in successful])
            for metric in throughput_metrics
        },
        "request_latency_metrics": {
            "ttft_ms": summarize([x.get("ttft_ms") for x in request_results]),
            "tpot_ms": summarize([x.get("tpot_ms") for x in request_results]),
            "e2e_ms": summarize([x.get("e2e_ms") for x in request_results]),
        },
    }


def build_scenarios(args: argparse.Namespace) -> List[Scenario]:
    scenarios: List[Scenario] = []
    if not args.skip_prefill:
        for input_length in args.prefill_input_lengths:
            scenarios.append(Scenario(
                group="prefill",
                name=f"prefill_in{input_length}_out{args.prefill_output_length}_c1",
                input_length=input_length,
                output_length=args.prefill_output_length,
                concurrency=1,
            ))
    if not args.skip_decode:
        for output_length in args.decode_output_lengths:
            scenarios.append(Scenario(
                group="decode",
                name=f"decode_in{args.decode_input_length}_out{output_length}_c1",
                input_length=args.decode_input_length,
                output_length=output_length,
                concurrency=1,
            ))
    if not args.skip_concurrency:
        for concurrency in args.concurrency_levels:
            scenarios.append(Scenario(
                group="concurrency",
                name=(
                    f"concurrency_in{args.concurrency_input_length}_"
                    f"out{args.concurrency_output_length}_c{concurrency}"
                ),
                input_length=args.concurrency_input_length,
                output_length=args.concurrency_output_length,
                concurrency=concurrency,
            ))
    return scenarios


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# vLLM Online Serving Benchmark",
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
        "| Group | Scenario | Input | Output | Concurrency | Req/s | Input tok/s | Output tok/s | Total tok/s | TTFT P50 | TTFT P90 | TTFT P99 | TPOT P50 | TPOT P90 | TPOT P99 | E2E P50 | E2E P90 | E2E P99 | Peak MiB | Mean W | tok/s/W | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    def stat(d: Dict[str, Any], key: str, field: str = "median") -> str:
        value = d.get(key, {}).get(field)
        return f"{value:.3f}" if isinstance(value, (int, float)) else "N/A"

    for item in report["scenarios"]:
        s = item["scenario"]
        rm = item.get("summary", {}).get("round_metrics", {})
        lm = item.get("summary", {}).get("request_latency_metrics", {})
        lines.append(
            "| {group} | {name} | {inp} | {out} | {c} | {rps} | {itps} | "
            "{otps} | {ttps} | {tt50} | {tt90} | {tt99} | {tp50} | {tp90} | "
            "{tp99} | {e50} | {e90} | {e99} | {mem} | {power} | {eff} | {status} |".format(
                group=s["group"],
                name=s["name"],
                inp=s["input_length"],
                out=s["output_length"],
                c=s["concurrency"],
                rps=stat(rm, "requests_per_second"),
                itps=stat(rm, "input_tokens_per_second"),
                otps=stat(rm, "output_tokens_per_second"),
                ttps=stat(rm, "total_tokens_per_second"),
                tt50=stat(lm, "ttft_ms", "p50"),
                tt90=stat(lm, "ttft_ms", "p90"),
                tt99=stat(lm, "ttft_ms", "p99"),
                tp50=stat(lm, "tpot_ms", "p50"),
                tp90=stat(lm, "tpot_ms", "p90"),
                tp99=stat(lm, "tpot_ms", "p99"),
                e50=stat(lm, "e2e_ms", "p50"),
                e90=stat(lm, "e2e_ms", "p90"),
                e99=stat(lm, "e2e_ms", "p99"),
                mem=stat(rm, "memory_used_peak_mib"),
                power=stat(rm, "power_mean_w"),
                eff=stat(rm, "output_tokens_per_second_per_watt"),
                status=item["status"],
            )
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- TTFT is measured from HTTP request start to the first streamed text chunk.",
        "- TPOT is `(E2E - TTFT) / (output_tokens - 1)`.",
        "- Throughput is aggregate across all concurrent requests.",
        "- Prompt lengths are constructed deterministically and actual token counts are recorded.",
        "- `ignore_eos=True` and `min_tokens=max_tokens` are requested to stabilize output lengths.",
        "- Power and memory are sampled with `nvidia-smi` during each measured round.",
        "- Use identical vLLM, PyTorch, CUDA, ECC, power limit and server flags across GPUs.",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM online serving benchmark.")
    parser.add_argument(
        "--model-path",
        default="assets/models/Qwen--Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="qwen25-benchmark")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--telemetry-interval", type=float, default=0.2)
    parser.add_argument("--server-start-timeout", type=float, default=600.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--output-prefix", default="vllm_qwen25_benchmark")
    parser.add_argument("--server-log", default="vllm_server.log")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--extra-server-arg",
        action="append",
        default=[],
        help="Append one raw argument to `vllm serve`; repeat as needed.",
    )

    parser.add_argument(
        "--prefill-input-lengths",
        nargs="+",
        type=int,
        default=[128, 1024, 4096, 8192, 16384],
    )
    parser.add_argument("--prefill-output-length", type=int, default=8)
    parser.add_argument("--decode-input-length", type=int, default=128)
    parser.add_argument(
        "--decode-output-lengths",
        nargs="+",
        type=int,
        default=[128, 512, 1024],
    )
    parser.add_argument("--concurrency-input-length", type=int, default=1024)
    parser.add_argument("--concurrency-output-length", type=int, default=256)
    parser.add_argument(
        "--concurrency-levels",
        nargs="+",
        type=int,
        default=[1, 4, 8, 16, 32, 64],
    )
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--skip-concurrency", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    try:
        import aiohttp  # noqa: F401
        import torch
        import transformers
        import vllm
        from transformers import AutoTokenizer
    except Exception as exc:
        print(f"Dependency import failed: {exc!r}", file=sys.stderr)
        print(
            "Required: vllm[bench], transformers, aiohttp, torch.",
            file=sys.stderr,
        )
        return 2

    if shutil.which("vllm") is None:
        print("The `vllm` CLI was not found.", file=sys.stderr)
        return 3

    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        print(f"Model path does not exist: {model_path}", file=sys.stderr)
        return 4

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    port = find_free_port(args.port)
    base_url = f"http://{args.host}:{port}"

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )

    scenarios = build_scenarios(args)
    prompts: Dict[int, Tuple[str, int]] = {}
    for target_length in sorted({s.input_length for s in scenarios}):
        text, actual_length = build_exact_length_prompt(tokenizer, target_length)
        prompts[target_length] = (text, actual_length)
        print(
            f"Prompt target={target_length}, actual={actual_length}",
            flush=True,
        )

    server_cmd = [
        "vllm",
        "serve",
        str(model_path),
        "--host",
        args.host,
        "--port",
        str(port),
        "--served-model-name",
        args.served_model_name,
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--disable-log-requests",
    ]
    if args.enforce_eager:
        server_cmd.append("--enforce-eager")
    if args.trust_remote_code:
        server_cmd.append("--trust-remote-code")
    server_cmd.extend(args.extra_server_arg)

    server_log_path = Path(args.server_log)
    server_log_file = server_log_path.open("w", encoding="utf-8")
    print("Starting server:", " ".join(server_cmd), flush=True)
    server_process = subprocess.Popen(
        server_cmd,
        stdout=server_log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.device)},
    )

    report: Dict[str, Any] = {}
    try:
        wait_for_server(base_url, server_process, args.server_start_timeout)
        print(f"vLLM server is ready at {base_url}", flush=True)

        environment = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": getattr(vllm, "__version__", "unknown"),
            "torch_cuda_build": torch.version.cuda,
            "model_path": str(model_path),
            "dtype": args.dtype,
            "device_index_physical": args.device,
            "rounds": args.rounds,
            "warmup_rounds": args.warmup_rounds,
            "telemetry_interval_seconds": args.telemetry_interval,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "server_command": server_cmd,
            "server_log": str(server_log_path.resolve()),
        }
        gpu = query_gpu_state(args.device)

        scenario_reports: List[Dict[str, Any]] = []
        for i, scenario in enumerate(scenarios, start=1):
            prompt, actual_prompt_tokens = prompts[scenario.input_length]
            print(
                f"[{i}/{len(scenarios)}] {scenario.name}: "
                f"actual_input={actual_prompt_tokens}, "
                f"output={scenario.output_length}, "
                f"concurrency={scenario.concurrency}",
                flush=True,
            )

            warmup_failed = False
            for warmup_index in range(args.warmup_rounds):
                warmup = run_round(
                    scenario=scenario,
                    prompt=prompt,
                    actual_prompt_tokens=actual_prompt_tokens,
                    base_url=base_url,
                    model_name=args.served_model_name,
                    device_index=args.device,
                    telemetry_interval=args.telemetry_interval,
                    timeout_seconds=args.request_timeout,
                    round_index=-(warmup_index + 1),
                )
                if warmup.status == "failed":
                    warmup_failed = True
                    print(f"Warmup failed: {warmup.error}", file=sys.stderr)
                    break

            if warmup_failed:
                scenario_reports.append({
                    "scenario": asdict(scenario),
                    "actual_prompt_tokens": actual_prompt_tokens,
                    "status": "failed",
                    "rounds": [],
                    "summary": {},
                    "error": "Warmup failed.",
                })
                continue

            rounds: List[RoundResult] = []
            for round_index in range(1, args.rounds + 1):
                result = run_round(
                    scenario=scenario,
                    prompt=prompt,
                    actual_prompt_tokens=actual_prompt_tokens,
                    base_url=base_url,
                    model_name=args.served_model_name,
                    device_index=args.device,
                    telemetry_interval=args.telemetry_interval,
                    timeout_seconds=args.request_timeout,
                    round_index=round_index,
                )
                rounds.append(result)
                if result.status == "failed":
                    print(
                        f"Round {round_index} failed: {result.error}",
                        file=sys.stderr,
                    )

            successful = [r for r in rounds if r.status in {"ok", "partial"}]
            status = (
                "ok" if len(successful) == args.rounds
                else "partial" if successful
                else "failed"
            )
            scenario_reports.append({
                "scenario": asdict(scenario),
                "actual_prompt_tokens": actual_prompt_tokens,
                "status": status,
                "rounds": [asdict(r) for r in rounds],
                "summary": summarize_rounds(rounds),
                "error": None if successful else "All measured rounds failed.",
            })

        report = {
            "environment": environment,
            "gpu": gpu,
            "measurement_notes": [
                "Online streaming requests are sent to the local vLLM OpenAI-compatible server.",
                "TTFT is request start to first streamed text chunk.",
                "TPOT is (E2E - TTFT) / (output_tokens - 1).",
                "Throughput is aggregate over all concurrent requests.",
                "Prompt construction is deterministic; actual token counts are recorded.",
                "Power and peak memory are sampled asynchronously with nvidia-smi.",
            ],
            "scenarios": scenario_reports,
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
        return 0

    finally:
        terminate_process_tree(server_process)
        server_log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
