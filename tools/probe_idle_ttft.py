#!/usr/bin/env python3
"""W0-1: Standalone Idle-Gap Warm TTFT & Wired-Memory probe for ds41f-mlx.

Measures warm paired-prefix TTFT after configurable idle gaps (e.g. 0, 15, 60 s)
against a live ds41f HTTP server without modifying the pinned `ds41f-bench-v1`
suite (`tools/bench_workloads.py`). Verifies `cached_tokens > 0` and 0-bit SSE
output parity across every idle gap, and samples macOS wired memory via `vm_stat`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.request

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "bench_workloads_corpus.json.gz"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "deepseek-v4.1-flash"


def sample_macos_memory() -> dict[str, Any]:
    """Read macOS vm_stat page counters (read-only) to observe wired / free GiB."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    except Exception:
        return {"available": False}
    page_match = re.search(r"page size of (\d+) bytes", out)
    page_size = int(page_match.group(1)) if page_match else 16384
    counts: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", line.strip())
        if m:
            counts[m.group(1).strip().lower()] = int(m.group(2))
    wired_pages = counts.get("pages wired down", 0)
    free_pages = counts.get("pages free", 0)
    spec_pages = counts.get("pages speculative", 0)
    inactive_pages = counts.get("pages inactive", 0)
    gib = float(1024**3)
    return {
        "available": True,
        "page_size_bytes": page_size,
        "wired_gib": round(wired_pages * page_size / gib, 3),
        "free_gib": round((free_pages + spec_pages) * page_size / gib, 3),
        "free_plus_inactive_gib": round((free_pages + spec_pages + inactive_pages) * page_size / gib, 3),
    }


def load_prompt_from_corpus(corpus_path: Path, workload: str = "code_gen_32k") -> list[dict[str, Any]]:
    """Extract a deterministic prompt message list from the pinned benchmark corpus."""
    with gzip.open(corpus_path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if workload in data and isinstance(data[workload], dict):
        entry = data[workload]
        if "messages" in entry:
            return list(entry["messages"])
        if "prompt" in entry:
            return [{"role": "user", "content": str(entry["prompt"])}]
    workloads = data.get("workloads")
    if isinstance(workloads, dict) and workload in workloads:
        entry = workloads[workload]
        if "messages" in entry:
            return list(entry["messages"])
        if "prompt" in entry:
            return [{"role": "user", "content": str(entry["prompt"])}]
    # Fallback: pick first text blob in corpus.
    for value in data.values():
        if isinstance(value, str) and len(value) > 256:
            return [{"role": "user", "content": value}]
    raise ValueError(f"Could not find workload {workload!r} in {corpus_path}")


def build_default_messages(corpus_path: Path | None, workload: str, synthetic_repeat: int = 128) -> list[dict[str, Any]]:
    if corpus_path is not None and corpus_path.exists():
        try:
            return load_prompt_from_corpus(corpus_path, workload=workload)
        except Exception:
            pass
    body = (
        "def verify_invariant(slot_id: int, frontier: int) -> bool:\n"
        "    # Deterministic synthetic context block for idle-gap warm TTFT probe.\n"
        "    return slot_id >= 0 and frontier >= 0\n\n"
    ) * max(1, int(synthetic_repeat))
    return [
        {
            "role": "user",
            "content": body + "\nSummarize the three key invariants of verify_invariant in 3 bullet points.",
        }
    ]


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 32,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Send a greedy streaming Chat Completions request and record TTFT, usage, and SSE hash."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t_send = time.perf_counter()
    first_token_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    saw_done = False

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                txt = delta.get("content")
                rc = delta.get("reasoning_content")
                if txt:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    content_parts.append(str(txt))
                if rc:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    reasoning_parts.append(str(rc))

    t_end = time.perf_counter()
    content_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    digest = hashlib.sha256(
        hashlib.sha256(content_text.encode("utf-8")).digest()
        + hashlib.sha256(reasoning_text.encode("utf-8")).digest()
    ).hexdigest()
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(prompt_details.get("cached_tokens", usage.get("cached_tokens", 0)) or 0)
    return {
        "ttft_ms": None if first_token_t is None else round((first_token_t - t_send) * 1000.0, 2),
        "elapsed_ms": round((t_end - t_send) * 1000.0, 2),
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "cached_tokens": cached_tokens,
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "output_sha256": digest,
    }


def run_idle_probe(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    gaps_s: list[float],
    max_tokens: int = 32,
    timeout_s: float = 300.0,
    request_fn: Callable[..., dict[str, Any]] = stream_chat_completion,
    sleep_fn: Callable[[float], None] = time.sleep,
    memory_fn: Callable[[], dict[str, Any]] = sample_macos_memory,
) -> dict[str, Any]:
    """Prime prefix once, then measure warm TTFT across each idle gap in `gaps_s`."""
    mem_before_prime = memory_fn()
    prime = request_fn(base_url, model, messages, max_tokens=max_tokens, timeout_s=timeout_s)
    if not prime.get("saw_done") or prime.get("ttft_ms") is None:
        raise RuntimeError(f"Prime request failed or emitted no tokens: {prime}")

    baseline_sha = prime["output_sha256"]
    trials: list[dict[str, Any]] = []
    baseline_0s_ttft: float | None = None

    for gap in gaps_s:
        gap_f = float(gap)
        if gap_f > 0.0:
            sleep_fn(gap_f)
        mem_pre = memory_fn()
        res = request_fn(base_url, model, messages, max_tokens=max_tokens, timeout_s=timeout_s)
        mem_post = memory_fn()
        sse_exact = (res.get("output_sha256") == baseline_sha) and bool(res.get("saw_done"))
        if gap_f == 0.0 and baseline_0s_ttft is None and res.get("ttft_ms") is not None:
            baseline_0s_ttft = float(res["ttft_ms"])
        delta_ms = (
            None
            if baseline_0s_ttft is None or res.get("ttft_ms") is None
            else round(float(res["ttft_ms"]) - baseline_0s_ttft, 2)
        )
        trials.append(
            {
                "gap_s": gap_f,
                "ttft_ms": res.get("ttft_ms"),
                "delta_vs_0s_ms": delta_ms,
                "elapsed_ms": res.get("elapsed_ms"),
                "prompt_tokens": res.get("prompt_tokens"),
                "cached_tokens": res.get("cached_tokens"),
                "cache_hit": bool((res.get("cached_tokens") or 0) > 0),
                "completion_tokens": res.get("completion_tokens"),
                "sse_exact": sse_exact,
                "output_sha256": res.get("output_sha256"),
                "memory_before_request": mem_pre,
                "memory_after_request": mem_post,
            }
        )

    all_exact = all(t["sse_exact"] for t in trials)
    all_warm = all(t["cache_hit"] for t in trials)
    return {
        "probe": "ds41f-idle-ttft-probe-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "model": model,
        "max_tokens": int(max_tokens),
        "memory_before_prime": mem_before_prime,
        "prime": prime,
        "trials": trials,
        "summary": {
            "all_sse_exact": all_exact,
            "all_warm_cache_hit": all_warm,
            "baseline_0s_ttft_ms": baseline_0s_ttft,
            "max_gap_ttft_ms": max((t["ttft_ms"] for t in trials if t["ttft_ms"] is not None), default=None),
        },
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        "| Gap (s) | TTFT (ms) | Delta vs 0s (ms) | Cached / Prompt | Pre Wired (GiB) | Post Wired (GiB) | SSE Exact |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for t in report["trials"]:
        pre_w = t["memory_before_request"].get("wired_gib", "-")
        post_w = t["memory_after_request"].get("wired_gib", "-")
        delta = "-" if t["delta_vs_0s_ms"] is None else f"{t['delta_vs_0s_ms']:+.2f}"
        ttft = "-" if t["ttft_ms"] is None else f"{t['ttft_ms']:.2f}"
        lines.append(
            f"| {t['gap_s']:.1f} | {ttft} | {delta} | {t['cached_tokens']} / {t['prompt_tokens']} | "
            f"{pre_w} | {post_w} | {'PASS' if t['sse_exact'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--workload", default="code_gen_32k")
    parser.add_argument("--gaps", default="0,15,60", help="Comma-separated idle gaps in seconds")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    gaps = [float(x.strip()) for x in args.gaps.split(",") if x.strip()]
    if not gaps or any(g < 0 for g in gaps):
        parser.error("--gaps must contain non-negative numbers")

    messages = build_default_messages(args.corpus, workload=args.workload)
    report = run_idle_probe(
        base_url=args.base_url,
        model=args.model,
        messages=messages,
        gaps_s=gaps,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    print(format_markdown_table(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["summary"]["all_sse_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
