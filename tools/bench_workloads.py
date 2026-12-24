#!/usr/bin/env python3
"""ds41f-bench-v1: self-contained workload-specific repeated-median benchmark suite.

Replaces the external single-shot jundot/omlx 1K-200K cold campaign with a
deterministic, repo-contained workload suite designed for Mac Studio M3 Ultra
(512 GB) local agent inference:

  - Phase 0 full warmup (discarded): d5 decode, d15 context-copy wide verify,
    and 32K cold prefill (warms Metal JIT pipelines + Engram SSD OS page cache).
  - Workload-specific decode & multi-turn cases (paired-prefix warm hits, N=5
    repeats -> median & IQR, fixed prompts, zero UUID acceptance jitter):
      * code_gen_32k       (32K warm, temp=0, 256 tok, /v1/chat/completions)
      * stochastic_32k     (32K warm, T=1.0 top_p=0.95 seed=fixed, 256 tok, Chat)
      * warm_turn_32k      (32K hit + ~16 new tok, temp=0, 256 tok, Chat)
      * code_edit_8k       (8K warm real-file rewrite, temp=0, 512 tok, Chat)
      * prose_8k           (8K warm technical prose, temp=0, 256 tok, Chat)
      * structured_tool_8k (8K warm tool call, temp=0, 256 tok, Native /v1/messages)
  - Prefill, Prefix Resume & long-context scaling (N=3 repeats -> median & IQR):
      * prefill_32k        (32K cold x3 after warmup, temp=0, 16 tok, Chat)
      * prefix_resume_36k  (36K cold ctrl + donor + edited x3, temp=0, 128 tok, Chat)
      * long_128k          (128K cold seed x1 -> warm + ~16 new tok x3, 256 tok, Chat)

Subcommands:
  build-corpus   Build the pinned immutable corpus snapshot from repo sources.
  run            Execute the benchmark suite against a live server.
  attach-mtp     Parse server MTP[0] logs, compute summary tables, render report.md.
  verify         Audit raw wire SSE, usage invariants, MTP alignment, and optional diff.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any

SUITE_VERSION = "ds41f-bench-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "bench_workloads_corpus.json.gz"
STOCHASTIC_SEED = 20261224

# Pinned repo files for deterministic, first-party corpus construction.
CODE_EDIT_FILES = (
    "ds41f_mlx/serving/generation_policy.py",
    "ds41f_mlx/serving/prefix_resume.py",
)
PROSE_DOC_FILES = (
    "docs/architecture.md",
    "docs/mtp-production-serving.md",
)
TOOL_REVIEW_FILES = (
    "ds41f_mlx/serving/paired_checkpoint.py",
    "ds41f_mlx/serving/capacity.py",
)
WARMUP_VERBATIM_FILE = "ds41f_mlx/serving/generation_policy.py"

WARM_FOLLOWUPS_32K = (
    "Section Alpha: detail five concrete invariants for checkpoint ownership and rollback safety.",
    "Section Bravo: detail five concrete invariants for prefix reuse and cache coherence.",
    "Section Charlie: detail five concrete invariants for decode pipeline scheduling and sync.",
    "Section Delta: detail five concrete invariants for request admission and cancellation.",
    "Section Echo: detail five concrete invariants for telemetry accuracy and failure handling.",
)

WARM_FOLLOWUPS_128K = (
    "Audit One: list six concrete module boundaries and state invariants in the codebase above.",
    "Audit Two: list six concrete caching hazards and guard mechanisms in the codebase above.",
    "Audit Three: list six concrete admission rules and failure boundaries in the codebase above.",
)

NATIVE_MESSAGES_TOOLS = [
    {
        "name": "submit_code_review",
        "description": (
            "Submit a comprehensive structured architectural review of the provided Python modules. "
            "Always provide at least ten detailed findings covering concrete functions, invariants, "
            "edge cases, and actionable recommendations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "module_group": {"type": "string"},
                "overall_assessment": {"type": "string"},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string"},
                            "symbol": {"type": "string"},
                            "category": {
                                "type": "string",
                                "enum": ["correctness", "state_safety", "capacity", "performance", "observability"],
                            },
                            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                            "rationale": {"type": "string"},
                            "recommendation": {"type": "string"},
                        },
                        "required": ["file", "symbol", "category", "severity", "rationale", "recommendation"],
                    },
                },
            },
            "required": ["module_group", "overall_assessment", "findings"],
        },
    },
    {
        "name": "inspect_symbol",
        "description": "Read a specific symbol definition from the workspace repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "symbol": {"type": "string"},
            },
            "required": ["path", "symbol"],
        },
    },
    {
        "name": "run_targeted_tests",
        "description": "Run a focused pytest node against the candidate workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
            },
            "required": ["node_id"],
        },
    },
]

MTP_LOG_PATTERN = re.compile(
    r"MTP\[0\] finish=(?P<finish>\w+) tokens=(?P<tokens>\d+) cycles=(?P<cycles>\d+) "
    r"tok/cycle=(?P<tpc>[\d.]+) accept=(?P<acc>\d+)/(?P<cons>\d+) \((?P<pct>[\d.]+)%\) "
    r"depth\[(?P<depth>[^\]]+)\] emits\[(?P<emits>[^\]]+)\] "
    r"timing\[backbone=(?P<backbone>[\d.]+)ms mtp=(?P<mtp>[\d.]+)ms "
    r"sample=(?P<sample>[\d.]+)ms cache=(?P<cache>[\d.]+)ms\]"
)
MTP_PRIMED_PATTERN = re.compile(r"MTP path activated for uid=0 .*primed=(\d+)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _cut_clean(text: str, target_chars: int) -> str:
    if len(text) <= target_chars:
        return text
    cut = text.rfind("\n", 0, target_chars)
    return text[:cut] if cut > int(target_chars * 0.9) else text[:target_chars]


def build_corpus(repo_root: Path = REPO_ROOT, out_path: Path = DEFAULT_CORPUS_PATH) -> dict[str, Any]:
    """Build deterministic first-party corpus snapshot pinned in tools/."""
    py_files = sorted(
        p for p in (repo_root / "ds41f_mlx").rglob("*.py")
        if "__pycache__" not in p.parts and p.is_file()
    )
    code_parts: list[str] = []
    source_hashes: dict[str, str] = {}
    for path in py_files:
        rel = str(path.relative_to(repo_root))
        raw = path.read_text(encoding="utf-8")
        source_hashes[rel] = sha256_text(raw)
        code_parts.append(f"# ===== FILE: {rel} =====\n\n{raw}\n")
    full_code = "\n".join(code_parts)
    if len(full_code) < 760_000:
        raise RuntimeError(f"ds41f_mlx code stream too small ({len(full_code)} chars)")

    # Distinct non-overlapping or clearly prefixed slices of real ds41f_mlx source,
    # calibrated to exact DeepSeek-V4.1 Recipe 0.2 token budgets (8K / 32K / 36K / 128K).
    code_1k = _cut_clean(full_code[0:5_200], 4_800)
    code_32k_prefill = _cut_clean(full_code[0:134_000], 130_000)
    code_32k_decode = _cut_clean(full_code[145_000:268_000], 118_000)
    code_128k = _cut_clean(full_code[0:486_000], 480_000)

    # Prefix Resume 36K: ~116,000 chars shared prefix (~33.5K tokens > 32,768 strict tile)
    # + ~14,000 chars tail (~3.3K tokens) = ~36.8K tokens total.
    pr_shared = _cut_clean(full_code[300_000:420_000], 116_000)
    pr_donor_tail = _cut_clean(full_code[452_000:468_000], 14_000)
    pr_edited_tails: list[str] = []
    for idx, label in enumerate(("alpha", "beta", "gamma"), start=1):
        block = (
            f"\n# Edited tail revision {idx} ({label}) for deterministic Prefix Resume measurement\n"
            f"def reconcile_strict_cone_{label}(checkpoints, tile_size=8192, revision={idx}):\n"
            f"    \"\"\"Verify strict tile provenance for branch {label} (rev {idx}).\"\"\"\n"
            f"    admitted = []\n"
            f"    for entry in checkpoints:\n"
            f"        strict_end = int(entry.get('strict_end', 0))\n"
            f"        if strict_end >= tile_size and not entry.get('frozen', False):\n"
            f"            admitted.append((entry['id'], strict_end, revision))\n"
            f"    return sorted(admitted, key=lambda item: (-item[1], item[0]))\n"
        )
        # Repeat with numbered suffixes so edited tails are rich, non-degenerate Python (~14K chars).
        chunks = [f"# ===== EDITED TAIL REVISION {idx} ({label}) =====\n"]
        seq = 0
        while sum(len(c) for c in chunks) < 14_200:
            seq += 1
            chunks.append(block.replace(f"_{label}(", f"_{label}_{seq:02d}("))
        pr_edited_tails.append(_cut_clean("".join(chunks), 14_000))

    def _concat_files(rels: tuple[str, ...], max_chars: int | None = None) -> str:
        parts = []
        for rel in rels:
            raw = (repo_root / rel).read_text(encoding="utf-8")
            source_hashes[rel] = sha256_text(raw)
            parts.append(f"# ===== FILE: {rel} =====\n\n{raw}\n")
        joined = "\n".join(parts)
        return _cut_clean(joined, max_chars) if max_chars else joined

    code_edit_context = _concat_files(CODE_EDIT_FILES)
    prose_docs = _concat_files(PROSE_DOC_FILES, max_chars=39_000)
    tool_review_code = _concat_files(TOOL_REVIEW_FILES, max_chars=32_500)
    warmup_verbatim_raw = (repo_root / WARMUP_VERBATIM_FILE).read_text(encoding="utf-8")
    source_hashes[WARMUP_VERBATIM_FILE] = sha256_text(warmup_verbatim_raw)

    doc = {
        "schema": "ds41f.bench-corpus.v1",
        "suite_version": SUITE_VERSION,
        "source_commit": _git_head(repo_root),
        "sections": {
            "code_1k": code_1k,
            "code_32k_prefill": code_32k_prefill,
            "code_32k_decode": code_32k_decode,
            "code_128k": code_128k,
            "code_edit_context": code_edit_context,
            "prose_docs": prose_docs,
            "tool_review_code": tool_review_code,
            "warmup_verbatim_snippet": warmup_verbatim_raw,
            "prefix_resume_shared": pr_shared,
            "prefix_resume_donor_tail": pr_donor_tail,
            "prefix_resume_edited_tails": pr_edited_tails,
        },
        "section_char_counts": {
            "code_1k": len(code_1k),
            "code_32k_prefill": len(code_32k_prefill),
            "code_32k_decode": len(code_32k_decode),
            "code_128k": len(code_128k),
            "code_edit_context": len(code_edit_context),
            "prose_docs": len(prose_docs),
            "tool_review_code": len(tool_review_code),
            "warmup_verbatim_snippet": len(warmup_verbatim_raw),
            "prefix_resume_shared": len(pr_shared),
            "prefix_resume_donor_tail": len(pr_donor_tail),
            "prefix_resume_edited_tails": [len(t) for t in pr_edited_tails],
        },
        "source_files_sha256": dict(sorted(source_hashes.items())),
    }
    payload = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            gz.write(payload)
    return {
        "path": str(out_path),
        "gz_bytes": out_path.stat().st_size,
        "gz_sha256": sha256_bytes(out_path.read_bytes()),
        "json_sha256": sha256_bytes(payload),
        "section_char_counts": doc["section_char_counts"],
    }


def load_corpus(path: Path = DEFAULT_CORPUS_PATH) -> tuple[dict[str, Any], str]:
    raw_gz = path.read_bytes()
    gz_sha = sha256_bytes(raw_gz)
    data = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
    if data.get("schema") != "ds41f.bench-corpus.v1":
        raise ValueError(f"unexpected corpus schema: {data.get('schema')}")
    return data, gz_sha


def _chat_body(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float | None = None,
    seed: int | None = None,
    model: str = "deepseek-v4.1-flash",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    return body


def _messages_body(
    messages: list[dict[str, Any]],
    *,
    system: str,
    tools: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    model: str = "deepseek-flash",
) -> dict[str, Any]:
    return {
        "model": model,
        "system": system,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": {"type": "disabled"},
        "stream": True,
    }


def build_prompt_texts(corpus: dict[str, Any]) -> dict[str, Any]:
    """Derive exact deterministic prompts for all workloads from the pinned corpus."""
    s = corpus["sections"]
    return {
        "warmup_d5": (
            "DS41F-BENCH-V1 WARMUP-D5\n\n"
            + s["code_1k"]
            + "\n\nWrite a concise Python helper class that tracks per-stage timing percentiles "
              "without copying the code above."
        ),
        "warmup_d15": (
            "DS41F-BENCH-V1 WARMUP-D15\n"
            "Output the exact Python file below verbatim from line 1 without any explanation "
            "or markdown fences.\n\n"
            + s["warmup_verbatim_snippet"]
        ),
        "warmup_prefill_32k": (
            "DS41F-BENCH-V1 WARMUP-PREFILL-32K\n\n"
            + s["code_32k_prefill"]
            + "\n\nReply with one short sentence summarizing the package structure."
        ),
        "prefill_32k": [
            (
                f"DS41F-BENCH-V1 COLD-PREFILL-32K-TRIAL-{i}\n\n"
                + s["code_32k_prefill"]
                + "\n\nReply with one short sentence summarizing the package structure."
            )
            for i in (1, 2, 3)
        ],
        "code_gen_32k": (
            "DS41F-BENCH-V1 CODE-GEN-32K\n\n"
            + s["code_32k_decode"]
            + "\n\nDesign and implement a brand-new standalone Python module `session_auditor.py` "
              "that validates checkpoint monotonicity, queue quiescence, and frontier alignment "
              "from JSONL trace streams. Include type annotations, docstrings, dataclasses, "
              "and error classes. Do not quote or copy code from above."
        ),
        "code_edit_8k": (
            "DS41F-BENCH-V1 CODE-EDIT-8K\n"
            "Edit the second file (`ds41f_mlx/serving/prefix_resume.py`) below:\n"
            "1. Rename `DEFAULT_CHUNK_SIZE` to `STRICT_TILE_CHUNK_SIZE` everywhere.\n"
            "2. Rename `PrefixProvenance` to `TilePrefixProvenance` everywhere.\n"
            "Return the complete updated `prefix_resume.py` verbatim from its first line, "
            "preserving all other comments, docstrings, and code exactly. No prose or fences.\n\n"
            + s["code_edit_context"]
        ),
        "prose_8k": (
            "DS41F-BENCH-V1 PROSE-8K\n\n"
            + s["prose_docs"]
            + "\n\nWrite an in-depth original engineering essay explaining the practical trade-offs "
              "between single-active serving, paired target/draft checkpoint ownership, lazy GPU "
              "evaluation boundaries, and fail-closed admission on Apple Silicon unified memory. "
              "Use clear paragraphs and do not quote text verbatim from the documents above."
        ),
        "structured_tool_8k_system": (
            "You are a rigorous local runtime code auditor using the native Messages tool interface. "
            "Always invoke `submit_code_review` with thorough, concrete structured JSON findings."
        ),
        "structured_tool_8k_user": (
            "DS41F-BENCH-V1 STRUCTURED-TOOL-8K\n"
            "Call `submit_code_review` now with at least twelve concrete findings across "
            "`paired_checkpoint.py` and `capacity.py`, specifying exact symbol names, categories, "
            "severities, rationales, and actionable recommendations.\n\n"
            + s["tool_review_code"]
        ),
        "prefix_resume_36k_cold": (
            "DS41F-BENCH-V1 PR36K-COLD-CONTROL\n\n"
            + s["prefix_resume_shared"]
            + s["prefix_resume_edited_tails"][0]
            + "\n\nExplain the key responsibilities and invariants of the final module in detail."
        ),
        "prefix_resume_36k_donor": (
            "DS41F-BENCH-V1 PR36K-DONOR-FAMILY\n\n"
            + s["prefix_resume_shared"]
            + s["prefix_resume_donor_tail"]
            + "\n\nSummarize the key responsibilities in one sentence."
        ),
        "prefix_resume_36k_resumed": [
            (
                "DS41F-BENCH-V1 PR36K-DONOR-FAMILY\n\n"
                + s["prefix_resume_shared"]
                + tail
                + "\n\nExplain the key responsibilities and invariants of the final module in detail."
            )
            for tail in s["prefix_resume_edited_tails"]
        ],
        "long_128k": (
            "DS41F-BENCH-V1 LONG-128K\n\n"
            + s["code_128k"]
            + "\n\nWrite a concise architectural overview of the runtime subsystems shown above, "
              "covering admission, serving, prefill, and checkpoint management."
        ),
    }


def parse_chat_sse(raw: bytes) -> dict[str, Any]:
    """Parse raw /v1/chat/completions SSE wire bytes (order-preserving, deterministic)."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_parts: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    saw_done = False
    event_count = 0

    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        obj = json.loads(payload)
        event_count += 1
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                text_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tool_parts.append(json.dumps(delta["tool_calls"], sort_keys=True))

    prompt_tokens = int((usage or {}).get("prompt_tokens", 0))
    completion_tokens = int((usage or {}).get("completion_tokens", 0))
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached_tokens = int(
        details.get("cached_tokens", (usage or {}).get("prompt_cache_hit_tokens", 0)) or 0
    )
    new_tokens = max(0, prompt_tokens - cached_tokens)
    combined = "".join(reasoning_parts) + "".join(text_parts) + "".join(tool_parts)
    return {
        "protocol": "chat_completions",
        "event_count": event_count,
        "saw_terminal": saw_done,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "new_tokens": new_tokens,
        "completion_tokens": completion_tokens,
        "assistant_text": "".join(text_parts),
        "reasoning_text": "".join(reasoning_parts),
        "output_chars": len(combined),
        "sse_text_sha256": sha256_text(combined),
        "usage": usage,
    }


def parse_messages_sse(raw: bytes) -> dict[str, Any]:
    """Parse raw Native /v1/messages (Recipe 0.2) SSE wire bytes."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_json_parts: list[str] = []
    tool_names: list[str] = []
    usage: dict[str, Any] = {}
    stop_reason: str | None = None
    saw_stop = False
    event_count = 0

    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if not payload:
            continue
        obj = json.loads(payload)
        event_count += 1
        etype = obj.get("type")
        if etype == "message_start":
            msg = obj.get("message") or {}
            if isinstance(msg.get("usage"), dict):
                usage.update(msg["usage"])
        elif etype == "content_block_start":
            cb = obj.get("content_block") or {}
            if cb.get("type") == "tool_use" and cb.get("name"):
                tool_names.append(str(cb["name"]))
        elif etype == "content_block_delta":
            delta = obj.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                text_parts.append(delta["text"])
            elif dtype == "thinking_delta" and delta.get("thinking"):
                thinking_parts.append(delta["thinking"])
            elif dtype == "input_json_delta" and delta.get("partial_json"):
                tool_json_parts.append(delta["partial_json"])
        elif etype == "message_delta":
            delta = obj.get("delta") or {}
            if delta.get("stop_reason") is not None:
                stop_reason = delta["stop_reason"]
            if isinstance(obj.get("usage"), dict):
                usage.update(obj["usage"])
        elif etype == "message_stop":
            saw_stop = True

    input_tokens = int(usage.get("input_tokens", 0) or 0)
    cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
    cache_create = int(usage.get("cache_creation_input_tokens", 0) or 0)
    prompt_tokens = input_tokens + cache_read + cache_create
    new_tokens = input_tokens + cache_create
    completion_tokens = int(usage.get("output_tokens", 0) or 0)

    # Canonical model-output representation (excludes per-request message/tool UUIDs).
    combined = (
        "".join(thinking_parts)
        + "".join(text_parts)
        + "".join(f"<tool:{n}>" for n in tool_names)
        + "".join(tool_json_parts)
    )
    return {
        "protocol": "messages",
        "event_count": event_count,
        "saw_terminal": saw_stop,
        "finish_reason": stop_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cache_read,
        "new_tokens": new_tokens,
        "completion_tokens": completion_tokens,
        "assistant_text": "".join(text_parts),
        "tool_names": tool_names,
        "tool_json_chars": sum(len(x) for x in tool_json_parts),
        "output_chars": len(combined),
        "sse_text_sha256": sha256_text(combined),
        "usage": usage,
    }


def stream_request(
    client: Any,
    *,
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Execute one streaming HTTP request and return raw bytes + exact client timings."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    is_messages = endpoint == "/v1/messages"
    raw_chunks: list[bytes] = []
    line_buf = b""
    first_content_t: float | None = None
    last_content_t: float | None = None

    start_t = time.perf_counter()
    with client.stream("POST", url, json=payload, timeout=timeout_s) as resp:
        status = resp.status_code
        if status != 200:
            err_bytes = resp.read()
            raise RuntimeError(
                f"HTTP {status} from {endpoint}: {err_bytes.decode('utf-8', errors='replace')[:800]}"
            )
        for chunk in resp.iter_bytes():
            if not chunk:
                continue
            now = time.perf_counter()
            raw_chunks.append(chunk)
            line_buf += chunk
            while b"\n" in line_buf:
                raw_line, line_buf = line_buf.split(b"\n", 1)
                line = raw_line.rstrip(b"\r")
                if not line.startswith(b"data: "):
                    continue
                data_bytes = line[6:].strip()
                if not data_bytes or data_bytes == b"[DONE]":
                    continue
                try:
                    obj = json.loads(data_bytes)
                except json.JSONDecodeError:
                    continue
                has_content = False
                if is_messages:
                    et = obj.get("type")
                    if et == "content_block_delta":
                        d = obj.get("delta") or {}
                        if d.get("text") or d.get("partial_json") or d.get("thinking"):
                            has_content = True
                    elif et == "content_block_start":
                        cb = obj.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            has_content = True
                else:
                    choices = obj.get("choices") or []
                    if choices:
                        d = choices[0].get("delta") or {}
                        if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                            has_content = True
                if has_content:
                    if first_content_t is None:
                        first_content_t = now
                    last_content_t = now
    end_t = time.perf_counter()
    raw_bytes = b"".join(raw_chunks)
    parsed = parse_messages_sse(raw_bytes) if is_messages else parse_chat_sse(raw_bytes)
    if not parsed["saw_terminal"]:
        raise RuntimeError(f"stream from {endpoint} ended without terminal SSE sentinel")

    ttft_s = (first_content_t - start_t) if first_content_t is not None else (end_t - start_t)
    gen_span_s = (
        (last_content_t - first_content_t)
        if (first_content_t is not None and last_content_t is not None and last_content_t > first_content_t)
        else 0.0
    )
    e2e_s = end_t - start_t
    comp = parsed["completion_tokens"]
    ptok = parsed["prompt_tokens"]
    gen_tps = (comp / gen_span_s) if (gen_span_s > 0 and comp >= 16) else None
    processing_tps = (ptok / ttft_s) if (ttft_s > 0 and ptok > 0) else None
    return {
        "http_status": status,
        "raw_bytes": raw_bytes,
        "ttft_s": round(ttft_s, 6),
        "gen_span_s": round(gen_span_s, 6),
        "e2e_s": round(e2e_s, 6),
        "gen_tps": round(gen_tps, 3) if gen_tps is not None else None,
        "processing_tps": round(processing_tps, 3) if processing_tps is not None else None,
        **parsed,
    }


def check_idle_health(client: Any, base_url: str, out_path: Path | None = None) -> dict[str, Any]:
    resp = client.get(f"{base_url.rstrip('/')}/health", timeout=15.0)
    resp.raise_for_status()
    data = resp.json()
    if out_path is not None:
        out_path.write_text(json.dumps(data, indent=2) + "\n")
    if (
        data.get("status") != "ready"
        or data.get("model_ready") is not True
        or data.get("active_requests")
        or data.get("queued_requests")
        or data.get("fatal_error")
    ):
        raise RuntimeError(f"server not idle/ready: {data}")
    return data


def host_thermal_snapshot() -> dict[str, str]:
    out: dict[str, str] = {"macos": platform.mac_ver()[0], "python": platform.python_version()}
    for key, cmd in (("thermal", ["pmset", "-g", "therm"]), ("power", ["pmset", "-g", "batt"])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as exc:
            out[key] = f"unavailable: {exc}"
    return out


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (matching NumPy default method='linear')."""
    if not values:
        raise ValueError("empty series")
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * (p / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


def summarize_series(values: list[float]) -> dict[str, float] | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    q1 = percentile(clean, 25.0)
    med = percentile(clean, 50.0)
    q3 = percentile(clean, 75.0)
    return {
        "n": len(clean),
        "median": round(med, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(q3 - q1, 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "mean": round(statistics.fmean(clean), 4),
    }


def _max_depth_label(depth_str: str) -> str:
    if not depth_str:
        return ""
    last = depth_str.split(",")[-1].strip()
    return last.split("=", 1)[0]


def parse_mtp_log_text(log_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last_primed: int | None = None
    for line in log_text.splitlines():
        mp = MTP_PRIMED_PATTERN.search(line)
        if mp:
            last_primed = int(mp.group(1))
            continue
        m = MTP_LOG_PATTERN.search(line)
        if m:
            cycles = int(m["cycles"])
            bb = float(m["backbone"])
            mtp = float(m["mtp"])
            samp = float(m["sample"])
            cache = float(m["cache"])
            tot = bb + mtp + samp + cache
            rows.append(
                {
                    "primed": last_primed,
                    "finish": m["finish"],
                    "tokens": int(m["tokens"]),
                    "cycles": cycles,
                    "tok_per_cycle": float(m["tpc"]),
                    "accepted": int(m["acc"]),
                    "considered": int(m["cons"]),
                    "acceptance_pct": float(m["pct"]),
                    "depth": m["depth"],
                    "max_depth": _max_depth_label(m["depth"]),
                    "emits": m["emits"],
                    "backbone_ms": bb,
                    "mtp_head_ms": mtp,
                    "sample_ms": samp,
                    "cache_ops_ms": cache,
                    "total_decode_ms": round(tot, 3),
                    "ms_per_cycle": round(tot / cycles, 3) if cycles else None,
                    "backbone_ms_per_cycle": round(bb / cycles, 3) if cycles else None,
                    "mtp_head_ms_per_cycle": round(mtp / cycles, 3) if cycles else None,
                    "sample_ms_per_cycle": round(samp / cycles, 3) if cycles else None,
                    "cache_ops_ms_per_cycle": round(cache / cycles, 3) if cycles else None,
                }
            )
    return rows


def run_suite(
    *,
    base_url: str,
    out_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    mode: str = "full",
    decode_repeats: int = 5,
    prefill_repeats: int = 3,
    long_repeats: int = 3,
    chat_model: str = "deepseek-v4.1-flash",
    messages_model: str = "deepseek-flash",
) -> dict[str, Any]:
    """Run the complete ds41f-bench-v1 suite sequentially against a live server."""
    import httpx

    corpus, corpus_gz_sha = load_corpus(corpus_path)
    prompts = build_prompt_texts(corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    wire_dir = out_dir / "wire"
    wire_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "schema": "ds41f.workload-benchmark.v1",
        "suite_version": SUITE_VERSION,
        "mode": mode,
        "base_url": base_url,
        "corpus_path": str(corpus_path),
        "corpus_gz_sha256": corpus_gz_sha,
        "corpus_source_commit": corpus.get("source_commit"),
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "decode_repeats": decode_repeats,
        "prefill_repeats": prefill_repeats,
        "long_repeats": long_repeats,
        "stochastic_seed": STOCHASTIC_SEED,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "thermal_before": host_thermal_snapshot(),
    }
    trials: list[dict[str, Any]] = []

    def save_progress() -> None:
        (out_dir / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
        (out_dir / "suite-meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    with httpx.Client(timeout=900.0) as client:
        check_idle_health(client, base_url, out_dir / "initial.health.json")

        def execute(
            *,
            trial_id: str,
            workload: str,
            role: str,
            endpoint: str,
            payload: dict[str, Any],
            repeat_index: int | None = None,
        ) -> dict[str, Any]:
            check_idle_health(client, base_url)
            print(f"[{len(trials)+1:02d}] {trial_id} ({workload}/{role}, {endpoint}) ...", flush=True)
            res = stream_request(client, base_url=base_url, endpoint=endpoint, payload=payload)
            (wire_dir / f"{trial_id}.request.json").write_text(json.dumps(payload, indent=2) + "\n")
            (wire_dir / f"{trial_id}.sse").write_bytes(res["raw_bytes"])
            (wire_dir / f"{trial_id}.http.json").write_text(
                json.dumps({"status": res["http_status"], "endpoint": endpoint}) + "\n"
            )
            record = {
                "seq": len(trials),
                "trial_id": trial_id,
                "workload": workload,
                "role": role,
                "repeat_index": repeat_index,
                "endpoint": endpoint,
                "protocol": res["protocol"],
                "max_tokens": payload["max_tokens"],
                "temperature": payload.get("temperature", 0.0),
                "seed": payload.get("seed"),
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "new_tokens": res["new_tokens"],
                "completion_tokens": res["completion_tokens"],
                "finish_reason": res["finish_reason"],
                "saw_terminal": res["saw_terminal"],
                "ttft_s": res["ttft_s"],
                "gen_span_s": res["gen_span_s"],
                "e2e_s": res["e2e_s"],
                "gen_tps": res["gen_tps"],
                "processing_tps": res["processing_tps"],
                "output_chars": res["output_chars"],
                "sse_text_sha256": res["sse_text_sha256"],
                "tool_names": res.get("tool_names"),
                "tool_json_chars": res.get("tool_json_chars"),
                "measured_utc": datetime.now(timezone.utc).isoformat(),
            }
            trials.append(record)
            save_progress()
            print(
                f"     prompt={record['prompt_tokens']} cached={record['cached_tokens']} "
                f"new={record['new_tokens']} comp={record['completion_tokens']} "
                f"ttft={record['ttft_s']:.3f}s gen={record['gen_tps']} tok/s "
                f"e2e={record['e2e_s']:.3f}s finish={record['finish_reason']}",
                flush=True,
            )
            return {**record, "assistant_text": res["assistant_text"]}

        # Phase 0: Full discarded warmup (d5 decode + d15 context-copy + 32K prefill / OS cache).
        execute(
            trial_id="warmup_01_d5",
            workload="warmup",
            role="warmup",
            endpoint="/v1/chat/completions",
            payload=_chat_body([{"role": "user", "content": prompts["warmup_d5"]}], max_tokens=128, model=chat_model),
        )
        execute(
            trial_id="warmup_02_d15",
            workload="warmup",
            role="warmup",
            endpoint="/v1/chat/completions",
            payload=_chat_body([{"role": "user", "content": prompts["warmup_d15"]}], max_tokens=96, model=chat_model),
        )
        execute(
            trial_id="warmup_03_prefill_32k",
            workload="warmup",
            role="warmup",
            endpoint="/v1/chat/completions",
            payload=_chat_body(
                [{"role": "user", "content": prompts["warmup_prefill_32k"]}], max_tokens=16, model=chat_model
            ),
        )

        # Case 1: Cold Prefill 32K (N=3, warm OS cache, cached_tokens==0).
        for idx, text in enumerate(prompts["prefill_32k"][:prefill_repeats], start=1):
            execute(
                trial_id=f"prefill_32k_r{idx}",
                workload="prefill_32k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body([{"role": "user", "content": text}], max_tokens=16, model=chat_model),
            )

        # Case 2: Code Generation 32K (prime + N=5 warm paired-prefix hits).
        code32_msgs = [{"role": "user", "content": prompts["code_gen_32k"]}]
        execute(
            trial_id="code_gen_32k_prime",
            workload="code_gen_32k",
            role="prime",
            endpoint="/v1/chat/completions",
            payload=_chat_body(code32_msgs, max_tokens=16, model=chat_model),
        )
        code32_assistant_reply = ""
        for idx in range(1, decode_repeats + 1):
            r = execute(
                trial_id=f"code_gen_32k_r{idx}",
                workload="code_gen_32k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body(code32_msgs, max_tokens=256, model=chat_model),
            )
            if idx == 1:
                code32_assistant_reply = r["assistant_text"]

        # Case 3: Stochastic Sampling 32K (reuses code_gen_32k warm cache, T=1.0 top_p=0.95 seed=fixed, N=5).
        for idx in range(1, decode_repeats + 1):
            execute(
                trial_id=f"stochastic_32k_r{idx}",
                workload="stochastic_32k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body(
                    code32_msgs,
                    max_tokens=256,
                    temperature=1.0,
                    top_p=0.95,
                    seed=STOCHASTIC_SEED,
                    model=chat_model,
                ),
            )

        # Case 4: Warm Multi-Turn +~16 new tokens at 32K (reuses code_gen_32k P+A checkpoint, N=5).
        for idx, followup in enumerate(WARM_FOLLOWUPS_32K[:decode_repeats], start=1):
            msgs = [
                {"role": "user", "content": prompts["code_gen_32k"]},
                {"role": "assistant", "content": code32_assistant_reply},
                {"role": "user", "content": followup},
            ]
            execute(
                trial_id=f"warm_turn_32k_r{idx}",
                workload="warm_turn_32k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body(msgs, max_tokens=256, model=chat_model),
            )

        # Case 5: Code Edit / Rewrite 8K (prime + N=5 warm, 512 tok -> heavy context-copy / wide verify).
        edit8_msgs = [{"role": "user", "content": prompts["code_edit_8k"]}]
        execute(
            trial_id="code_edit_8k_prime",
            workload="code_edit_8k",
            role="prime",
            endpoint="/v1/chat/completions",
            payload=_chat_body(edit8_msgs, max_tokens=16, model=chat_model),
        )
        for idx in range(1, decode_repeats + 1):
            execute(
                trial_id=f"code_edit_8k_r{idx}",
                workload="code_edit_8k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body(edit8_msgs, max_tokens=512, model=chat_model),
            )

        # Case 6: Technical Prose 8K (prime + N=5 warm, 256 tok).
        prose8_msgs = [{"role": "user", "content": prompts["prose_8k"]}]
        execute(
            trial_id="prose_8k_prime",
            workload="prose_8k",
            role="prime",
            endpoint="/v1/chat/completions",
            payload=_chat_body(prose8_msgs, max_tokens=16, model=chat_model),
        )
        for idx in range(1, decode_repeats + 1):
            execute(
                trial_id=f"prose_8k_r{idx}",
                workload="prose_8k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body(prose8_msgs, max_tokens=256, model=chat_model),
            )

        # Case 7: Structured / Tool Call 8K via Native /v1/messages (Recipe 0.2, prime + N=5 warm, 256 tok).
        tool8_msgs = [{"role": "user", "content": prompts["structured_tool_8k_user"]}]
        execute(
            trial_id="structured_tool_8k_prime",
            workload="structured_tool_8k",
            role="prime",
            endpoint="/v1/messages",
            payload=_messages_body(
                tool8_msgs,
                system=prompts["structured_tool_8k_system"],
                tools=NATIVE_MESSAGES_TOOLS,
                max_tokens=16,
                model=messages_model,
            ),
        )
        for idx in range(1, decode_repeats + 1):
            execute(
                trial_id=f"structured_tool_8k_r{idx}",
                workload="structured_tool_8k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/messages",
                payload=_messages_body(
                    tool8_msgs,
                    system=prompts["structured_tool_8k_system"],
                    tools=NATIVE_MESSAGES_TOOLS,
                    max_tokens=256,
                    model=messages_model,
                ),
            )

        # Case 8: Edited-Prefix Resume 36K (cold control x1 + donor x1 + resumed x3).
        execute(
            trial_id="prefix_resume_36k_cold",
            workload="prefix_resume_36k",
            role="cold_control",
            endpoint="/v1/chat/completions",
            payload=_chat_body(
                [{"role": "user", "content": prompts["prefix_resume_36k_cold"]}],
                max_tokens=128,
                model=chat_model,
            ),
        )
        execute(
            trial_id="prefix_resume_36k_donor",
            workload="prefix_resume_36k",
            role="donor",
            endpoint="/v1/chat/completions",
            payload=_chat_body(
                [{"role": "user", "content": prompts["prefix_resume_36k_donor"]}],
                max_tokens=16,
                model=chat_model,
            ),
        )
        for idx, text in enumerate(prompts["prefix_resume_36k_resumed"][:prefill_repeats], start=1):
            execute(
                trial_id=f"prefix_resume_36k_r{idx}",
                workload="prefix_resume_36k",
                role="measured",
                repeat_index=idx,
                endpoint="/v1/chat/completions",
                payload=_chat_body([{"role": "user", "content": text}], max_tokens=128, model=chat_model),
            )

        # Case 9: Long-Context 128K (full mode: cold seed x1 -> warm +~16 tok x3).
        if mode == "full":
            seed128 = execute(
                trial_id="long_128k_cold_seed",
                workload="long_128k",
                role="cold_seed",
                endpoint="/v1/chat/completions",
                payload=_chat_body(
                    [{"role": "user", "content": prompts["long_128k"]}], max_tokens=128, model=chat_model
                ),
            )
            for idx, followup in enumerate(WARM_FOLLOWUPS_128K[:long_repeats], start=1):
                msgs128 = [
                    {"role": "user", "content": prompts["long_128k"]},
                    {"role": "assistant", "content": seed128["assistant_text"]},
                    {"role": "user", "content": followup},
                ]
                execute(
                    trial_id=f"long_128k_warm_r{idx}",
                    workload="long_128k",
                    role="measured",
                    repeat_index=idx,
                    endpoint="/v1/chat/completions",
                    payload=_chat_body(msgs128, max_tokens=256, model=chat_model),
                )

        check_idle_health(client, base_url, out_dir / "final.health.json")

    meta["thermal_after"] = host_thermal_snapshot()
    meta["completed_utc"] = datetime.now(timezone.utc).isoformat()
    meta["total_requests"] = len(trials)
    save_progress()
    return meta


def attach_mtp_and_summarize(out_dir: Path, server_log_path: Path | None = None) -> dict[str, Any]:
    """Attach Runtime MTP[0] stats to trials and build summary.json + markdown tables."""
    meta = json.loads((out_dir / "suite-meta.json").read_text())
    trials = json.loads((out_dir / "trials.json").read_text())
    log_path = server_log_path or (out_dir / "restart-production.log")

    mtp_rows: list[dict[str, Any]] = []
    if log_path.is_file():
        mtp_rows = parse_mtp_log_text(log_path.read_text(encoding="utf-8", errors="replace"))
        if len(mtp_rows) != len(trials):
            raise RuntimeError(
                f"MTP log line count mismatch: {len(mtp_rows)} log lines vs {len(trials)} trials"
            )
        enriched = []
        for trial, mrow in zip(trials, mtp_rows):
            # Allow +-1 for EOS stop token counted inside MTP tokens.
            if abs(mrow["tokens"] - trial["completion_tokens"]) > 2:
                raise RuntimeError(
                    f"MTP alignment token mismatch at {trial['trial_id']}: "
                    f"log={mrow['tokens']} wire={trial['completion_tokens']}"
                )
            trial["mtp"] = mrow
            enriched.append({"seq": trial["seq"], "trial_id": trial["trial_id"], "workload": trial["workload"], "role": trial["role"], **mrow})
        (out_dir / "mtp-runtime-stats.json").write_text(json.dumps(enriched, indent=2) + "\n")
        (out_dir / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")

    def group_summary(workload: str, role: str = "measured") -> dict[str, Any] | None:
        rows = [t for t in trials if t["workload"] == workload and t["role"] == role]
        if not rows:
            return None
        mtp_present = [t["mtp"] for t in rows if t.get("mtp")]
        out: dict[str, Any] = {
            "workload": workload,
            "role": role,
            "n": len(rows),
            "endpoint": rows[0]["endpoint"],
            "protocol": rows[0]["protocol"],
            "temperature": rows[0]["temperature"],
            "seed": rows[0].get("seed"),
            "prompt_tokens": int(round(percentile([r["prompt_tokens"] for r in rows], 50.0))),
            "cached_tokens_median": int(round(percentile([r["cached_tokens"] for r in rows], 50.0))),
            "new_tokens_median": int(round(percentile([r["new_tokens"] for r in rows], 50.0))),
            "completion_tokens_median": int(round(percentile([r["completion_tokens"] for r in rows], 50.0))),
            "completion_tokens_min": min(r["completion_tokens"] for r in rows),
            "completion_tokens_max": max(r["completion_tokens"] for r in rows),
            "ttft_s": summarize_series([r["ttft_s"] for r in rows]),
            "gen_tps": summarize_series([r["gen_tps"] for r in rows if r["gen_tps"] is not None]),
            "processing_tps": summarize_series([r["processing_tps"] for r in rows if r["processing_tps"] is not None]),
            "e2e_s": summarize_series([r["e2e_s"] for r in rows]),
            "unique_sse_hashes": len({r["sse_text_sha256"] for r in rows}),
            "sse_hashes": [r["sse_text_sha256"] for r in rows],
            "finish_reasons": sorted({str(r["finish_reason"]) for r in rows}),
        }
        if mtp_present:
            out["mtp"] = {
                "cycles_median": round(percentile([m["cycles"] for m in mtp_present], 50.0), 1),
                "tok_per_cycle_median": round(percentile([m["tok_per_cycle"] for m in mtp_present], 50.0), 2),
                "acceptance_pct_median": round(percentile([m["acceptance_pct"] for m in mtp_present], 50.0), 1),
                "ms_per_cycle": summarize_series([m["ms_per_cycle"] for m in mtp_present if m["ms_per_cycle"] is not None]),
                "backbone_ms_per_cycle": summarize_series([m["backbone_ms_per_cycle"] for m in mtp_present if m["backbone_ms_per_cycle"] is not None]),
                "mtp_head_ms_per_cycle": summarize_series([m["mtp_head_ms_per_cycle"] for m in mtp_present if m["mtp_head_ms_per_cycle"] is not None]),
                "sample_ms_per_cycle": summarize_series([m["sample_ms_per_cycle"] for m in mtp_present if m["sample_ms_per_cycle"] is not None]),
                "cache_ops_ms_per_cycle": summarize_series([m["cache_ops_ms_per_cycle"] for m in mtp_present if m["cache_ops_ms_per_cycle"] is not None]),
                "max_depths": sorted({m["max_depth"] for m in mtp_present}),
            }
        return out

    workloads: dict[str, Any] = {}
    for w in (
        "code_gen_32k",
        "code_edit_8k",
        "prose_8k",
        "structured_tool_8k",
        "stochastic_32k",
        "warm_turn_32k",
        "prefill_32k",
        "prefix_resume_36k",
        "long_128k",
    ):
        s = group_summary(w, "measured")
        if s is not None:
            workloads[w] = s

    # Attach auxiliary reference controls (Prefix Resume cold control + 128K cold seed).
    pr_cold = group_summary("prefix_resume_36k", "cold_control")
    if pr_cold and "prefix_resume_36k" in workloads:
        cold_ttft = pr_cold["ttft_s"]["median"]
        resumed_ttft = workloads["prefix_resume_36k"]["ttft_s"]["median"]
        workloads["prefix_resume_36k"]["cold_control"] = pr_cold
        workloads["prefix_resume_36k"]["ttft_speedup_vs_cold"] = (
            round(cold_ttft / resumed_ttft, 2) if resumed_ttft > 0 else None
        )

    seed128 = group_summary("long_128k", "cold_seed")
    if seed128 and "long_128k" in workloads:
        workloads["long_128k"]["cold_seed"] = seed128
        warm_ttft = workloads["long_128k"]["ttft_s"]["median"]
        workloads["long_128k"]["ttft_speedup_vs_cold"] = (
            round(seed128["ttft_s"]["median"] / warm_ttft, 1) if warm_ttft > 0 else None
        )

    # Aggregate decode ms/cycle across all warm decode measured trials for single-number trend tracking.
    decode_workload_names = ("code_gen_32k", "code_edit_8k", "prose_8k", "structured_tool_8k", "stochastic_32k", "warm_turn_32k")
    all_decode_rows = [
        t for t in trials if t["workload"] in decode_workload_names and t["role"] == "measured" and t.get("mtp")
    ]
    aggregate_decode = None
    if all_decode_rows:
        tot_cycles = sum(t["mtp"]["cycles"] for t in all_decode_rows)
        tot_ms = sum(t["mtp"]["total_decode_ms"] for t in all_decode_rows)
        tot_bb = sum(t["mtp"]["backbone_ms"] for t in all_decode_rows)
        tot_hd = sum(t["mtp"]["mtp_head_ms"] for t in all_decode_rows)
        tot_acc = sum(t["mtp"]["accepted"] for t in all_decode_rows)
        tot_cons = sum(t["mtp"]["considered"] for t in all_decode_rows)
        aggregate_decode = {
            "measured_trials": len(all_decode_rows),
            "total_completion_tokens": sum(t["completion_tokens"] for t in all_decode_rows),
            "total_cycles": tot_cycles,
            "ms_per_cycle": round(tot_ms / tot_cycles, 3) if tot_cycles else None,
            "backbone_ms_per_cycle": round(tot_bb / tot_cycles, 3) if tot_cycles else None,
            "mtp_head_ms_per_cycle": round(tot_hd / tot_cycles, 3) if tot_cycles else None,
            "acceptance_pct": round(100.0 * tot_acc / tot_cons, 2) if tot_cons else None,
        }

    summary = {
        "schema": "ds41f.workload-benchmark-summary.v1",
        "suite_version": SUITE_VERSION,
        "meta": meta,
        "workloads": workloads,
        "aggregate_decode": aggregate_decode,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "published-tables.md").write_text(render_published_tables(summary))
    return summary


def _fmt_ttft(sec: float) -> str:
    return f"{sec * 1000.0:.0f} ms" if sec < 1.0 else f"{sec:.2f} s"


def _fmt_gen(stat: dict[str, float] | None) -> str:
    if not stat:
        return "—"
    return f"**{stat['median']:.1f}** ({stat['iqr']:.1f})"


def _fmt_mspc(mtp: dict[str, Any] | None) -> str:
    if not mtp or not mtp.get("ms_per_cycle"):
        return "—"
    return f"{mtp['ms_per_cycle']['median']:.2f} ({mtp['ms_per_cycle']['iqr']:.2f})"


def render_published_tables(summary: dict[str, Any]) -> str:
    w = summary["workloads"]
    lines: list[str] = []

    lines.append("### Workload decode & multi-turn (paired-prefix warm hits, N = 5 median)")
    lines.append("")
    lines.append(
        "| Workload | Route | Context / new / gen | TTFT median | Generation tok/s median (IQR) | ms/cycle median (IQR) | MTP tok/c (accept) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    decode_spec = [
        ("code_gen_32k", "Code generation (32K)", "Chat"),
        ("code_edit_8k", "Code edit / rewrite (8K)", "Chat"),
        ("prose_8k", "Technical prose (8K)", "Chat"),
        ("structured_tool_8k", "Structured tool call (8K)", "Messages"),
        ("stochastic_32k", "Stochastic `T=1.0` (32K)", "Chat"),
        ("warm_turn_32k", "Warm multi-turn (+new, 32K)", "Chat"),
    ]
    for key, label, route in decode_spec:
        row = w.get(key)
        if not row:
            continue
        mtp = row.get("mtp") or {}
        mtp_cell = (
            f"{mtp['tok_per_cycle_median']:.2f} ({mtp['acceptance_pct_median']:.1f}%)"
            if mtp
            else "—"
        )
        ctx = f"{row['prompt_tokens']:,} / {row['new_tokens_median']:,} / {row['completion_tokens_median']}"
        lines.append(
            f"| {label} | {route} | {ctx} | {_fmt_ttft(row['ttft_s']['median'])} | "
            f"{_fmt_gen(row['gen_tps'])} | {_fmt_mspc(mtp)} | {mtp_cell} |"
        )

    lines.append("")
    lines.append("### Cold prefill, edited-prefix resume & 128K long context (N = 3 median)")
    lines.append("")
    lines.append(
        "| Workload | Prompt / reused / gen | TTFT median (IQR) | Processing / speedup | Decode tok/s median (IQR) | ms/cycle |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")

    if "prefill_32k" in w:
        r = w["prefill_32k"]
        lines.append(
            f"| Cold prefill (32K, N={r['n']}) | {r['prompt_tokens']:,} / 0 / {r['completion_tokens_median']} | "
            f"**{r['ttft_s']['median']:.2f} s** ({r['ttft_s']['iqr']:.2f} s) | "
            f"**{r['processing_tps']['median']:.1f} tok/s** | — | — |"
        )

    if "prefix_resume_36k" in w:
        r = w["prefix_resume_36k"]
        sp = r.get("ttft_speedup_vs_cold")
        cold_s = r.get("cold_control", {}).get("ttft_s", {}).get("median")
        sp_cell = f"**{sp:.2f}×** vs {cold_s:.2f} s cold" if sp and cold_s else "—"
        mtp = r.get("mtp") or {}
        mspc = f"{mtp['ms_per_cycle']['median']:.2f}" if mtp.get("ms_per_cycle") else "—"
        lines.append(
            f"| Edited-prefix resume (36K, N={r['n']}) | {r['prompt_tokens']:,} / strict cone / {r['completion_tokens_median']} | "
            f"**{r['ttft_s']['median']:.2f} s** ({r['ttft_s']['iqr']:.2f} s) | "
            f"{sp_cell} | {_fmt_gen(r['gen_tps'])} | {mspc} |"
        )

    if "long_128k" in w:
        r = w["long_128k"]
        seed = r.get("cold_seed")
        if seed:
            s_mtp = seed.get("mtp") or {}
            s_mspc = f"{s_mtp['ms_per_cycle']['median']:.2f}" if s_mtp.get("ms_per_cycle") else "—"
            lines.append(
                f"| Long context 128K cold seed (N=1) | {seed['prompt_tokens']:,} / 0 / {seed['completion_tokens_median']} | "
                f"{seed['ttft_s']['median']:.2f} s | **{seed['processing_tps']['median']:.1f} tok/s** | "
                f"{seed['gen_tps']['median']:.1f} | {s_mspc} |"
            )
        sp = r.get("ttft_speedup_vs_cold")
        sp_cell = f"**{sp:.0f}×** lower TTFT" if sp else "—"
        mtp = r.get("mtp") or {}
        mspc = f"{mtp['ms_per_cycle']['median']:.2f}" if mtp.get("ms_per_cycle") else "—"
        lines.append(
            f"| Long context 128K warm turn (N={r['n']}) | {r['prompt_tokens']:,} / {r['cached_tokens_median']:,} / {r['completion_tokens_median']} | "
            f"**{_fmt_ttft(r['ttft_s']['median'])}** ({r['ttft_s']['iqr']*1000:.0f} ms) | "
            f"{sp_cell} | {_fmt_gen(r['gen_tps'])} | {mspc} |"
        )

    lines.append("")
    return "\n".join(lines)


def verify_campaign(out_dir: Path, compare_dir: Path | None = None) -> dict[str, Any]:
    """Verify raw wire SSE receipts, invariants, MTP alignment, and optional comparison."""
    summary = json.loads((out_dir / "summary.json").read_text())
    trials = json.loads((out_dir / "trials.json").read_text())
    wire_dir = out_dir / "wire"
    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. Re-parse every wire SSE file and verify usage + hashes match trials.json.
    for t in trials:
        sse_path = wire_dir / f"{t['trial_id']}.sse"
        check(f"wire_exists:{t['trial_id']}", sse_path.is_file(), str(sse_path))
        if not sse_path.is_file():
            continue
        parsed = (
            parse_messages_sse(sse_path.read_bytes())
            if t["protocol"] == "messages"
            else parse_chat_sse(sse_path.read_bytes())
        )
        ok_wire = (
            parsed["saw_terminal"]
            and parsed["prompt_tokens"] == t["prompt_tokens"]
            and parsed["cached_tokens"] == t["cached_tokens"]
            and parsed["completion_tokens"] == t["completion_tokens"]
            and parsed["sse_text_sha256"] == t["sse_text_sha256"]
        )
        check(
            f"wire_match:{t['trial_id']}",
            ok_wire,
            {
                "prompt": (parsed["prompt_tokens"], t["prompt_tokens"]),
                "cached": (parsed["cached_tokens"], t["cached_tokens"]),
                "comp": (parsed["completion_tokens"], t["completion_tokens"]),
            },
        )

    # 2. Workload-specific cache / suffix / resume / parity invariants.
    for t in trials:
        w, role = t["workload"], t["role"]
        if role != "measured":
            continue
        if w == "prefill_32k":
            check(f"cold_zero_cache:{t['trial_id']}", t["cached_tokens"] == 0, t["cached_tokens"])
        elif w in ("code_gen_32k", "code_edit_8k", "prose_8k", "structured_tool_8k", "stochastic_32k"):
            hit_ratio = t["cached_tokens"] / t["prompt_tokens"] if t["prompt_tokens"] else 0.0
            check(f"warm_hit:{t['trial_id']}", hit_ratio >= 0.995, round(hit_ratio, 5))
            check(f"min_completion:{t['trial_id']}", t["completion_tokens"] >= 128, t["completion_tokens"])
        elif w in ("warm_turn_32k", "long_128k"):
            min_cached = 100_000 if w == "long_128k" else 28_000
            check(f"warm_turn_cached:{t['trial_id']}", t["cached_tokens"] >= min_cached, t["cached_tokens"])
            check(f"warm_turn_short_suffix:{t['trial_id']}", 2 <= t["new_tokens"] <= 24, t["new_tokens"])
            check(f"min_completion:{t['trial_id']}", t["completion_tokens"] >= 128, t["completion_tokens"])
        elif w == "prefix_resume_36k":
            check(f"pr_api_cached_zero:{t['trial_id']}", t["cached_tokens"] == 0, t["cached_tokens"])

    # Greedy repeat self-consistency (identical prompts must produce identical SSE hashes).
    for w in ("code_gen_32k", "code_edit_8k", "prose_8k", "structured_tool_8k"):
        if w in summary["workloads"]:
            uniq = summary["workloads"][w]["unique_sse_hashes"]
            check(f"greedy_repeat_exact:{w}", uniq == 1, uniq)

    # Prefix Resume speedup check.
    if "prefix_resume_36k" in summary["workloads"]:
        sp = summary["workloads"]["prefix_resume_36k"].get("ttft_speedup_vs_cold") or 0.0
        check("prefix_resume_speedup", sp >= 1.5, sp)

    # Structured tool call over Native /v1/messages exercised tools.
    tool_rows = [t for t in trials if t["workload"] == "structured_tool_8k" and t["role"] == "measured"]
    if tool_rows:
        check(
            "native_messages_tool_invoked",
            all(t["protocol"] == "messages" and bool(t.get("tool_names")) for t in tool_rows),
            [t.get("tool_names") for t in tool_rows],
        )

    # Final health check.
    final_health_path = out_dir / "final.health.json"
    if final_health_path.is_file():
        fh = json.loads(final_health_path.read_text())
        dp = fh.get("decode_pipeline") or {}
        ok_health = (
            fh.get("status") == "ready"
            and fh.get("model_ready") is True
            and fh.get("fatal_error") is None
            and fh.get("active_requests") == 0
            and fh.get("queued_requests") == 0
            and dp.get("failures", 0) == 0
        )
        check("final_health_clean", ok_health, {"status": fh.get("status"), "dp_failures": dp.get("failures")})

    # Optional cross-campaign comparison (0-bit parity + metric deltas).
    comparison: dict[str, Any] | None = None
    if compare_dir is not None:
        prev = json.loads((compare_dir / "summary.json").read_text())
        comparison = {"baseline_dir": str(compare_dir), "workloads": {}}
        for name, cur_w in summary["workloads"].items():
            prev_w = prev.get("workloads", {}).get(name)
            if not prev_w:
                continue
            delta: dict[str, Any] = {}
            if cur_w.get("ttft_s") and prev_w.get("ttft_s"):
                a, b = prev_w["ttft_s"]["median"], cur_w["ttft_s"]["median"]
                delta["ttft_pct"] = round((b / a - 1.0) * 100.0, 2) if a > 0 else None
            if cur_w.get("gen_tps") and prev_w.get("gen_tps"):
                a, b = prev_w["gen_tps"]["median"], cur_w["gen_tps"]["median"]
                delta["gen_tps_pct"] = round((b / a - 1.0) * 100.0, 2) if a > 0 else None
            if cur_w.get("mtp", {}).get("ms_per_cycle") and prev_w.get("mtp", {}).get("ms_per_cycle"):
                a = prev_w["mtp"]["ms_per_cycle"]["median"]
                b = cur_w["mtp"]["ms_per_cycle"]["median"]
                delta["ms_per_cycle_pct"] = round((b / a - 1.0) * 100.0, 2) if a > 0 else None
            if cur_w.get("temperature", 0.0) == 0.0:
                delta["sse_exact_vs_baseline"] = cur_w["sse_hashes"] == prev_w["sse_hashes"]
            comparison["workloads"][name] = delta

    result = {
        "schema": "ds41f.workload-benchmark-validation.v1",
        "status": "PASS" if not failures else "FAIL",
        "checks_passed": sum(1 for c in checks if c["ok"]),
        "checks_total": len(checks),
        "failures": failures,
        "comparison": comparison,
    }
    (out_dir / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_prompt_tokens(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    checkpoint: Path = Path("/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"),
) -> dict[str, Any]:
    """Verify exact Recipe 0.2 admission and token counts for every benchmark prompt."""
    import os
    from ds41f_mlx.mtp_identity import config
    from ds41f_mlx.serving.server import load_v41_tokenizer, prepare_request

    os.environ["DS41F_CHECKPOINT"] = str(checkpoint)
    cfg = config(profile="mtp-serving-v1")
    tok = load_v41_tokenizer(cfg.recipe_path)
    corpus, _ = load_corpus(corpus_path)
    prompts = build_prompt_texts(corpus)

    def tok_len(protocol: str, body: dict[str, Any]) -> int:
        prep = prepare_request(
            protocol,
            json.dumps(body).encode("utf-8"),
            tokenizer=tok,
            recipe_path=cfg.recipe_path,
            checkpoint=cfg.checkpoint_path,
            ordinary=True,
        )
        return len(prep.token_ids)

    counts: dict[str, Any] = {}
    counts["warmup_d5"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["warmup_d5"]}], max_tokens=128))
    counts["warmup_d15"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["warmup_d15"]}], max_tokens=96))
    counts["warmup_prefill_32k"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["warmup_prefill_32k"]}], max_tokens=16))
    counts["prefill_32k"] = [
        tok_len("chat_completions", _chat_body([{"role": "user", "content": p}], max_tokens=16))
        for p in prompts["prefill_32k"]
    ]
    counts["code_gen_32k"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["code_gen_32k"]}], max_tokens=256))
    dummy_asst = "def placeholder():\n    return True\n"
    base_turn = tok_len(
        "chat_completions",
        _chat_body([{"role": "user", "content": prompts["code_gen_32k"]}, {"role": "assistant", "content": dummy_asst}], max_tokens=256),
    )
    counts["warm_turn_32k_new_tokens"] = [
        tok_len(
            "chat_completions",
            _chat_body(
                [
                    {"role": "user", "content": prompts["code_gen_32k"]},
                    {"role": "assistant", "content": dummy_asst},
                    {"role": "user", "content": q},
                ],
                max_tokens=256,
            ),
        ) - base_turn
        for q in WARM_FOLLOWUPS_32K
    ]
    counts["code_edit_8k"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["code_edit_8k"]}], max_tokens=512))
    counts["prose_8k"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["prose_8k"]}], max_tokens=256))
    counts["structured_tool_8k_messages"] = tok_len(
        "messages",
        _messages_body(
            [{"role": "user", "content": prompts["structured_tool_8k_user"]}],
            system=prompts["structured_tool_8k_system"],
            tools=NATIVE_MESSAGES_TOOLS,
            max_tokens=256,
        ),
    )
    pr_donor_ids = prepare_request(
        "chat_completions",
        json.dumps(_chat_body([{"role": "user", "content": prompts["prefix_resume_36k_donor"]}], max_tokens=16)).encode("utf-8"),
        tokenizer=tok,
        recipe_path=cfg.recipe_path,
        checkpoint=cfg.checkpoint_path,
        ordinary=True,
    ).token_ids
    pr_resumed_lens = []
    pr_shared_prefix_toks = []
    for p in prompts["prefix_resume_36k_resumed"]:
        ids = prepare_request(
            "chat_completions",
            json.dumps(_chat_body([{"role": "user", "content": p}], max_tokens=128)).encode("utf-8"),
            tokenizer=tok,
            recipe_path=cfg.recipe_path,
            checkpoint=cfg.checkpoint_path,
            ordinary=True,
        ).token_ids
        pr_resumed_lens.append(len(ids))
        lcp = 0
        for a, b in zip(pr_donor_ids, ids):
            if a != b:
                break
            lcp += 1
        pr_shared_prefix_toks.append(lcp)
    counts["prefix_resume_36k"] = {
        "cold_ctrl": tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["prefix_resume_36k_cold"]}], max_tokens=128)),
        "donor": len(pr_donor_ids),
        "resumed_lens": pr_resumed_lens,
        "shared_prefix_tokens": pr_shared_prefix_toks,
        "strict_tile_end": [(x // 8192) * 8192 for x in pr_shared_prefix_toks],
    }
    counts["long_128k"] = tok_len("chat_completions", _chat_body([{"role": "user", "content": prompts["long_128k"]}], max_tokens=128))
    base128 = tok_len(
        "chat_completions",
        _chat_body([{"role": "user", "content": prompts["long_128k"]}, {"role": "assistant", "content": dummy_asst}], max_tokens=256),
    )
    counts["long_128k_warm_new_tokens"] = [
        tok_len(
            "chat_completions",
            _chat_body(
                [
                    {"role": "user", "content": prompts["long_128k"]},
                    {"role": "assistant", "content": dummy_asst},
                    {"role": "user", "content": q},
                ],
                max_tokens=256,
            ),
        ) - base128
        for q in WARM_FOLLOWUPS_128K
    ]
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-corpus", help="Build pinned corpus snapshot")
    p_build.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_build.add_argument("--out", type=Path, default=DEFAULT_CORPUS_PATH)

    p_tok = sub.add_parser("check-tokens", help="Verify exact Recipe 0.2 token counts")
    p_tok.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    p_tok.add_argument("--checkpoint", type=Path, default=Path("/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"))

    p_run = sub.add_parser("run", help="Run benchmark suite against live server")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    p_run.add_argument("--mode", choices=("full", "quick"), default="full")
    p_run.add_argument("--decode-repeats", type=int, default=5)
    p_run.add_argument("--prefill-repeats", type=int, default=3)
    p_run.add_argument("--long-repeats", type=int, default=3)

    p_attach = sub.add_parser("attach-mtp", help="Parse MTP logs and summarize")
    p_attach.add_argument("--out-dir", type=Path, required=True)
    p_attach.add_argument("--server-log", type=Path, default=None)

    p_verify = sub.add_parser("verify", help="Verify wire receipts and invariants")
    p_verify.add_argument("--out-dir", type=Path, required=True)
    p_verify.add_argument("--compare", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "build-corpus":
        info = build_corpus(args.repo_root, args.out)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "check-tokens":
        counts = check_prompt_tokens(args.corpus, args.checkpoint)
        print(json.dumps(counts, indent=2))
        return 0
    if args.cmd == "run":
        meta = run_suite(
            base_url=args.base_url,
            out_dir=args.out_dir,
            corpus_path=args.corpus,
            mode=args.mode,
            decode_repeats=args.decode_repeats,
            prefill_repeats=args.prefill_repeats,
            long_repeats=args.long_repeats,
        )
        print(json.dumps(meta, indent=2))
        return 0
    if args.cmd == "attach-mtp":
        summary = attach_mtp_and_summarize(args.out_dir, args.server_log)
        print(json.dumps(summary["aggregate_decode"], indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_campaign(args.out_dir, args.compare)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
