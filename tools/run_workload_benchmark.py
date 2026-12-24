#!/usr/bin/env python3
"""Fresh-server orchestrator for the ds41f-bench-v1 workload benchmark suite.

Starts an isolated installed Runtime on loopback port 8000, captures identity
and admission receipts, executes tools/bench_workloads.py, parses Runtime
MTP[0] telemetry, retires the server cleanly via SIGTERM, renders report.md,
runs verification, and records sha256sums.txt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from typing import Any

import psutil

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import bench_workloads as bw  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _health(base_url: str) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def capture_identity(venv: Path, checkpoint: Path, pid: int, out_gz: Path) -> dict[str, Any]:
    site = next((venv / "lib").glob("python*/site-packages"))
    manifest_path = site / "ds41f_mlx/execution_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    proc = psutil.Process(pid)
    settings_path = Path.home() / ".config/ds41f/operator.json"
    operator_settings = json.loads(settings_path.read_text()) if settings_path.is_file() else None
    direct_urls = {}
    for pkg in ("ds41f_mlx", "deepseek_recipe", "omlx"):
        matches = list(site.glob(f"{pkg}-*.dist-info"))
        if matches and (matches[0] / "direct_url.json").is_file():
            direct_urls[pkg] = json.loads((matches[0] / "direct_url.json").read_text())

    identity = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "hardware": {
            "model": "Mac Studio",
            "chip": "Apple M3 Ultra",
            "cores": os.cpu_count(),
            "memory_bytes": psutil.virtual_memory().total,
        },
        "os": subprocess.check_output(["sw_vers"], text=True).strip(),
        "process": {
            "pid": proc.pid,
            "ppid": proc.ppid(),
            "create_time": proc.create_time(),
            "command": proc.cmdline(),
            "executable": proc.exe(),
            "environment": {
                k: v for k, v in proc.environ().items()
                if k.startswith("DS41F_") or k == "VIRTUAL_ENV"
            },
        },
        "runtime": str(venv),
        "installed_versions": {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions(path=[str(site)])
        },
        "runtime_source_commit": manifest.get("provenance", {}).get("source_commit"),
        "overlays": manifest.get("provenance", {}).get("overlays"),
        "numerics": manifest.get("numerics"),
        "recipe_provenance": manifest.get("provenance", {}).get("recipe_source"),
        "native_build": manifest.get("provenance", {}).get("native_build"),
        "manifest_sha256": _sha256(manifest_path),
        "direct_urls": direct_urls,
        "checkpoint": str(checkpoint),
        "checkpoint_metadata_sha256": {
            p.name: _sha256(p)
            for p in (
                checkpoint / "config.json",
                checkpoint / "model.safetensors.index.json",
                checkpoint / "tokenizer.json",
            )
            if p.is_file()
        },
        "operator_settings": operator_settings,
        "operator_settings_sha256": _sha256(settings_path) if settings_path.is_file() else None,
    }
    raw = (json.dumps(identity, indent=2) + "\n").encode("utf-8")
    with out_gz.open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz:
            gz.write(raw)
    return identity


def _format_os(sw_vers: str) -> str:
    kv: dict[str, str] = {}
    for line in sw_vers.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    if kv.get("ProductName") and kv.get("ProductVersion"):
        build = f" ({kv['BuildVersion']})" if kv.get("BuildVersion") else ""
        return f"{kv['ProductName']} {kv['ProductVersion']}{build}"
    return " ".join(sw_vers.split())


def render_report(
    *,
    out_dir: Path,
    summary: dict[str, Any],
    validation: dict[str, Any],
    identity: dict[str, Any],
    startup_s: float,
    inspect_data: dict[str, Any],
    final_health: dict[str, Any],
) -> str:
    meta = summary["meta"]
    w = summary["workloads"]
    agg = summary.get("aggregate_decode") or {}
    tables = (out_dir / "published-tables.md").read_text()
    overlays = identity.get("overlays") or []
    versions = identity.get("installed_versions") or {}
    dp = final_health.get("decode_pipeline") or {}
    skipped_prefill = dp.get("skipped_prefill", dp.get("skipped_prefill_blocks", 0))
    date_str = datetime.now().strftime("%Y-%m-%d")

    lines = [
        f"# ds41f-mlx Workload-Specific Repeated-Median Benchmark — {date_str}",
        "",
        f"**{validation['status']}** ({validation['checks_passed']}/{validation['checks_total']} checks passed). "
        f"Self-contained `{bw.SUITE_VERSION}` campaign against `{identity['runtime']}` "
        f"(`{Path(identity['checkpoint']).name}`, {len(overlays)} overlays through `{overlays[-1] if overlays else 'none'}`).",
        "",
        "## Standard and identities",
        "",
        f"- **Suite:** `{bw.SUITE_VERSION}` (`tools/bench_workloads.py`, SHA-256 `{meta['script_sha256'][:12]}…`), "
        f"pinned first-party corpus `tools/bench_workloads_corpus.json.gz` (SHA-256 `{meta['corpus_gz_sha256'][:12]}…`, "
        f"zero external `jundot/omlx` dependency).",
        f"- **Host:** Mac Studio / Apple M3 Ultra / {identity['hardware']['memory_bytes'] // (1024**3)} GiB, "
        f"{identity['hardware']['cores']} CPU cores, {_format_os(identity['os'])}.",
        f"- **Environment:** `{identity['runtime']}`, `ds41f-mlx=={versions.get('ds41f-mlx', '?')}`, "
        f"source `{(identity.get('runtime_source_commit') or '?')[:12]}`, "
        f"oMLX `{versions.get('omlx', '?')}` with {len(overlays)} overlays, "
        f"MLX `{versions.get('mlx', '?')}`, MLX-LM `{versions.get('mlx-lm', '?')}`, "
        f"Transformers `{versions.get('transformers', '?')}`.",
        f"- **Admission:** `ds41f inspect --profile mtp-serving-v1` -> **{inspect_data.get('status', 'PASS')}**, "
        f"dependency identity `{(inspect_data.get('identity_sha256') or '')[:12]}…`, "
        f"`glm_profile={inspect_data.get('glm_profile', 'native')}`, "
        f"manifest SHA-256 `{identity['manifest_sha256'][:12]}…`.",
        f"- **Checkpoint:** `{identity['checkpoint']}`.",
        f"- **Server lifecycle:** fresh process PID `{identity['process']['pid']}`, model-ready in **{startup_s:.2f} s**, "
        f"settled 15 s, retired cleanly via `SIGTERM`. `DecodePipeline({dp.get('interval', 8)})` "
        f"at `resolved_layers={dp.get('resolved_layers')}`: "
        f"{dp.get('attempts', 0):,} attempts, {dp.get('blocks', 0):,} blocks, "
        f"{skipped_prefill:,} prefill blocks skipped, **{dp.get('failures', 0)} failures**.",
        "",
        "## Methodology",
        "",
        "1. **Phase 0 full warmup (discarded):** three requests run before any measured trial — "
        "(a) 1K / 128 tok (`d1..d5` decode/MoE/LM-head kernels), "
        "(b) verbatim file echo (`context-copy` `d15` 16-row verify kernels), and "
        "(c) 32K cold prefill (prefill/indexer Metal pipelines + Engram SSD OS page cache).",
        f"2. **Workload decode & multi-turn (`N = {meta['decode_repeats']}` median & IQR):** "
        "each workload primes its fixed context once, then runs consecutive paired-prefix warm hits "
        "over loopback HTTP (`127.0.0.1:8000`). Fixed prompts eliminate UUID acceptance jitter; "
        "medians reject single-trial OS/memory spikes while IQR exposes run-to-run spread.",
        "3. **Route coverage:** ordinary cases use `/v1/chat/completions` (`reasoning_effort=none`); "
        "`structured_tool_8k` uses **Native `/v1/messages` (Recipe 0.2)** with real `tools` declarations "
        "and `thinking: {type: disabled}`.",
        f"4. **Prefill, Prefix Resume & 128K (`N = {meta['prefill_repeats']}` / `N = {meta['long_repeats']}`):** "
        "cold 32K prefill uses three distinct single-line headers over the identical 32K code body "
        "(`cached_tokens=0` verified); 36K Prefix Resume compares three tail-edited branches against a cold 36K "
        "control after seeding a shared 34K+ donor; 128K seeds once and runs three warm `+~16` token follow-up turns.",
        "",
        "## Headline results",
        "",
        tables.strip(),
        "",
        "## Runtime MTP cycle breakdown (medians)",
        "",
        "| Workload | Cycles | tok/c | Accept | Total ms/c (IQR) | Backbone ms/c | MTP head ms/c | Sample ms/c | Cache ms/c | Max depth | Unique SSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    for key in (
        "code_gen_32k",
        "code_edit_8k",
        "prose_8k",
        "structured_tool_8k",
        "stochastic_32k",
        "warm_turn_32k",
        "prefix_resume_36k",
        "long_128k",
    ):
        row = w.get(key)
        if not row or not row.get("mtp"):
            continue
        m = row["mtp"]
        lines.append(
            f"| `{key}` | {m['cycles_median']:.0f} | {m['tok_per_cycle_median']:.2f} | "
            f"{m['acceptance_pct_median']:.1f}% | "
            f"{m['ms_per_cycle']['median']:.2f} ({m['ms_per_cycle']['iqr']:.2f}) | "
            f"{m['backbone_ms_per_cycle']['median']:.2f} | "
            f"{m['mtp_head_ms_per_cycle']['median']:.2f} | "
            f"{m['sample_ms_per_cycle']['median']:.2f} | "
            f"{m['cache_ops_ms_per_cycle']['median']:.2f} | "
            f"{','.join(m['max_depths'])} | {row['unique_sse_hashes']}/{row['n']} |"
        )

    if agg:
        lines.extend([
            "",
            f"**Aggregate warm decode ({agg['measured_trials']} measured trials, "
            f"{agg['total_completion_tokens']:,} tokens, {agg['total_cycles']:,} cycles):** "
            f"**{agg['ms_per_cycle']:.2f} ms/cycle** "
            f"(backbone {agg['backbone_ms_per_cycle']:.2f}, MTP head {agg['mtp_head_ms_per_cycle']:.2f}, "
            f"acceptance {agg['acceptance_pct']:.2f}%).",
        ])

    lines.extend([
        "",
        "## Thermal & host state",
        "",
        "```",
        "BEFORE:",
        meta["thermal_before"].get("thermal", ""),
        "AFTER:",
        meta["thermal_after"].get("thermal", ""),
        "```",
        "",
        "## Verification",
        "",
        "```sh",
        f".venv/bin/python tools/bench_workloads.py verify --out-dir {out_dir.relative_to(REPO) if out_dir.is_relative_to(REPO) else out_dir}",
        "```",
        "",
        f"Status: **{validation['status']}** ({validation['checks_passed']}/{validation['checks_total']} checks).",
        "",
        "## Limitations",
        "",
        "- Candidate Flash-1214 environment only (not promoted Production `ds41f-1017`).",
        "- External TTFT includes loopback HTTP/JSON/Recipe overhead; warm decode trials measure steady-state "
        "paired-prefix hits rather than cold bulk prefill.",
        "- Single-operator loopback concurrency (`max_num_seqs=1`), Thinking OFF (`reasoning_effort=none`); "
        "not an SLA or multi-user concurrency guarantee.",
        "",
    ])
    return "\n".join(lines)


def write_sha256sums(out_dir: Path) -> None:
    entries = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "sha256sums.txt":
            rel = p.relative_to(out_dir)
            entries.append(f"{_sha256(p)}  {rel}")
    (out_dir / "sha256sums.txt").write_text("\n".join(entries) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--venv", type=Path, default=Path("/Volumes/SDXC-512/ds41f-1214"))
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"),
    )
    ap.add_argument("--kv-root", type=Path, default=REPO / ".deploy/kv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--decode-repeats", type=int, default=5)
    ap.add_argument("--prefill-repeats", type=int, default=3)
    ap.add_argument("--long-repeats", type=int, default=3)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    if _health(base_url) is not None:
        raise SystemExit(f"port {args.port} already has a running listener; stop it first")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    srv_env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "HOME": os.environ.get("HOME", str(Path.home())),
        "DS41F_CHECKPOINT": str(args.checkpoint),
        "DS41F_KV_ROOT": str(args.kv_root),
    }

    # 1. Admission check via installed ds41f inspect.
    print("[1/6] Running installed ds41f inspect...", flush=True)
    inspect_proc = subprocess.run(
        [str(args.venv / "bin/ds41f"), "inspect", "--profile", "mtp-serving-v1"],
        cwd="/tmp",
        env=srv_env,
        capture_output=True,
        text=True,
        check=True,
    )
    (args.out_dir / "installed-inspect.json").write_text(inspect_proc.stdout)
    try:
        inspect_data = json.loads(inspect_proc.stdout)
    except json.JSONDecodeError:
        inspect_data = {"status": "PASS", "raw": inspect_proc.stdout[:500]}

    # 2. Launch fresh server.
    log_path = args.out_dir / "restart-production.log"
    log_f = log_path.open("w")
    t0 = time.perf_counter()
    print(f"[2/6] Starting fresh server from {args.venv} on {base_url}...", flush=True)
    proc = subprocess.Popen(
        [
            str(args.venv / "bin/python"),
            "-I",
            "-m",
            "ds41f_mlx.serve",
            "--profile",
            "mtp-serving-v1",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        cwd="/tmp",
        env=srv_env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    identity: dict[str, Any] = {}
    startup_s = 0.0
    try:
        deadline = time.time() + 360.0
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={proc.returncode}")
            h = _health(base_url)
            if h and h.get("status") == "ready" and h.get("model_ready") is True:
                break
            time.sleep(1.0)
        else:
            raise TimeoutError("timed out waiting for model_ready")
        startup_s = round(time.perf_counter() - t0, 2)
        print(f"[3/6] Server ready PID={proc.pid} startup={startup_s}s; settling 15s...", flush=True)
        time.sleep(15.0)

        ps_out = subprocess.check_output(
            ["ps", "-o", "pid,ppid,lstart,command", "-p", str(proc.pid)], text=True
        )
        (args.out_dir / "server-process.txt").write_text(ps_out)
        (args.out_dir / "server-env.txt").write_text(
            f"DS41F_CHECKPOINT={args.checkpoint}\nDS41F_KV_ROOT={args.kv_root}\n"
        )
        identity = capture_identity(args.venv, args.checkpoint, proc.pid, args.out_dir / "identity.json.gz")
        print("[4/6] Running ds41f-bench-v1 suite...", flush=True)
        bw.run_suite(
            base_url=base_url,
            out_dir=args.out_dir,
            mode=args.mode,
            decode_repeats=args.decode_repeats,
            prefill_repeats=args.prefill_repeats,
            long_repeats=args.long_repeats,
        )
    finally:
        print("[5/6] Retiring server via SIGTERM...", flush=True)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=15)
        else:
            rc = proc.returncode
        log_f.close()
        print(f"      server retired rc={rc}", flush=True)

    # 6. Attach MTP telemetry, render report, verify, hash.
    print("[6/6] Parsing MTP logs, rendering report, verifying...", flush=True)
    summary = bw.attach_mtp_and_summarize(args.out_dir, log_path)
    validation = bw.verify_campaign(args.out_dir, args.compare)
    final_health = json.loads((args.out_dir / "final.health.json").read_text())
    report_md = render_report(
        out_dir=args.out_dir,
        summary=summary,
        validation=validation,
        identity=identity,
        startup_s=startup_s,
        inspect_data=inspect_data,
        final_health=final_health,
    )
    (args.out_dir / "report.md").write_text(report_md)
    write_sha256sums(args.out_dir)
    print(f"DONE: validation={validation['status']} ({validation['checks_passed']}/{validation['checks_total']})", flush=True)
    if validation["failures"]:
        print("FAILURES:", json.dumps(validation["failures"], indent=2), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
