"""Model-free unit and admission tests for the ds41f-bench-v1 workload benchmark suite."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ds41f_mlx.serving.messages_admission import convert_messages
from ds41f_mlx.serving.ordinary_admission import convert_ordinary
from tools import bench_workloads as bw


def test_pinned_corpus_loads_and_covers_all_workloads():
    assert bw.DEFAULT_CORPUS_PATH.is_file(), "run `tools/bench_workloads.py build-corpus` first"
    corpus, sha = bw.load_corpus(bw.DEFAULT_CORPUS_PATH)
    assert len(sha) == 64
    prompts = bw.build_prompt_texts(corpus)
    assert len(prompts["prefill_32k"]) == 3
    assert len(prompts["prefix_resume_36k_resumed"]) == 3
    assert len(set(prompts["prefill_32k"])) == 3
    assert len(set(prompts["prefix_resume_36k_resumed"])) == 3
    # Prefix Resume shared prefix must match between donor and all 3 edited variants.
    donor = prompts["prefix_resume_36k_donor"]
    for edited in prompts["prefix_resume_36k_resumed"]:
        assert edited[:110_000] == donor[:110_000]
        assert edited != donor
    # Cold control must diverge at line 1 so it never hits the donor prefix.
    assert prompts["prefix_resume_36k_cold"][:40] != donor[:40]
    assert len(prompts["long_128k"]) >= 470_000


def test_all_benchmark_payloads_pass_serving_admission():
    import deepseek_recipe

    corpus, _ = bw.load_corpus(bw.DEFAULT_CORPUS_PATH)
    prompts = bw.build_prompt_texts(corpus)

    chat_bodies = [
        bw._chat_body([{"role": "user", "content": prompts["warmup_d5"]}], max_tokens=128),
        bw._chat_body([{"role": "user", "content": prompts["code_gen_32k"]}], max_tokens=256),
        bw._chat_body(
            [{"role": "user", "content": prompts["code_gen_32k"]}],
            max_tokens=256,
            temperature=1.0,
            top_p=0.95,
            seed=bw.STOCHASTIC_SEED,
        ),
        bw._chat_body(
            [
                {"role": "user", "content": prompts["code_gen_32k"]},
                {"role": "assistant", "content": "def sample(): pass"},
                {"role": "user", "content": bw.WARM_FOLLOWUPS_32K[0]},
            ],
            max_tokens=256,
        ),
        bw._chat_body([{"role": "user", "content": prompts["code_edit_8k"]}], max_tokens=512),
        bw._chat_body([{"role": "user", "content": prompts["prose_8k"]}], max_tokens=256),
    ]
    msg_body = bw._messages_body(
        [{"role": "user", "content": prompts["structured_tool_8k_user"]}],
        system=prompts["structured_tool_8k_system"],
        tools=bw.NATIVE_MESSAGES_TOOLS,
        max_tokens=256,
    )
    for body in chat_bodies:
        assert body["stream"] is True and body["reasoning_effort"] == "none"
    assert msg_body["stream"] is True and msg_body["thinking"] == {"type": "disabled"}
    assert len(msg_body["tools"]) == 3

    if not hasattr(deepseek_recipe, "ModelVersion"):
        pytest.skip("Recipe 0.2.0 admission requires installed runtime environment")

    for body in chat_bodies:
        converted, _, _ = convert_ordinary(json.dumps(body).encode("utf-8"))
        assert converted is not None

    converted_msg, _, _ = convert_messages(json.dumps(msg_body).encode("utf-8"))
    assert converted_msg is not None


def test_parse_chat_and_messages_sse():
    chat_sse = (
        'data: {"choices":[{"delta":{"content":"hello "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"length"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":32000,"completion_tokens":256,'
        '"prompt_tokens_details":{"cached_tokens":31998}}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    cp = bw.parse_chat_sse(chat_sse)
    assert cp["saw_terminal"] is True
    assert cp["prompt_tokens"] == 32000
    assert cp["cached_tokens"] == 31998
    assert cp["new_tokens"] == 2
    assert cp["completion_tokens"] == 256
    assert cp["assistant_text"] == "hello world"
    assert cp["finish_reason"] == "length"

    msg_sse = (
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg-1","usage":'
        '{"input_tokens":2,"cache_creation_input_tokens":0,"cache_read_input_tokens":8190}}}\n\n'
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,"content_block":'
        '{"type":"tool_use","id":"ET_abc","name":"submit_code_review","input":{}}}\n\n'
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":0,"delta":'
        '{"type":"input_json_delta","partial_json":"{\\"findings\\":[]}"}}\n\n'
        'event: message_delta\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},'
        '"usage":{"input_tokens":2,"cache_creation_input_tokens":0,'
        '"cache_read_input_tokens":8190,"output_tokens":256}}\n\n'
        'event: message_stop\n'
        'data: {"type":"message_stop"}\n\n'
    ).encode("utf-8")
    mp = bw.parse_messages_sse(msg_sse)
    assert mp["saw_terminal"] is True
    assert mp["prompt_tokens"] == 8192
    assert mp["cached_tokens"] == 8190
    assert mp["new_tokens"] == 2
    assert mp["completion_tokens"] == 256
    assert mp["tool_names"] == ["submit_code_review"]
    assert mp["finish_reason"] == "max_tokens"


def test_percentile_summarize_and_mtp_parser():
    s = bw.summarize_series([60.0, 62.0, 61.0, 63.0, 40.0])  # one severe downward spike
    assert s is not None
    assert s["median"] == 61.0  # spike rejected cleanly
    assert s["q1"] == 60.0
    assert s["q3"] == 62.0
    assert s["iqr"] == 2.0

    sample_log = (
        "INFO MTP path activated for uid=0 primed=32000\n"
        "INFO MTP[0] finish=length tokens=256 cycles=80 tok/cycle=3.20 accept=175/220 (79.5%) "
        "depth[d1=60/80,d2=45/60,d3=35/45,d4=20/20,d5=15/15] emits[init=2,draft=175,bonus=20,verify=59] "
        "timing[backbone=3400.0ms mtp=160.0ms sample=8.0ms cache=32.0ms]\n"
    )
    rows = bw.parse_mtp_log_text(sample_log)
    assert len(rows) == 1
    assert rows[0]["primed"] == 32000
    assert rows[0]["max_depth"] == "d5"
    assert rows[0]["ms_per_cycle"] == 45.0
    assert rows[0]["backbone_ms_per_cycle"] == 42.5
    assert rows[0]["mtp_head_ms_per_cycle"] == 2.0


def test_attach_mtp_verify_and_compare(tmp_path: Path):
    def make_campaign(d: Path, bb_ms: float, gen_tps: float) -> None:
        (d / "wire").mkdir(parents=True)
        sse = (
            'data: {"choices":[{"delta":{"content":"exact output"},"finish_reason":"length"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":32000,"completion_tokens":256,'
            '"prompt_tokens_details":{"cached_tokens":31998}}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        parsed = bw.parse_chat_sse(sse)
        trials = []
        log_lines = []
        for idx in range(1, 4):
            tid = f"code_gen_32k_r{idx}"
            (d / "wire" / f"{tid}.sse").write_bytes(sse)
            trials.append(
                {
                    "seq": idx - 1,
                    "trial_id": tid,
                    "workload": "code_gen_32k",
                    "role": "measured",
                    "repeat_index": idx,
                    "endpoint": "/v1/chat/completions",
                    "protocol": "chat_completions",
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "seed": None,
                    "prompt_tokens": 32000,
                    "cached_tokens": 31998,
                    "new_tokens": 2,
                    "completion_tokens": 256,
                    "finish_reason": "length",
                    "saw_terminal": True,
                    "ttft_s": 0.21,
                    "gen_span_s": 256.0 / gen_tps,
                    "e2e_s": 0.21 + 256.0 / gen_tps,
                    "gen_tps": gen_tps,
                    "processing_tps": 32000 / 0.21,
                    "output_chars": parsed["output_chars"],
                    "sse_text_sha256": parsed["sse_text_sha256"],
                }
            )
            log_lines.append(
                f"MTP[0] finish=length tokens=256 cycles=80 tok/cycle=3.20 accept=175/220 (79.5%) "
                f"depth[d1=60/80,d5=15/15] emits[init=2,draft=175,bonus=20,verify=59] "
                f"timing[backbone={bb_ms:.1f}ms mtp=160.0ms sample=8.0ms cache=32.0ms]"
            )
        (d / "suite-meta.json").write_text(json.dumps({"suite_version": bw.SUITE_VERSION, "decode_repeats": 3, "prefill_repeats": 3, "long_repeats": 3, "thermal_before": {}, "thermal_after": {}}))
        (d / "trials.json").write_text(json.dumps(trials))
        (d / "restart-production.log").write_text("\n".join(log_lines) + "\n")
        (d / "final.health.json").write_text(
            json.dumps({"status": "ready", "model_ready": True, "fatal_error": None, "active_requests": 0, "queued_requests": 0, "decode_pipeline": {"failures": 0}})
        )
        bw.attach_mtp_and_summarize(d)

    base = tmp_path / "base"
    cand = tmp_path / "cand"
    make_campaign(base, bb_ms=3400.0, gen_tps=64.0)
    make_campaign(cand, bb_ms=3200.0, gen_tps=67.2)
    val = bw.verify_campaign(cand, compare_dir=base)
    assert val["status"] == "PASS", val
    delta = val["comparison"]["workloads"]["code_gen_32k"]
    assert delta["sse_exact_vs_baseline"] is True
    assert delta["gen_tps_pct"] == pytest.approx(5.0, abs=0.05)
    assert delta["ms_per_cycle_pct"] < 0.0
