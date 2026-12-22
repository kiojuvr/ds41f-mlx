"""Overlay #25 (dspark-stochastic-opt) TVD=0 / pointwise-exact stochastic speculation tests."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES
from ds41f_mlx.sampling import make_sampler


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def omlx_v25(tmp_path_factory):
    root = tmp_path_factory.mktemp("omlx_v25")
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    for label in OVERLAYS:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=root,
            check=True,
            capture_output=True,
        )
    root_str = str(root)
    saved_modules = {
        mod_name: sys.modules.pop(mod_name)
        for mod_name in list(sys.modules)
        if mod_name == 'omlx' or mod_name.startswith('omlx.')
    }
    sys.path.insert(0, root_str)
    try:
        stoch = importlib.import_module('omlx.patches.mlx_lm_mtp.stochastic_spec')
        cc = importlib.import_module('omlx.patches.mlx_lm_mtp.context_copy')
        mtp = importlib.import_module('omlx.patches.deepseek_v41.mtp')
        yield stoch, cc, mtp
    finally:
        if root_str in sys.path:
            sys.path.remove(root_str)
        for mod_name in list(sys.modules):
            if mod_name == 'omlx' or mod_name.startswith('omlx.'):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)


def test_overlay_25_receipt_and_chain(tmp_path):
    assert 'dspark-stochastic-opt' in OVERLAYS
    idx = OVERLAYS.index('dspark-stochastic-opt')
    assert idx == OVERLAYS.index('moe-ue8m0-scale-pack') + 1

    receipt = json.loads((SOURCES / 'dspark-stochastic-opt.json').read_text())
    patch = SOURCES / 'dspark-stochastic-opt.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-stochastic-opt':
            for rel, entry in receipt['files'].items():
                target = tmp_path / rel
                if entry['before'] is None:
                    assert not target.exists(), rel
                else:
                    assert _sha256(target) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-stochastic-opt':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_philox4x32_10_metal_vs_host_and_domains(omlx_v25):
    mx = pytest.importorskip('mlx.core')
    stoch, _, _ = omlx_v25

    # Strictly disjoint domain salts
    assert len({
        stoch.DOMAIN_DS41,
        stoch.DOMAIN_VERIFY_UNIFORM,
        stoch.DOMAIN_VERIFY_RESIDUAL,
        stoch.DOMAIN_VERIFY_BONUS,
    }) == 4

    seed = 0xDEADBEEF12345678
    pos = 1024
    test_ids = list(range(2048)) + [32767, 65535, 129279]
    gpu = stoch.eval_philox_gumbel_gpu(mx.array(test_ids, dtype=mx.uint32), seed, pos)
    mx.eval(gpu)
    gpu_np = np.asarray(gpu, dtype=np.float32)
    assert np.all(np.isfinite(gpu_np))

    host_f32 = np.array([stoch.philox_gumbel_f32_host(seed, pos, i) for i in test_ids], dtype=np.float32)
    host_f64 = np.array([stoch.philox_gumbel_f64_host(seed, pos, i) for i in test_ids], dtype=np.float64)
    assert float(np.max(np.abs(gpu_np - host_f32))) < 2.0e-5
    assert float(np.max(np.abs(gpu_np.astype(np.float64) - host_f64))) < 3.0e-5

    # Distinct domains yield distinct Gumbel draws
    gpu_res = stoch.eval_philox_gumbel_gpu(
        mx.array(test_ids[:32], dtype=mx.uint32), seed, pos, domain=stoch.DOMAIN_VERIFY_RESIDUAL
    )
    mx.eval(gpu_res)
    assert not np.allclose(gpu_np[:32], np.asarray(gpu_res))


def test_shared_gumbel_pointwise_identity_tvd_zero_and_top16_switch(omlx_v25):
    mx = pytest.importorskip('mlx.core')
    stoch, _, _ = omlx_v25

    # 1. Statistical TVD = 0.0 test: empirical distribution matches softmax(logits / T)
    raw = np.array([2.1, 1.7, 1.3, 0.9, 0.5, 0.1, -0.3, -0.8], dtype=np.float32)
    temp = 0.7
    scaled_row = raw / temp
    probs_true = np.exp(scaled_row - np.max(scaled_row))
    probs_true /= np.sum(probs_true)

    n_draws = 16000
    batch_scaled = mx.broadcast_to(mx.array(scaled_row)[None, :], (n_draws, len(raw)))
    draws = stoch.shared_gumbel_argmax(batch_scaled, seed=0x42424242, pos_base=0)
    mx.eval(draws)
    counts = np.bincount(np.asarray(draws), minlength=len(raw))
    emp = counts / float(n_draws)
    tvd = 0.5 * float(np.sum(np.abs(emp - probs_true)))
    assert tvd < 0.015, f"Empirical TVD too high: {tvd:.4f} (emp={emp}, true={probs_true})"

    # 2. Exact 0-ULP pointwise identity across ANY draft source (greedy, top-16 switch, random, PLD)
    vocab = 256
    rng_model = np.random.default_rng(1234)
    # Deterministic state-dependent transition table: logits depend strictly on previous token + step
    trans = rng_model.standard_normal((vocab, vocab)).astype(np.float32) * 1.4

    def target_logprobs(prev_toks: list[int]) -> mx.array:
        rows = np.stack([trans[t % vocab] for t in prev_toks], axis=0)
        rows = rows - np.log(np.sum(np.exp(rows - np.max(rows, axis=-1, keepdims=True)), axis=-1, keepdims=True)) - np.max(rows, axis=-1, keepdims=True)
        return mx.array(rows, dtype=mx.float32)

    for seed in (1, 0x9E3779B97F4A7C15, 0xCAFEBABE00001337):
        for sampler_kwargs in (
            dict(temp=0.6, top_p=1.0, top_k=0),
            dict(temp=0.8, top_p=0.90, top_k=0),
            dict(temp=0.7, top_p=0.95, top_k=16),
        ):
            sampler = make_sampler(**sampler_kwargs)
            n_steps = 36
            start_tok = 7

            # Reference: non-speculative 1-token Shared-Gumbel decode
            ref_seq = [start_tok]
            for pos in range(n_steps):
                lp = target_logprobs([ref_seq[-1]])
                sc = stoch.shared_gumbel_scaled_logits(sampler, lp)
                tok = int(stoch.shared_gumbel_argmax(sc, seed, pos).item())
                ref_seq.append(tok)

            # Speculative decode under 4 completely different draft policies!
            for policy in ('greedy', 'top16_switch', 'adversarial', 'wide_k7'):
                seq = [start_tok]
                pos = 0
                rng_d = np.random.default_rng(999)
                while len(seq) - 1 < n_steps:
                    rem = n_steps - (len(seq) - 1)
                    k = min(7 if policy == 'wide_k7' else 5, max(1, rem - 1)) if rem > 1 else 0
                    drafts = []
                    prev = seq[-1]
                    for j in range(k):
                        noisy_logits = trans[prev % vocab] + rng_d.standard_normal(vocab).astype(np.float32) * 0.4
                        if policy == 'greedy':
                            d = int(np.argmax(noisy_logits))
                        elif policy == 'top16_switch':
                            dtok, _ = stoch.gumbel_top16_switch_gpu(
                                mx.array(noisy_logits),
                                seed,
                                pos + j,
                                sampler_kwargs['temp'],
                                sampler_kwargs['top_p'],
                                verify_mode='gumbel',
                                enabled=True,
                            )
                            d = int(dtok.item())
                        elif policy == 'adversarial':
                            d = int(rng_d.integers(0, vocab))
                        else:
                            d = int(np.argmax(trans[prev % vocab]))
                        drafts.append(d)
                        prev = d
                    verify_in = [seq[-1]] + drafts
                    lp = target_logprobs(verify_in)
                    res = stoch.shared_gumbel_verify_tokens(
                        sampler, lp, mx.array(drafts, dtype=mx.uint32), seed, pos
                    )
                    host = res.tolist()
                    m = int(host[0])
                    targets = host[1 : k + 2]
                    emitted = drafts[:m] + [int(targets[m])]
                    seq.extend(emitted[: n_steps - (len(seq) - 1)])
                    pos += len(emitted)
                assert seq == ref_seq, f"Pointwise mismatch for seed={seed} kwargs={sampler_kwargs} policy={policy}"

    # 3. Clustered top-16 at consecutive indices [0..15] matches host pick_top8_gumbel_host exactly
    v_big = 8192
    lg_cluster = np.full((v_big,), -10.0, dtype=np.float32)
    for i in range(16):
        lg_cluster[i] = 5.0 - 0.15 * i  # all 16 top tokens inside block 0!
    cands = [(i, float(lg_cluster[i])) for i in range(16)]
    matches = 0
    switches = 0
    for p in range(64):
        gpu_tok, gpu_p1 = stoch.gumbel_top16_switch_gpu(
            mx.array(lg_cluster), seed=0xABCD, pos=p, temp=0.8, top_p=1.0,
            verify_mode='gumbel', enabled=True,
        )
        mx.eval(gpu_tok, gpu_p1)
        host_tok, switched = stoch.pick_top8_gumbel_host(
            cands, seed=0xABCD, pos=p, temp=0.8, top_p=1.0,
            verify_mode='gumbel', enabled=True,
        )
        if int(gpu_tok.item()) == host_tok:
            matches += 1
        if switched:
            switches += 1
    assert matches == 64, f"Clustered top-16 GPU/host mismatch: {matches}/64"
    assert switches > 5, f"Expected active top-16 Gumbel switches at T=0.8, got {switches}"

    # Verify exact p1 match
    m0 = float(np.max(lg_cluster))
    ref_p1 = math.exp(m0 - (m0 + math.log(float(np.sum(np.exp(lg_cluster - m0))))))
    assert abs(float(gpu_p1.item()) - ref_p1) < 1.0e-5


def test_separation_guard_and_pld_sampler_gate(omlx_v25):
    mx = pytest.importorskip('mlx.core')
    stoch, _, _ = omlx_v25

    # Hard separation guard: Top-8/16 switch MUST be disabled outside Shared-Gumbel
    assert stoch.can_use_gumbel_top8_switch('gumbel', 0.6, True) is True
    assert stoch.can_use_gumbel_top8_switch('gumbel', 0.0, True) is False
    assert stoch.can_use_gumbel_top8_switch('gumbel', 0.6, False) is False
    for forbidden in ('leviathan', 'block', 'token', 'c1_block', ''):
        assert stoch.can_use_gumbel_top8_switch(forbidden, 0.8, True) is False

    # Verify GPU switcher returns clean greedy argmax when verify_mode != 'gumbel'
    lg = np.full((512,), -8.0, dtype=np.float32)
    lg[11] = 4.00
    lg[12] = 3.99  # nearly tied runner-up that would frequently switch under gumbel
    for p in range(32):
        tok, _ = stoch.gumbel_top16_switch_gpu(
            mx.array(lg), seed=42, pos=p, temp=1.0, top_p=1.0,
            verify_mode='leviathan', enabled=True,
        )
        assert int(tok.item()) == 11

    # PLD sampler eligibility gate
    assert stoch.is_pld_sampler_eligible(shared_gumbel=False, stochastic_pld=False, temp=0.0) is True
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=True, temp=0.7, top_p=1.0, top_k=0) is True
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=True, temp=0.7, top_p=0.0, top_k=0) is True
    assert stoch.is_pld_sampler_eligible(shared_gumbel=False, stochastic_pld=True, temp=0.7, top_p=1.0, top_k=0) is False
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=False, temp=0.7, top_p=1.0, top_k=0) is False
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=True, temp=0.7, top_p=0.95, top_k=0) is False
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=True, temp=0.7, top_p=1.0, top_k=40) is False
    assert stoch.is_pld_sampler_eligible(shared_gumbel=True, stochastic_pld=True, temp=0.7, top_p=1.0, top_k=0, min_p=0.05) is False


def test_prompt_lookup_4gram_ring_invariants(omlx_v25):
    _, cc, _ = omlx_v25
    PLD = cc.PromptLookup4Gram

    # 1. Longest match + latest tie-break + anchor query-only
    pld = PLD(image_token_id=999)
    # Occurrence 1: [10, 20, 30, 40, 50, 60] -> cont [101, 102, 103, 104]
    # Occurrence 2 (newer, same 6-gram): [10, 20, 30, 40, 50, 60] -> cont [201, 202, 203, 204]
    hist = [1, 2, 10, 20, 30, 40, 50, 60, 101, 102, 103, 104, 7, 8, 10, 20, 30, 40, 50, 60, 201, 202, 203, 204, 9, 10, 20, 30, 40, 50]
    pld.sync(hist, [60], frontier=len(hist))
    assert pld.end == len(hist)  # pending anchor 60 NOT indexed yet
    copied, match_len = pld.propose(60, 4)
    assert match_len == 6
    assert copied == [201, 202, 203, 204]  # latest occurrence wins tie!

    # 2. Image token barrier: never crosses image_token_id=999
    pld_img = PLD(image_token_id=999)
    hist_img = [10, 20, 30, 40, 50, 60, 111, 112, 999, 113, 114, 1, 10, 20, 30, 40, 50]
    pld_img.sync(hist_img, [60], frontier=len(hist_img))
    copied_img, _ = pld_img.propose(60, 5, min_tokens=1)
    assert copied_img == [111, 112]  # stopped before image token 999!

    # 3. Cooldown suppression + strong_match_bypass = 16
    pld_cd = PLD()
    base_span = list(range(100, 120))  # 20 unique tokens
    cont = [501, 502, 503, 504]
    # Prefix contains 20-token span + cont, then a short 6-token suffix match
    hist_cd = base_span + cont + [900, 901] + base_span[-6:-1]
    pld_cd.sync(hist_cd, [base_span[-1]], frontier=len(hist_cd))
    # Trigger cooldown via 2 consecutive low-accept PLD steps
    pld_cd.observe(4, 0)
    pld_cd.observe(4, 1)
    assert pld_cd.cooldown == 2
    # Weak 6-token match is suppressed during cooldown
    c_weak, m_weak = pld_cd.propose(base_span[-1], 4)
    assert m_weak == 6 and c_weak == []
    # Strong 18-token match (>= 16) bypasses cooldown!
    pld_strong = PLD()
    hist_st = base_span + cont + [900, 901] + base_span[:-1]
    pld_strong.sync(hist_st, [base_span[-1]], frontier=len(hist_st))
    pld_strong.observe(4, 0)
    pld_strong.observe(4, 0)
    assert pld_strong.cooldown == 2
    c_strong, m_strong = pld_strong.propose(base_span[-1], 4)
    assert m_strong >= 16 and c_strong == cont

    # 4. Ring wrap-around past W = 65536 safely rejects expired entries
    pld_wrap = PLD()
    early = [701, 702, 703, 704, 705, 706, 801, 802, 803, 804]
    pld_wrap.append_batch(early)
    # Advance strictly past W = 65536 with unique non-matching tokens
    filler = np.arange(10000, 10000 + PLD.W + 16, dtype=np.int32)
    pld_wrap.append_batch(filler)
    # Now query the expired early pattern [701..705] + anchor 706
    pld_wrap.append_batch([701, 702, 703, 704, 705])
    c_exp, m_exp = pld_wrap.propose(706, 4)
    assert c_exp == [] and m_exp == 0
    assert pld_wrap.resident_bytes() == PLD.W * 4 + PLD.W * 4 + PLD.H * 4


def test_kaplan_meier_controller_and_dual_conf(omlx_v25):
    mx = pytest.importorskip('mlx.core')
    stoch, _, mtp = omlx_v25

    # 1. Right-censored Kaplan-Meier: full accepts leave risk set at k > proposed!
    win = stoch.CensoredSurvivalWindow()
    for _ in range(10):
        win.observe(5, 5)
    assert win.km_survival(1) == 1.0
    assert win.km_survival(5) == 1.0
    assert win.km_survival(6) == 1.0  # NOT penalized as failure!
    assert win.km_survival(8) == 1.0

    # Mixed runs: 4 runs of (5, 5) + 4 runs of (5, 3) -> at k=4, risk=8, failures=4 => S(4)=0.5
    win2 = stoch.CensoredSurvivalWindow()
    for _ in range(4):
        win2.observe(5, 5)
        win2.observe(5, 3)
    assert abs(win2.km_survival(3) - 1.0) < 1e-12
    assert abs(win2.km_survival(4) - 0.5) < 1e-12
    assert abs(win2.km_survival(5) - 0.5) < 1e-12  # failed runs exited after k=4!

    # 2. KaplanMeierDepthController promotion (5 -> 7 -> 8) + 5% hysteresis + cooldown
    # Cheap marginal curve where K=8 clears 5% hysteresis over K=7
    cheap_curve = (30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 41.0, 42.0, 43.0)
    ctrl = stoch.KaplanMeierDepthController(base_depth=5, max_depth=8, cost_curve=cheap_curve)
    assert ctrl.cur == 5
    ctrl.observe(5, 5, cycle_ms=9999.0)  # cycle_ms ignored -> instant 5 -> 7
    assert ctrl.cur == 7
    ctrl.observe(7, 7, cycle_ms=1.0)
    assert ctrl.cur == 7  # needs 2 consecutive 7/7 full accepts
    ctrl.observe(7, 7, cycle_ms=500.0)
    assert ctrl.cur == 8  # promoted to K=8!

    # Expensive M=9 curve where K=8 fails 5% hysteresis -> must stay at K=7
    steep_curve = (30.0, 34.0, 38.0, 42.0, 46.0, 50.0, 54.0, 58.0, 75.0)
    ctrl_steep = stoch.KaplanMeierDepthController(base_depth=5, max_depth=8, cost_curve=steep_curve)
    ctrl_steep.observe(5, 5)
    ctrl_steep.observe(7, 7)
    ctrl_steep.observe(7, 7)
    assert ctrl_steep.cur == 7

    # Fast fallback & 2-step cooldown after 2 consecutive accepted <= 2
    ctrl.observe(8, 2)
    assert ctrl.cur == 5
    ctrl.observe(5, 1)
    assert ctrl.cur == 5 and ctrl.escalation_cooldown == 2
    ctrl.observe(5, 5)  # cooldown ticks 2 -> 1, stays at base_k=5
    assert ctrl.cur == 5 and ctrl.escalation_cooldown == 1
    ctrl.observe(5, 5)  # cooldown ticks 1 -> 0, stays at base_k=5
    assert ctrl.cur == 5 and ctrl.escalation_cooldown == 0
    ctrl.observe(5, 5)  # now free to promote 5 -> 7
    assert ctrl.cur == 7

    # 3. DualConf cutoff (0 < T <= 0.70): host == GPU bit-exact
    confs = [0.9, 0.5, 0.3, 0.9, 0.9]   # c_prod = [0.9, 0.45, 0.135, ...] -> j=2 < 0.20
    p1_low = [0.9, 0.8, 0.60, 0.9, 0.9]  # p1[2]=0.60 < 0.75 => cut at j=2!
    p1_hi = [0.9, 0.8, 0.85, 0.9, 0.9]   # p1[2]=0.85 >= 0.75 => no cut (k=5)!
    assert stoch.dual_conf_prefix_limit_host(confs, p1_low, temp=0.6) == 2
    assert stoch.dual_conf_prefix_limit_host(confs, p1_hi, temp=0.6) == 5
    assert stoch.dual_conf_prefix_limit_host(confs, p1_low, temp=0.0) == 5   # greedy untouched
    assert stoch.dual_conf_prefix_limit_host(confs, p1_low, temp=1.0) == 5   # high-T untouched
    assert stoch.dual_conf_prefix_limit_host([0.9, float('nan'), 0.1], [0.9, 0.5, 0.1], temp=0.6) == 3

    for p_vec, t_val, expected in (
        (p1_low, 0.6, 2),
        (p1_hi, 0.6, 5),
        (p1_low, 0.0, 5),
        (p1_low, 1.0, 5),
    ):
        g = stoch.dual_conf_prefix_limit_mx(mx.array(confs), mx.array(p_vec), temp=t_val)
        assert int(g.item()) == expected

    # 4. DSparkMixin.configure_mtp opt-in defaults vs enabled KM controller
    class DummyHost(mtp.DSparkMixin):
        def __init__(self):
            self._config = SimpleNamespace(preserve_mtp=True, dspark_block_size=5)
            self.layers = ()

    h_def = DummyHost()
    h_def.configure_mtp(True, depth=5)
    assert h_def._omlx_dspark_shared_gumbel is False
    assert h_def._omlx_dspark_adaptive_km_depth is False
    assert h_def._omlx_dspark_dual_conf_cutoff is False
    assert h_def._omlx_dspark_stochastic_pld is False
    assert isinstance(h_def.make_mtp_depth_controller(5), mtp.AcceptanceDepthController)

    h_opt = DummyHost()
    h_opt.configure_mtp(
        True,
        depth=5,
        shared_gumbel=True,
        adaptive_km_depth=True,
        adaptive_km_max_depth=8,
        dual_conf_cutoff=True,
        stochastic_pld=True,
    )
    assert h_opt._omlx_dspark_shared_gumbel is True
    assert h_opt._omlx_dspark_shared_gumbel_top16 is True
    assert h_opt._omlx_dspark_adaptive_km_depth is True
    assert h_opt._omlx_dspark_adaptive_max_depth == 8
    assert h_opt._omlx_dspark_dual_conf_cutoff is True
    assert h_opt._omlx_dspark_stochastic_pld is True
    km_ctrl = h_opt.make_mtp_depth_controller(5)
    assert isinstance(km_ctrl, stoch.KaplanMeierDepthController)
    assert km_ctrl.base_k == 5 and km_ctrl.max_depth == 8
