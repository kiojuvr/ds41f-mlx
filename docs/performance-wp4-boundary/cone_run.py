"""WP-4 step 2: run a sub-gate FINAL_ENCODER_DECODER append and compare state.

Diagnostic only: the planner is monkeypatched in this process to emit the cone
for a 4,000-row single append, which production never does (its gate is 8,192
rows). The ordinary run is measured first, then the forced-cone run; both are
cold and use the same prompt length, differing only in the nonce prefix.

Comparison: the published paired checkpoint's per-layer target arrays and ring
keys are fingerprinted (shape/dtype/sum/abs-sum/sumsq) and the canonical token
stream is recorded. No production file is modified.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / 'docs'


def load_corpus() -> str:
    for candidate in sorted(CORPUS_DIR.rglob('*code*')):
        if candidate.is_file() and candidate.suffix in ('.md', '.py', '.txt'):
            return candidate.read_text(errors='replace')
    raise SystemExit('no corpus found')


def slot_hashes(cp, mx) -> list:
    """Per-slot hash with its layer/slot position; None slots are recorded."""
    import numpy as np
    out = []
    for li, layer in enumerate(cp.target):
        for si, arr in enumerate(layer.cache):
            if arr is None:
                out.append(dict(kind='target', layer=li, slot=si, none=True))
                continue
            a = mx.array(arr)
            raw = a.view(mx.uint8)
            mx.eval(raw)
            digest = hashlib.sha256()
            digest.update(str(list(a.shape)).encode())
            digest.update(str(a.dtype).encode())
            digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
            out.append(dict(kind='target', layer=li, slot=si, shape=list(a.shape),
                            dtype=str(a.dtype), sha256=digest.hexdigest()))
    for ri, ring in enumerate(cp.rings):
        keys = ring.keys
        if keys is None:
            out.append(dict(kind='ring', ring=ri, none=True))
            continue
        a = mx.array(keys)
        raw = a.view(mx.uint8)
        mx.eval(raw)
        digest = hashlib.sha256()
        digest.update(str(list(a.shape)).encode())
        digest.update(str(a.dtype).encode())
        digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
        out.append(dict(kind='ring', ring=ri, shape=list(a.shape), dtype=str(a.dtype),
                        sha256=digest.hexdigest()))
    return out


def fingerprint(arrays, mx) -> dict:
    """Bit-preserving hash in each array's own dtype.

    float32 widening loses distinctions above 2**24 for the int32/int64 slots
    that a checkpoint carries, so every array is re-viewed as raw bytes.
    """
    import numpy as np
    h = hashlib.sha256()
    items = []
    for position, arr in enumerate(arrays):
        if arr is None:
            h.update(f'none@{position}'.encode())
            items.append([position, None])
            continue
        a = mx.array(arr)
        raw_arr = a.view(mx.uint8)
        mx.eval(raw_arr)
        raw = np.asarray(raw_arr, dtype=np.uint8).tobytes()
        h.update(f'{position}:{list(a.shape)}:{a.dtype}:'.encode())
        h.update(raw)
        items.append([position, list(a.shape), str(a.dtype), len(raw)])
    return dict(arrays=len(items), sha256=h.hexdigest(), layout=items)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--tokens', type=int, default=4000)
    ap.add_argument('--generation', type=int, default=2)
    ap.add_argument('--nonce', default=None,
                    help='fixed prompt prefix; identical input across processes')
    ap.add_argument('--dump-slots', default=None,
                    help='write per-layer/slot hashes for the published checkpoint')
    ap.add_argument('--skip-ordinary', action='store_true',
                    help='omit the ordinary arm (use in a second process for a cold identical-input arm)')
    ap.add_argument('--force-cone', action='store_true',
                    help='force FINAL_ENCODER_DECODER on the C==0 bulk append only')
    args = ap.parse_args()

    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    corpus = load_corpus()
    receipt = dict(schema='ds41f.wp4.cone-run.v1', identity=identity['identity_sha256'],
                   tokens=args.tokens, generation=args.generation, runs=[])

    def prepare(nonce: str, chars: int):
        body = nonce + corpus * (chars // max(1, len(corpus)) + 1)
        request = dict(model='deepseek-v4.1-flash', stream=False,
                       messages=[dict(role='user', content=body[:chars])],
                       max_tokens=args.generation, temperature=0, reasoning_effort='none')
        prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                   tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                   checkpoint=cfg.checkpoint_path, ordinary=True)
        return len(prepared.token_ids), request

    def exact(target: int, nonce: str):
        lo, hi = max(64, target * 2), target * 8
        for _ in range(64):
            mid = (lo + hi) // 2
            got, request = prepare(nonce, mid)
            if got == target:
                return request
            if got < target:
                lo = mid + 1
            else:
                hi = mid - 1
            if lo > hi:
                break
        raise SystemExit(f'could not prepare exactly {target} tokens')

    # The checkpoint authority lives on the ProductionScheduler, which the
    # backend creates lazily on the first request (production_mtp.py:508-509).
    def authority():
        scheduler = getattr(backend, 'scheduler', None)
        return getattr(scheduler, 'checkpoints', None) if scheduler is not None else None

    def newest_payload():
        auth = authority()
        payloads = getattr(auth, '_payloads', None) if auth is not None else None
        if not payloads:
            return None, None
        key = max(payloads, key=lambda k: len(payloads[k].tokens))
        return key, payloads[key]

    def payload_keys():
        auth = authority()
        return set(getattr(auth, '_payloads', {}) or {}) if auth is not None else set()

    def run(label: str) -> dict:
        nonce = args.nonce if args.nonce else f'cone-{label}-{int(time.perf_counter_ns())}-'
        request = exact(args.tokens, nonce)
        before = payload_keys()
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=request)
        wall = time.perf_counter() - t0
        if response.status_code != 200:
            return dict(label=label, status=response.status_code, error=response.text[:400])
        body = response.json()
        trace = dict(backend.serving_traces[-1])
        # Only the checkpoint this request published, never an older one that
        # happens to be longer.
        auth = authority()
        payloads = getattr(auth, '_payloads', {}) if auth is not None else {}
        new_keys = [k for k in payloads if k not in before]
        key = new_keys[0] if new_keys else None
        cp = payloads.get(key) if key is not None else None
        fp = None
        if cp is not None:
            # Keep every slot in place, including None: [A, None, B] and
            # [A, B, None] must not hash the same.
            arrays = []
            for layer in cp.target:
                arrays.extend(layer.cache)
            arrays.extend(r.keys for r in cp.rings)
            fp = fingerprint(arrays, mx)
            fp['frontier_tokens'] = len(cp.tokens)
            fp['slots'] = len(arrays)
            if args.dump_slots:
                Path(args.dump_slots).write_text(json.dumps(
                    dict(label=label, tokens=len(cp.tokens), slots=slot_hashes(cp, mx)),
                    indent=1) + '\n')
        return dict(label=label, status=200, request_wall_s=round(wall, 3),
                    prompt_tokens=body['usage']['prompt_tokens'],
                    cached_tokens=trace.get('cached_tokens'),
                    canonical=list(trace.get('canonical_generated') or ()),
                    checkpoint=fp)

    # warm-up
    _, warm = prepare('warm-', 600)
    client.post('/v1/chat/completions', json=warm)

    if not args.skip_ordinary:
        receipt['runs'].append(run('ordinary'))
    import ds41f_mlx.prefill_fp8_mlx.p6_append as p6
    original_plan = p6.P6AppendPlanner.plan

    def forced_plan(self, *, C: int, T: int, deferral_enabled: bool = True):
        n = int(T) - int(C)
        if (int(C) == 0 and 0 < n <= p6.P6_FINAL_TAIL_THRESHOLD
                and n >= p6.P6_LAYER20_INPUT_CONE_ROWS):
            mode = p6.SegmentMode.FINAL_ENCODER_DECODER
            commands = p6._segment_commands(seq=0, count=n, mode=mode)
            segment = p6.P6SegmentPlan(0, int(C), n, mode, commands, source_only=False,
                                       completes_decoder=True, ordinary_tail=False)
            return p6.AppendPlan(committed_frontier=int(C), target=int(T),
                                 capacity=self.capacity, segments=(segment,))
        return original_plan(self, C=C, T=T, deferral_enabled=deferral_enabled)

    if args.force_cone:
        p6.P6AppendPlanner.plan = forced_plan
        try:
            receipt['runs'].append(run('forced-cone'))
        except Exception as exc:  # noqa: BLE001 - the failure is the result
            receipt['runs'].append(dict(label='forced-cone', status='exception',
                                        error=f'{type(exc).__name__}: {exc}'[:800]))
        finally:
            p6.P6AppendPlanner.plan = original_plan

    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=1)[:4000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
