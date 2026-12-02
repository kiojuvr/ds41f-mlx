#!/usr/bin/env python3
"""Deployment gate probes for the WP-V1 overlay: cold TTFT, thinking, image, peak memory.

TTFT mode talks to a running `ds41f-serve` over HTTP; peak mode runs the
production app in-process under the target payload. Both record only what the
payload exposes (client timings, usage, MLX allocator counters) and never modify
the installation.

  python3 deploy_gate.py ttft --base-url http://127.0.0.1:8123 --out ttft.json
  python3 deploy_gate.py thinking --base-url ... --out thinking.json
  python3 deploy_gate.py image --base-url ... --out image.json
  <target-venv>/bin/python -I deploy_gate.py peak --out peak.json
"""
import argparse
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

CORPUS_DIR = Path(os.environ.get('VERIFY_AUDIT_CORPUS_DIR',
                                 '/tmp/omlx-client/omlx/admin/bench_corpora'))
PROMPT_TOKENS = 8000


def corpus_text(chars):
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            text = candidate.read_text(errors='replace')
            break
    else:
        raise SystemExit(f'no corpus under {CORPUS_DIR}')
    return (text * (chars // max(1, len(text)) + 1))[:chars]


def post_stream(client, base, body, headers=None, on_event=None):
    started = time.perf_counter()
    first_byte = first_token = None
    content, reasoning, usage = [], [], None
    with client.stream('POST', f'{base}/v1/chat/completions', json=body,
                       headers=headers or {}) as response:
        status = response.status_code
        if status != 200:
            return dict(status=status, error=response.read()[:600].decode(errors='replace'))
        for line in response.iter_lines():
            now = time.perf_counter()
            if first_byte is None:
                first_byte = now - started
            if not line.startswith('data: '):
                continue
            data = line[6:].strip()
            if data == '[DONE]':
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if isinstance(event.get('usage'), dict):
                usage = event['usage']
            choice = (event.get('choices') or [{}])[0]
            delta = choice.get('delta') or {}
            piece = delta.get('content')
            if isinstance(piece, str):
                if first_token is None:
                    first_token = now - started
                content.append(piece)
            thinking = delta.get('reasoning_content') or delta.get('reasoning')
            if isinstance(thinking, str):
                if first_token is None:
                    first_token = now - started
                reasoning.append(thinking)
    end = time.perf_counter() - started
    text = ''.join(content)
    return dict(status=200, ttft_s=round(first_token, 4) if first_token else None,
                first_byte_s=round(first_byte, 4) if first_byte else None,
                end_s=round(end, 4), usage=usage, content=text,
                content_sha=hashlib.sha256(text.encode()).hexdigest(),
                reasoning_sha=hashlib.sha256(''.join(reasoning).encode()).hexdigest(),
                reasoning_chars=len(''.join(reasoning)))


def wait_ready(client, base, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            health = client.get(f'{base}/health')
            if health.status_code == 200 and health.json().get('model_ready'):
                return health.json()
        except Exception:
            pass
        time.sleep(3)
    raise SystemExit(f'not ready: {base}')


def request_body(prompt, max_tokens=64, thinking='none', seed=None):
    body = dict(model='deepseek-v4.1-flash', stream=True, max_tokens=max_tokens,
                temperature=0, reasoning_effort=thinking,
                messages=[dict(role='user', content=prompt)])
    if seed is not None:
        body['seed'] = seed
    return body


def run_http(base, mode, out):
    import httpx
    base = base.rstrip('/')
    receipt = dict(schema='ds41f.wpv1.deploy-gate.v1', mode=mode, base_url=base)
    prompt = corpus_text(PROMPT_TOKENS * 4)
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=1800.0,
                                            write=60.0, pool=10.0)) as client:
        receipt['health'] = wait_ready(client, base)
        if mode == 'ttft':
            receipt['request'] = post_stream(client, base, request_body(prompt))
            receipt['request'].pop('content', None)
        elif mode == 'thinking':
            result = post_stream(client, base, request_body(prompt, thinking='high',
                                                            seed=20261202))
            result.pop('content', None)
            receipt['request'] = result
        elif mode == 'image':
            from PIL import Image
            buffer = io.BytesIO()
            Image.new('RGB', (96, 96), (32, 96, 160)).save(buffer, format='PNG')
            data = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
            body = dict(model='deepseek-v4.1-flash', stream=True, max_tokens=32,
                        temperature=0, reasoning_effort='none',
                        messages=[dict(role='user', content=[
                            dict(type='text', text='Describe the dominant color in one word.'),
                            dict(type='image_url', image_url=dict(url=data)),
                        ])])
            result = post_stream(client, base, body)
            result.pop('content', None)
            receipt['request'] = result
            receipt['image'] = dict(bytes=len(buffer.getvalue()), width=96, height=96)
        receipt['health_after'] = client.get(f'{base}/health').json()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'health'}, indent=1))
    return 0 if receipt['request'].get('status') == 200 else 1


def run_peak(out):
    import resource
    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect
    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serve import DECODE_PIPELINE_INTERVAL
    from ds41f_mlx.serving.decode_pipeline import DecodePipeline
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer
    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=DecodePipeline(DECODE_PIPELINE_INTERVAL))
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    from omlx.patches.deepseek_v41 import head as head_module
    receipt = dict(schema='ds41f.wpv1.deploy-gate.v1', mode='peak',
                   identity=identity['identity_sha256'],
                   head_path=str(Path(head_module.__file__).resolve()),
                   head_sha256=hashlib.sha256(Path(head_module.__file__).read_bytes()).hexdigest())
    mx.reset_peak_memory()
    started = time.perf_counter()
    backend.load()
    mx.synchronize()
    receipt['load_s'] = round(time.perf_counter() - started, 3)
    receipt['after_load'] = dict(peak_bytes=int(mx.get_peak_memory()),
                                 active_bytes=int(mx.get_active_memory()))
    mx.reset_peak_memory()
    prompt = corpus_text(PROMPT_TOKENS * 4)
    body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=64,
                temperature=0, reasoning_effort='none',
                messages=[dict(role='user', content=prompt)])
    started = time.perf_counter()
    response = client.post('/v1/chat/completions', json=body)
    wall = time.perf_counter() - started
    if response.status_code != 200:
        raise SystemExit(f'request failed: {response.status_code} {response.text[:500]}')
    trace = dict(backend.serving_traces[-1])
    receipt['request'] = dict(
        status=200, wall_s=round(wall, 3), generated=trace.get('generated'),
        decode_ms_per_token=round(1000.0 * trace['decode_s'] / trace['generated'], 3)
        if trace.get('generated') else None,
        canonical=list(trace.get('canonical_generated') or ()),
        pipeline=client.get('/health').json().get('decode_pipeline'))
    receipt['after_request'] = dict(peak_bytes=int(mx.get_peak_memory()),
                                    active_bytes=int(mx.get_active_memory()),
                                    max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'request'}, indent=1))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['ttft', 'thinking', 'image', 'peak'])
    parser.add_argument('--base-url', default='http://127.0.0.1:8123')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.mode == 'peak':
        return run_peak(args.out)
    return run_http(args.base_url, args.mode, args.out)


if __name__ == '__main__':
    raise SystemExit(main())
