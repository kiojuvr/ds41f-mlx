#!/usr/bin/env python3
"""Live two-turn HTTP session against a running ds41f-serve.

The server is started by the caller (one arm at a time, never concurrently):

    /path/to/venv/bin/ds41f-serve --profile mtp-serving-v1 --host 127.0.0.1 --port 8111

This client waits for /health readiness, creates one stateful session and runs
two turns at 8K (30,000 corpus chars) with 64 greedy tokens. It records the
client-visible response content, usage and the final /health decode-pipeline
snapshot. The summariser compares the admitted-payload run with the candidate
run: identical SSE content across both turns, identical usage accounting and
E11 attempts > 0 in both.

  python3 live_session.py --base-url http://127.0.0.1:8111 --out FILE
  python3 live_session.py --summarise control.json candidate.json --out FILE
"""
import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

TURN2 = 'Continue the implementation with the next function.'
CORPUS_DIR = Path('/tmp/omlx-client/omlx/admin/bench_corpora')
PROMPT_CHARS = 30000
EXPECTED_GENERATION = 64
EXPECTED_PIPELINE_INTERVAL = 8
REPO = Path(__file__).resolve().parents[2]
OVERLAY = REPO / 'third_party/mtp/head-weight-once.json'
HEX = set('0123456789abcdef')
REQUIRED_USAGE = ('prompt_tokens', 'completion_tokens', 'total_tokens',
                  'prompt_tokens_details', 'prompt_cache_hit_tokens',
                  'prompt_cache_miss_tokens')


def load_corpus():
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            return candidate.read_text(errors='replace')
    raise SystemExit(f'no corpus under {CORPUS_DIR}')


def request_json(client, method, url, **kwargs):
    response = client.request(method, url, **kwargs)
    if response.status_code != 200:
        raise SystemExit(f'{method} {url}: {response.status_code} {response.text[:500]}')
    return response


def run(base_url, out, server_identity):
    import httpx
    base = base_url.rstrip('/')
    identity = None
    if server_identity:
        deadline = time.time() + 120
        while not Path(server_identity).is_file():
            if time.time() > deadline:
                raise SystemExit(f'server identity not written: {server_identity}')
            time.sleep(1)
        identity = json.loads(Path(server_identity).read_text())
    receipt = dict(schema='ds41f.wpv1.live-session.arm.v1', base_url=base,
                   server=identity, turns=[], started=time.time())
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=900.0,
                                            write=60.0, pool=10.0)) as client:
        deadline = time.time() + 900
        while True:
            try:
                health = client.get(f'{base}/health')
                body = health.json()
            except Exception:
                body = {}
            if health.status_code == 200 and body.get('model_ready'):
                break
            if time.time() > deadline:
                raise SystemExit(f'not ready: {health.status_code} {health.text[:300]}')
            time.sleep(3)
        receipt['health_before'] = {k: body.get(k) for k in
                                    ('status', 'model_ready', 'active_requests', 'queued_requests')}
        created = request_json(client, 'POST', f'{base}/v1/sessions',
                               json={'id': f'wpv1-live-{uuid.uuid4().hex[:8]}'})
        session_id = created.json().get('id')
        receipt['session_id'] = session_id
        prompt = load_corpus()[:PROMPT_CHARS]
        messages = [dict(role='user', content=prompt)]
        for turn in (1, 2):
            payload = dict(model='deepseek-v4.1-flash', messages=messages, stream=True,
                           max_tokens=64, temperature=0, reasoning_effort='none')
            headers = {'X-DS41F-Expected-Request-Count': str(turn - 1),
                       'X-DS41F-Application-Request-ID': str(uuid.uuid4())}
            started = time.perf_counter()
            response = client.post(f'{base}/v1/sessions/{session_id}/chat/completions',
                                   json=payload, headers=headers)
            wall = time.perf_counter() - started
            if response.status_code != 200:
                receipt['turns'].append(dict(turn=turn, status=response.status_code,
                                             error=response.text[:600]))
                Path(out).write_text(json.dumps(receipt, indent=2) + '\n')
                raise SystemExit(f'turn {turn}: {response.status_code} {response.text[:400]}')
            parts, usage = [], None
            for line in response.text.splitlines():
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
                if isinstance(delta.get('content'), str):
                    parts.append(delta['content'])
            content = ''.join(parts)
            receipt['turns'].append(dict(
                turn=turn, status=200, wall_s=round(wall, 3), content=content,
                content_sha=hashlib.sha256(content.encode()).hexdigest(),
                content_chars=len(content), usage=usage,
                request_id=response.headers.get('x-request-id')))
            Path(out).write_text(json.dumps(receipt, indent=2) + '\n')
            messages = messages + [dict(role='assistant', content=content),
                                   dict(role='user', content=TURN2)]
        # The ordinary boundary requires a JSON body on DELETE; the session is
        # left open and the caller stops the server after this arm. Do not make
        # the evidence depend on a cleanup request.
        final = client.get(f'{base}/health').json()
        receipt['health_after'] = {k: final.get(k) for k in
                                   ('status', 'model_ready', 'active_requests', 'queued_requests')}
        receipt['decode_pipeline'] = final.get('decode_pipeline')
    receipt['finished'] = time.time()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(turns=[dict(turn=t['turn'], content_sha=t['content_sha'],
                                       chars=t['content_chars'], usage=t['usage'])
                                  for t in receipt['turns']],
                          pipeline=receipt['decode_pipeline']), indent=1))
    return 0


def expected_heads():
    """The overlay's before/after head hashes, from the tracked provenance."""
    if not OVERLAY.is_file():
        raise SystemExit(f'missing overlay provenance: {OVERLAY}')
    authority = json.loads(OVERLAY.read_text())
    files = authority['files']['omlx/patches/deepseek_v41/head.py']
    return dict(before=files['before'], after=files['after'])


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX


def validate_usage(label, turn, usage):
    if not isinstance(usage, dict):
        raise SystemExit(f'{label} turn {turn}: usage missing')
    missing = [key for key in REQUIRED_USAGE if key not in usage]
    if missing:
        raise SystemExit(f'{label} turn {turn}: usage missing {missing}')
    counts = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens',
                'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'):
        value = usage[key]
        if type(value) is not int or value < 0:
            raise SystemExit(f'{label} turn {turn}: usage.{key} invalid: {value!r}')
        counts[key] = value
    details = usage['prompt_tokens_details']
    if not isinstance(details, dict) or 'cached_tokens' not in details:
        raise SystemExit(f'{label} turn {turn}: usage.prompt_tokens_details.cached_tokens missing')
    cached = details['cached_tokens']
    if type(cached) is not int or cached < 0:
        raise SystemExit(f'{label} turn {turn}: cached_tokens invalid: {cached!r}')
    if counts['total_tokens'] != counts['prompt_tokens'] + counts['completion_tokens']:
        raise SystemExit(f'{label} turn {turn}: total_tokens != prompt + completion')
    if counts['prompt_cache_hit_tokens'] != cached:
        raise SystemExit(f'{label} turn {turn}: cache-hit tokens != cached_tokens')
    if counts['prompt_cache_miss_tokens'] != counts['prompt_tokens'] - cached:
        raise SystemExit(f'{label} turn {turn}: cache-miss tokens != prompt - cached')
    if counts['completion_tokens'] != EXPECTED_GENERATION:
        raise SystemExit(f'{label} turn {turn}: completion {counts["completion_tokens"]} '
                         f'!= {EXPECTED_GENERATION}')
    return cached


def summarise(paths, out):
    receipts = [json.loads(Path(p).read_text()) for p in paths]
    labels = ['control', 'candidate']
    by = dict(zip(labels, receipts))
    expected = expected_heads()
    servers = {label: by[label].get('server') for label in labels}
    for label in labels:
        server = servers[label]
        if not isinstance(server, dict):
            raise SystemExit(f'{label}: serving-process identity missing')
        for key in ('python', 'prefix', 'omlx_head_path', 'omlx_head_sha256'):
            if not isinstance(server.get(key), str) or not server[key]:
                raise SystemExit(f'{label}: serving identity missing {key}')
        if not valid_sha(server['omlx_head_sha256']):
            raise SystemExit(f'{label}: serving head sha256 invalid')
    control_head = servers['control']['omlx_head_sha256']
    candidate_head = servers['candidate']['omlx_head_sha256']
    if control_head != expected['before']:
        raise SystemExit(f'control head {control_head} != overlay before {expected["before"]}')
    if candidate_head != expected['after']:
        raise SystemExit(f'candidate head {candidate_head} != overlay after {expected["after"]}')
    turns = []
    arms = [by['control'], by['candidate']]
    if any(len(arm['turns']) != 2 for arm in arms):
        raise SystemExit('live session arms must both have exactly two turns')
    cached = {label: [] for label in labels}
    for a, b in zip(by['control']['turns'], by['candidate']['turns']):
        if a['turn'] != b['turn'] or a['turn'] not in (1, 2):
            raise SystemExit(f"turn mismatch: {a.get('turn')} vs {b.get('turn')}")
        for label, turn in (('control', a), ('candidate', b)):
            if not valid_sha(turn.get('content_sha')):
                raise SystemExit(f'{label} turn {turn["turn"]}: content_sha missing/invalid')
            cached[label].append(validate_usage(label, turn['turn'], turn.get('usage')))
        turns.append(dict(
            turn=a['turn'],
            status_ok=a['status'] == b['status'] == 200,
            content_sha_equal=a['content_sha'] == b['content_sha'],
            usage_equal=a['usage'] == b['usage'],
            control_chars=a['content_chars'], candidate_chars=b['content_chars'],
            control_cached=cached['control'][-1], candidate_cached=cached['candidate'][-1]))
    continuation = (cached['control'][0] == 0 and cached['candidate'][0] == 0
                    and cached['control'][1] > 0 and cached['candidate'][1] > 0)
    pipelines = {label: by[label].get('decode_pipeline') for label in labels}
    pipeline_ok = all((pipelines[label] or {}).get('installed') is True
                      and (pipelines[label] or {}).get('interval') == EXPECTED_PIPELINE_INTERVAL
                      and (pipelines[label] or {}).get('attempts', 0) > 0
                      and (pipelines[label] or {}).get('failures') == 0
                      for label in labels)
    result = dict(
        schema='ds41f.wpv1.live-session.v1',
        servers=servers,
        expected_heads=expected,
        distinct_heads=control_head != candidate_head,
        control_head_sha256=control_head,
        candidate_head_sha256=candidate_head,
        continuation_cached=continuation,
        pipeline_ok=pipeline_ok,
        control=dict(turns=by['control']['turns'], pipeline=pipelines['control']),
        candidate=dict(turns=by['candidate']['turns'], pipeline=pipelines['candidate']),
        turns=turns,
        ok=bool(continuation and pipeline_ok
                and all(t['status_ok'] and t['content_sha_equal'] and t['usage_equal']
                        for t in turns)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(ok=result['ok'], turns=turns,
                          distinct_heads=result['distinct_heads'],
                          continuation_cached=continuation,
                          heads=dict(control=control_head, candidate=candidate_head),
                          attempts={k: (pipelines[k] or {}).get('attempts')
                                    for k in labels}), indent=1))
    return 0 if result['ok'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-url', default='http://127.0.0.1:8111')
    parser.add_argument('--server-identity', type=Path,
                        help='identity JSON written by serve_arm.py in the serving process')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--summarise', nargs=2, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    if args.summarise:
        return summarise(args.summarise, args.out)
    return run(args.base_url, args.out, args.server_identity)


if __name__ == '__main__':
    raise SystemExit(main())
