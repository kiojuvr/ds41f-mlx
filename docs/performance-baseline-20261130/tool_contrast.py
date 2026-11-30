"""Controlled tools/no-tools contrast on the ordinary Chat Completions surface.

Both requests carry the same prompt and generation budget; only the `tools`
array differs.  Streamed over SSE, so first-content and end timings are the
client's own.
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

# Default to the measurement instance; override with --base-url only when you
# deliberately want to probe Production.
DEFAULT_BASE = os.environ.get('BENCH_BASE_URL', 'http://127.0.0.1:8100')
PROMPT = ('Use the lookup_weather tool for Kyoto, then answer with the temperature. '
          + 'Explain why a computer uses a cache. Compare latency, throughput, locality, '
            'and memory bandwidth. ' * 60)
TOOLS = [{'type': 'function', 'function': {
    'name': 'lookup_weather', 'description': 'Return deterministic weather for a city.',
    'parameters': {'type': 'object', 'additionalProperties': False,
                   'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]


def run(label, tools, max_tokens=64, base=DEFAULT_BASE):
    body = {'model': 'deepseek-v4.1-flash', 'stream': True, 'max_tokens': max_tokens,
            'temperature': 0, 'reasoning_effort': 'none',
            'messages': [{'role': 'user', 'content': PROMPT}]}
    if tools:
        body['tools'] = TOOLS
    request = urllib.request.Request(f'{base}/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = None
    usage = None
    content_deltas = 0
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices') or ():
                delta = choice.get('delta') or {}
                if delta.get('content') or delta.get('tool_calls'):
                    content_deltas += 1
                    if first is None:
                        first = time.perf_counter()
    end = time.perf_counter()
    return {'label': label, 'tools_sent': bool(tools),
            'ttft_s': None if first is None else first - start,
            'e2e_s': end - start,
            'content_deltas': content_deltas,
            'prompt_tokens': (usage or {}).get('prompt_tokens'),
            'completion_tokens': (usage or {}).get('completion_tokens')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default=DEFAULT_BASE)
    ap.add_argument('--out', default='rerun-tool-contrast.json')
    args = ap.parse_args()
    rows = []
    for tools in (False, True, False, True):
        rows.append(run('tools' if tools else 'no_tools', tools, base=args.base_url))
        print(json.dumps(rows[-1]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(rows, fh, indent=2)
        fh.write('\n')


if __name__ == '__main__':
    main()
