"""Secondary baseline cases: concurrency, multimodal, tool-carrying request.

Reuses the same upstream external client as bench_driver.py.  Each case records
client timings only; server-side phases are read from the Runtime evidence
stream by matching order.
"""
import argparse
import asyncio
import base64
import importlib
import io
import json
import os
import sys
import time
import types
from pathlib import Path

import httpx

UPSTREAM = Path(os.environ.get('OMLX_UPSTREAM', '/tmp/omlx-client')).resolve()
OUT = Path(os.environ.get('BENCH_OUT_DIR') or 'rerun-extras')
sys.path.insert(0, str(UPSTREAM))
import omlx  # noqa: E402

admin = types.ModuleType('omlx.admin')
admin.__path__ = [str(UPSTREAM / 'omlx/admin')]
sys.modules['omlx.admin'] = admin
b = importlib.import_module('omlx.admin.benchmark')
e = importlib.import_module('omlx.admin.external_api')

BASE = os.environ.get('BENCH_BASE_URL', 'http://127.0.0.1:8100')  # measurement instance, not :8000


async def health():
    async with httpx.AsyncClient() as c:
        r = await c.get(f'{BASE}/health')
        r.raise_for_status()
        return r.json()


async def stream(client, messages, max_tokens, extra_body=None):
    t0 = time.perf_counter()
    stats = await client.stream_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0)
    return dict(label_ttft=stats.first_content_time - stats.start_time,
                generation_s=stats.last_content_time - stats.first_content_time,
                e2e_s=stats.end_time - stats.start_time,
                wall_s=time.perf_counter() - t0,
                prompt_tokens=stats.prompt_tokens, completion_tokens=stats.completion_tokens,
                cached_tokens=stats.cached_tokens)


def png_bytes(width=1280, height=720):
    from PIL import Image
    image = Image.new('RGB', (width, height))
    pixels = image.load()
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            pixels[x, y] = ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = e.ExternalEndpointConfig(base_url=f'{BASE}/v1', model='deepseek-v4.1-flash',
                                      extra_body={'reasoning_effort': 'none'})
    client = e.ExternalAPIClient(config)
    results = []
    try:
        # 1. concurrency: two simultaneous 2K requests
        prompt = b._generate_external_prompt(2048, 'code_python')
        msgs = [{'role': 'user', 'content': prompt}]
        t0 = time.perf_counter()
        pair = await asyncio.gather(*(stream(client, msgs, 64) for _ in range(2)),
                                    return_exceptions=True)
        results.append(dict(case='concurrent_two_2k', wall_s=time.perf_counter() - t0,
                            outcomes=[p if isinstance(p, dict) else repr(p) for p in pair],
                            after=await health()))
        results[-1]['after'] = None

        # 2. tool-carrying request (tool definitions present, small output)
        tools = [{'type': 'function', 'function': {
            'name': 'lookup_weather', 'description': 'Return deterministic weather for a city.',
            'parameters': {'type': 'object', 'additionalProperties': False,
                           'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
        tool_prompt = ('Use the lookup_weather tool for Kyoto, then answer with the temperature. '
                       + prompt[:4000])
        results.append(dict(case='tool_carrying',
                            **_run(await stream(client, [{'role': 'user', 'content': tool_prompt}], 128))))

        # 3. multimodal: one 1280x720 PNG + text, Messages protocol
        image = base64.b64encode(png_bytes()).decode()
        vision_prompt = (b._generate_external_prompt(4096, 'code_python') +
                         '\n\nDescribe the image in one sentence.')
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': vision_prompt},
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': image}}]}]
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=None) as probe:
            body = {'model': 'deepseek-v4.1-flash', 'max_tokens': 64, 'stream': False,
                    'messages': messages, 'thinking': {'type': 'disabled'}}
            response = await probe.post(f'{BASE}/v1/messages', json=body)
            elapsed = time.perf_counter() - t0
            results.append(dict(case='multimodal_1_image', status=response.status_code,
                                wall_s=elapsed,
                                usage=(response.json().get('usage') if response.status_code == 200
                                       else response.text[:400])))
        (OUT / 'client-extras.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(results, indent=2)[:3000], flush=True)
    finally:
        await client.aclose()


def _run(value):
    return value


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-url', default=BASE, help='measurement instance; never Production by default')
    ap.add_argument('--out-dir', default=str(OUT), help='new directory for this run')
    args = ap.parse_args()
    BASE = args.base_url
    OUT = Path(args.out_dir)
    asyncio.run(main())
