#!/usr/bin/env python3
"""Item-3 measurement: whole-request vs chunked Vision embedding residency.

Run with -I in an independently installed candidate built from --source. The
existing 36,864-patch guard is retained; this tool changes no admission limit.
It measures where restoration, P6 prefill and checkpoint capture overlap, and
records the evidence needed to decide whether chunking replaces the guard.
"""
import argparse
import asyncio
import base64
from dataclasses import replace
import ctypes
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from unittest.mock import patch

GiB = 1024**3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--modes', default='eager,chunked')
    p.add_argument('--text-repeat', type=int, default=550)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    assert modes and set(modes) <= {'eager', 'chunked'}, modes

    def save(name, value):
        (a.output/name).write_text(json.dumps(value, indent=2, default=str)+'\n')
    def command(*args):
        return subprocess.check_output(args, text=True)
    def host():
        return dict(vm=command('vm_stat'), pressure=command('memory_pressure', '-Q'),
                    swap=command('sysctl', 'vm.swapusage'))
    save('host-before.json', host())
    from ds41f_mlx.mtp_identity import config, inspect
    from ds41f_mlx.execution_identity import inspect_payload
    cfg = replace(config(profile='mtp-serving-v1'), kv_root=a.output/'unused-kv')
    identity = inspect(cfg)
    authority, _ = inspect_payload()
    assert authority['checkpoint_variant'] == 'flash-1017'
    import ds41f_mlx
    installed = Path(ds41f_mlx.__file__).parent
    hashes = {}
    for src in (a.source/'ds41f_mlx').rglob('*.py'):
        rel = src.relative_to(a.source/'ds41f_mlx')
        data = (installed/rel).read_bytes()
        assert data == src.read_bytes(), str(rel)
        hashes[str(rel)] = sha256(data).hexdigest()
    save('sources.json', hashes)
    save('identity.json', identity)
    cfg.apply_environment()
    import mlx.core as mx
    from PIL import Image
    from ds41f_mlx.runtime import multimodal as mm
    from ds41f_mlx.serving.server import prepare_request, load_v41_tokenizer
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity, backend.glm_profile = identity['identity_sha256'], identity['glm_profile']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    lib = ctypes.CDLL('/usr/lib/libproc.dylib')
    case = 'startup'
    stop, unsafe = threading.Event(), []
    lock = threading.Lock()

    def check():
        if unsafe:
            raise RuntimeError('qualification safety stop: '+repr(unsafe))
    def sample(event, **extra):
        buf = ctypes.create_string_buffer(1024)
        assert lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0
        row = dict(t=time.monotonic(), case=case, event=event,
            footprint=ctypes.c_uint64.from_buffer(buf, 72).value,
            lifetime_peak=ctypes.c_uint64.from_buffer(buf, 240).value,
            mlx_active=mx.get_active_memory(), mlx_cache=mx.get_cache_memory(),
            mlx_peak=mx.get_peak_memory(), **extra)
        with lock, (a.output/'samples.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        if max(row['footprint'], row['mlx_active']+row['mlx_cache']) > 380*GiB:
            unsafe.append('380 GiB process/allocator stop')
    def watch():
        try:
            while not stop.wait(2):
                row = host()
                row['t'] = time.monotonic()
                row['reserve_proxy'] = sum(int(re.search(n+r':\s+(\d+)', row['vm'])[1])*16384
                    for n in ('Pages free', 'Pages inactive', 'Pages speculative'))
                with (a.output/'host.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                if row['reserve_proxy'] < 60*GiB or int(re.search(r'free percentage: (\d+)%', row['pressure'])[1]) < 25:
                    unsafe.append('host reserve/pressure stop')
                if re.search(r'used = (?!0\.00M)\S+', row['swap']):
                    unsafe.append('nonzero swap')
                sample('watch')
        except BaseException as exc:
            unsafe.append('observer failed: '+repr(exc))
    def image(size, color='red', fmt='PNG'):
        out = BytesIO()
        with Image.new('RGB', size, color) as im:
            im.save(out, format=fmt)
        return dict(type='image', source=dict(type='base64',
            media_type='image/png' if fmt == 'PNG' else 'image/jpeg',
            data=base64.b64encode(out.getvalue()).decode()))
    def long_text(tag):
        # Deterministic ordinary text, no control tokens; token count is asserted
        # by prepare_request rather than estimated here.
        return (f'{tag} alpha bravo charlie delta echo foxtrot golf hotel ' * a.text_repeat)
    def conversation(blocks):
        return [dict(role='user', content=[*blocks, dict(type='text', text='Reply only OK.')])]
    def spread_history(tag):
        """Seven prior turns, each with one large image and long text."""
        messages, block = [], []
        colors = ['red', 'green', 'blue', 'yellow', 'white', 'black', 'gray']
        for i, color in enumerate(colors):
            messages.append(dict(role='user', content=[
                image((1280, 720), color), dict(type='text', text=long_text(f'{tag} {i}'))]))
            messages.append(dict(role='assistant', content='OK'))
        messages.append(dict(role='user', content=[dict(type='text', text='Reply only OK.')]))
        return messages
    def prepare(history, max_tokens=16):
        raw = json.dumps(dict(model=cfg.model_id, max_tokens=max_tokens, temperature=0,
            thinking={'type': 'disabled'}, messages=history, stream=False)).encode()
        assert len(raw) < 20*1024**2
        return prepare_request('messages', raw, tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                               checkpoint=cfg.checkpoint_path, ordinary=True)
    def prepare_rejected():
        try:
            prepare(conversation([image((1280, 720))] * 8))
        except Exception as exc:
            assert 'patch budget' in str(exc), str(exc)
            save('guard-rejection.json', dict(error=str(exc), model_loaded=False))
        else:
            raise AssertionError('retained patch guard did not reject 8 large images')
    encoded = 0
    original = mm._encode_span
    def observed(*args, **kwargs):
        nonlocal encoded
        check()
        sample('image:before')
        value = original(*args, **kwargs)
        encoded += 1
        sample('image:after', embedding_bytes=value.nbytes)
        return value
    receipts = []
    async def run(label, history, expected_encoded, expected_cache, max_tokens=16):
        nonlocal case, encoded
        case, encoded = label, 0
        check()
        mx.reset_peak_memory()
        sample('prepare:before')
        prepared = prepare(history, max_tokens)
        inp = prepared.multimodal
        tokens = len(prepared.token_ids)
        sample('prepare:after', prompt_tokens=tokens)
        await backend._call(backend._enqueue, prepared, tokenizer, label)
        final = None
        for _ in range(64):
            check()
            result = await backend._call(backend.scheduler.step)
            final = next((o for o in result.outputs if o.finished), None)
            if final is not None:
                break
        assert final is not None
        trace = final.serving_trace
        assert not inp._sources and encoded == expected_encoded
        assert not backend.scheduler.requests and not backend.scheduler.running
        receipt = dict(case=label, mode=trace.get('vision_embedding_mode'), prompt_tokens=tokens,
            images=len(inp.spans), patches=sum(s.grid[0]*s.grid[1] for s in inp.spans),
            encoded=encoded, cached_tokens=trace.get('cached_tokens'), error=final.error,
            p6_segments=trace.get('p6_segments'),
            vision_peak_live_rows=trace.get('vision_peak_live_rows'),
            vision_peak_live_bytes=trace.get('vision_peak_live_bytes'),
            vision_s=trace.get('vision_s'),
            mlx_peak=mx.get_peak_memory())
        if final.error:
            receipt['failure_stage'] = trace.get('failure_stage')
        else:
            assert (trace['cached_tokens'] > 0) == expected_cache
            C = trace['canonical_frontier']
            assert set(trace['target_offsets']+trace['dspark_offsets']) == {C}
            assert trace['cache_published'] and trace['prompt_replay'] == trace['full_cache_repack'] == 0
        receipts.append(receipt)
        save('requests.json', receipts)
        sample('settled', **{k: receipt[k] for k in
            ('encoded', 'cached_tokens', 'p6_segments', 'vision_peak_live_rows')})
        check()
        return trace
    async def native():
        await backend._call(backend.load)
        sample('loaded')
        prepare_rejected()
        previous = backend.vision_embedding_mode
        try:
            for mode in modes:
                backend.vision_embedding_mode = mode
                if backend.scheduler is not None:
                    backend.scheduler.checkpoints.clear()
                mx.clear_cache()
                await run(f'cold-small:{mode}', conversation([image((512, 512))]), 1, False)
                cold = spread_history(mode)
                trace = await run(f'cold-long-images:{mode}', cold, 7, False)
                assert receipts[-1]['p6_segments'] and receipts[-1]['p6_segments'] >= 2
                history = cold + [dict(role='assistant', content=trace['response']['content']),
                    dict(role='user', content=[image((640, 480), 'blue'),
                        image((800, 600), 'green'),
                        dict(type='text', text='Reply only OK twice.')])]
                trace = await run(f'partial-hit:{mode}', history, 2, True)
                history = history + [dict(role='assistant', content=trace['response']['content']),
                    dict(role='user', content='Reply only OK again.')]
                await run(f'full-reuse:{mode}', history, 0, True)
        finally:
            backend.vision_embedding_mode = previous
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with patch.object(mm, '_encode_span', observed):
            asyncio.run(native())
        save('result.json', dict(status='PASS_ITEM3_MEASURED', modes=modes, unsafe=unsafe, overrides=None))
    except BaseException as exc:
        save('result.json', dict(status='STOPPED', error=repr(exc), unsafe=unsafe))
        raise
    finally:
        stop.set()
        watcher.join()
        asyncio.run(backend.shutdown_serving())
        sample('closed')
        save('host-after.json', host())
        backend.close()


if __name__ == '__main__':
    def expired(*_):
        raise TimeoutError('finite 5400 second qualification deadline')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(5400)
    main()
