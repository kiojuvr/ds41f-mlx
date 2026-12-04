#!/usr/bin/env python3
"""Bounded public ordinary-MTP benchmark; run with a non-editable installed Python.

No executor patches, cache injection, sampling tuning or automatic retry.
The in-process HTTP app is the ordinary production app (not a development executor).
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--installation-record', type=Path, default=None,
                        help='tracked install-time record written by record_install_wheel.py')
    args = parser.parse_args()
    from fastapi.testclient import TestClient
    import mlx.core as mx
    import ds41f_mlx
    from ds41f_mlx.mtp_identity import config, inspect
    cfg = config(profile='mtp-serving-v1')
    # Match canonical launch: admission precedes imports of the physical engine.
    identity = inspect(cfg)
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request
    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)

    def installation_record():
        """Verify the measured wheel against the install-time record or direct_url digest."""
        try:
            distribution = metadata.distribution('ds41f-mlx')
            dist_info = Path(distribution._path)
            direct = dist_info / 'direct_url.json'
            installed_record = (dist_info / 'RECORD').read_bytes()
            document = json.loads(direct.read_text())
        except Exception:  # missing/unknown installation record
            return {'status': 'unavailable'}
        url = str(document.get('url', ''))
        wheel = Path(url[7:]).resolve() if url.startswith('file://') else None
        direct_sha = hashlib.sha256(direct.read_bytes()).hexdigest()
        installed_sha = hashlib.sha256(installed_record).hexdigest()

        def parse(blob):
            entries = {}
            for line in blob.decode().splitlines():
                parts = line.split(',')
                if len(parts) >= 2 and parts[1]:
                    entries[parts[0]] = parts[1]
            return entries

        current = None
        record_matches = False
        if wheel is not None and wheel.is_file():
            current = hashlib.sha256(wheel.read_bytes()).hexdigest()
            try:
                with zipfile.ZipFile(wheel) as archive:
                    name = next(item for item in archive.namelist()
                                if item.endswith('/RECORD') and 'ds41f_mlx-' in item)
                    built = parse(archive.read(name))
                installed = parse(installed_record)
                # Supplementary: the install-time SHA is the wheel identity.
                record_matches = all(installed.get(key) == digest
                                     for key, digest in built.items() if digest)
            except (OSError, StopIteration, zipfile.BadZipFile):
                record_matches = False
        result = {'status': 'wheel_unverifiable', 'version': distribution.version,
                  'dist_info': str(dist_info), 'direct_url': str(direct),
                  'direct_url_sha256': direct_sha,
                  'installed_record_sha256': installed_sha,
                  'wheel': str(wheel) if wheel else None, 'wheel_sha256': None,
                  'wheel_digest_source': 'unavailable', 'current_file_sha256': current,
                  'wheel_record_matches': record_matches}

        def malformed(value):
            return (not isinstance(value, str) or len(value) != 64
                    or any(char not in '0123456789abcdef' for char in value))

        if args.installation_record is not None:
            try:
                record = json.loads(args.installation_record.read_text())
            except (OSError, json.JSONDecodeError):
                result['status'] = 'record_unreadable'
                return result
            if record.get('schema') != 'ds41f.bridge-installation-wheels.v1':
                result['status'] = 'record_mismatch'
                return result
            entry = None
            for candidate in (record.get('arms') or {}).values():
                if isinstance(candidate, dict) and str(candidate.get('venv', '')).rstrip('/') == str(sys.prefix).rstrip('/'):
                    entry = candidate
                    break
            if entry is None:
                result['status'] = 'record_mismatch'
                return result
            result['installation_record'] = {
                'path': str(args.installation_record),
                'sha256': hashlib.sha256(args.installation_record.read_bytes()).hexdigest()}
            if entry.get('wheel_digest_source') not in ('install-record', 'direct_url'):
                result['status'] = 'wheel_unverifiable'
                return result
            result['wheel_digest_source'] = entry['wheel_digest_source']
            result['wheel_sha256'] = entry.get('wheel_sha256')
            result['wheel'] = entry.get('wheel')
            if (malformed(entry.get('wheel_sha256')) or current != entry['wheel_sha256']
                    or malformed(entry.get('direct_url_sha256'))
                    or entry['direct_url_sha256'] != direct_sha
                    or malformed(entry.get('installed_record_sha256'))
                    or entry['installed_record_sha256'] != installed_sha
                    or (entry.get('installed_module')
                        and Path(entry['installed_module']).resolve() != Path(ds41f_mlx.__file__).resolve())
                    or (entry.get('wheel') and Path(entry['wheel']).resolve() != wheel)):
                result['status'] = 'wheel_mismatch'
                return result
            result['status'] = 'PASS'
            return result

        archive = document.get('archive_info') if isinstance(document.get('archive_info'), dict) else {}
        install_hash = archive.get('hash')
        if isinstance(install_hash, str) and install_hash.startswith('sha256='):
            install_hash = install_hash.split('=', 1)[1]
        elif isinstance(archive.get('hashes'), dict):
            install_hash = archive['hashes'].get('sha256')
        if malformed(install_hash):
            return result
        result['wheel_digest_source'] = 'direct_url'
        result['wheel_sha256'] = install_hash
        if current != install_hash:
            result['status'] = 'wheel_mismatch'
            return result
        result['status'] = 'PASS'
        return result

    receipt = dict(schema='ds41f.public-mtp-benchmark.v1', identity=identity,
        installed_module=str(Path(ds41f_mlx.__file__).resolve()),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        python=platform.python_version(), macos=platform.mac_ver()[0],
        dependencies={d.metadata['Name']: d.version for d in metadata.distributions()},
        workload_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        installation=installation_record(),
        cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+'\n')
    save()

    def body(messages):
        # Sampling omitted deliberately: ordinary headless production defaults.
        return dict(model='deepseek-v4.1-flash', messages=messages, max_tokens=256,
                    reasoning_effort='none')

    def sized_request(size):
        unit = ' Ledger: immutable checkpoints preserve committed state; independent branches retain coherent target and draft frontiers.\n'
        intro = f'Agent maintenance journal for workload {size}. Treat the ledger as reference data.\n'
        task = '\nWrite a detailed engineering plan for maintaining this long-running agent session: explain checkpoint ownership, safe branching, cancellation, tool-result reconciliation, and incremental continuation. Give at least twenty numbered recommendations with explanations. Do not copy the ledger.\n'
        n = size // len(tokenizer.encode(unit))
        def make(n):
            return body([dict(role='user', content=intro+unit*n+task)])
        request = make(n)
        prepared = prepare_request('chat_completions', json.dumps(request).encode(), tokenizer=tokenizer,
                                   recipe_path=cfg.recipe_path, checkpoint=cfg.checkpoint_path, ordinary=True)
        n += (size-len(prepared.token_ids)) // len(tokenizer.encode(unit))
        return make(n)

    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    try:
        with TestClient(app) as client:
            # Normal model load, outside request timers. Cold means no compatible
            # retained conversation, NOT cold disk/Metal/compiler/model startup.
            t0 = time.perf_counter()
            backend.load()
            mx.synchronize()
            receipt['model_load_s'] = time.perf_counter()-t0
            print('Model loaded', receipt['model_load_s'], flush=True)

            def run(label, request, retained=False):
                print('Running', label, flush=True)
                t0 = time.perf_counter()
                response = client.post('/v1/chat/completions', json=request)
                wall = time.perf_counter()-t0
                response.raise_for_status()
                result = response.json()
                trace = dict(backend.serving_traces[-1])
                stats = trace['mtp_stats']
                considered = stats['copy_verified']+stats['native_verified']
                accepted = stats['copy_accepted']+stats['native_accepted']
                proposed = stats['copy_proposed']+stats['native_proposed']
                row = dict(label=label, state='paired continuation' if retained else 'cold',
                    request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
                    response=result, trace=trace, wall_s=wall,
                    derived=dict(prompt_tokens=result['usage']['prompt_tokens'],
                        generated_tokens=len(trace['canonical_generated']),
                        decode_tokens_per_s=len(trace['canonical_generated'])/trace['decode_s'],
                        proposed_drafts=proposed, considered_drafts=considered,
                        accepted_drafts=accepted, acceptance=accepted/considered if considered else None),
                    mlx_process_cumulative_peak_bytes=mx.get_peak_memory())
                receipt['cases'].append(row)
                save()  # Retain evidence even if a correctness assertion fails.
                print(json.dumps(dict(label=label, wall_s=wall, derived=row['derived'],
                    phases={k:v for k,v in trace.items() if k.endswith('_s')},
                    cached=trace['cached_tokens'], suffix=trace['remaining_suffix_tokens'])), flush=True)
                assert trace['cache_published'] and not trace['cancelled']
                assert trace['prompt_replay'] == trace['full_cache_repack'] == 0
                assert set(trace['target_offsets']+trace['dspark_offsets']) == {trace['canonical_frontier']}
                assert len(trace['canonical_generated']) == 256
                assert trace['execution_sampling'] == 'stochastic'
                if retained:
                    assert trace['cached_tokens'] >= 262000
                else:
                    assert trace['cached_tokens'] == 0
                if retained:
                    assert trace['remaining_suffix_tokens'] < 1024
                health = client.get('/health').json()
                assert not health['fatal_error'] and not health['active_requests'] and not health['queued_requests']
                return result

            # Discarded kernel warm-up: a different short prompt keeps the
            # measured 8K cache-cold while absorbing lazy compilation and
            # first-call setup.  The warm-up is not part of the measured cases.
            warmup_start = time.perf_counter()
            warmup = client.post('/v1/chat/completions', json=dict(
                model='deepseek-v4.1-flash',
                messages=[dict(role='user',
                               content='Warm-up: reply with the single word ready.')],
                max_tokens=8, reasoning_effort='none'))
            warmup.raise_for_status()
            receipt['warmup'] = dict(status='PASS',
                prompt_tokens=warmup.json()['usage']['prompt_tokens'],
                wall_s=time.perf_counter()-warmup_start)
            save()
            health = client.get('/health').json()
            assert not health['fatal_error'] and not health['active_requests'] and not health['queued_requests']

            for size in (8192, 32768, 131072, 262144):
                request = sized_request(size)
                result = run(str(size)+'-cold', request)
            # Three consecutive ordinary requests extend the real settled output.
            # No checkpoint manipulation or special benchmark/session protocol.
            messages = request['messages']
            for turn in range(1, 4):
                messages = messages + [result['choices'][0]['message'], dict(role='user',
                    content=f'Continuation {turn}: expand the engineering plan with at least twenty further concrete recommendations, focusing on retained-prefix state coherence and safe tool execution. Do not repeat earlier text.')]
                result = run('262144-continuation-'+str(turn), body(messages), retained=True)
            receipt['status'] = 'PASS'
            save()
    finally:
        backend.close()


if __name__ == '__main__':
    main()
