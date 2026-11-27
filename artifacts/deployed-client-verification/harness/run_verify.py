"""Start the deployed-source and checkout servers, drive the shipped pi-ai client."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PYTHON = Path('/Volumes/SDXC-512/ds41f-1017/bin/python')
DECK = HERE/'extracted/dsh/node_modules/@deepseek-ai'
NEW_PORT, OLD_PORT = 18511, 18512
ENV = dict(__import__('os').environ, DS41F_CHECKPOINT='/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
NEW_LOG, OLD_LOG = HERE/'new-requests.jsonl', HERE/'old-requests.jsonl'

def wait(port, process, name):
    deadline = time.time() + 90
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f'{name} exited early: {process.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise SystemExit(f'{name} did not become ready')

def show(name, process):
    if process.poll() is None:
        return
    output = process.stdout.read() if process.stdout else ''
    print(f'--- {name} exited {process.returncode}: {output[-2000:]}')

with subprocess.Popen([str(PYTHON), str(HERE/'prepare.py')], cwd=HERE) as prep:
    if prep.wait() != 0:
        raise SystemExit('payload preparation failed')

new = subprocess.Popen([str(PYTHON), str(HERE/'server.py'), '--checkout', str(ROOT),
                        '--port', str(NEW_PORT), '--log', str(NEW_LOG)],
                       cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
old = subprocess.Popen([str(PYTHON), '-I', str(HERE/'server.py'), '--port', str(OLD_PORT),
                        '--log', str(OLD_LOG)],
                       cwd='/tmp', env=ENV | {'PYTHONPATH': ''}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    wait(NEW_PORT, new, 'new server')
    wait(OLD_PORT, old, 'old server')
    client = subprocess.run(['node', str(HERE/'client.mjs'), str(HERE), str(NEW_PORT), str(OLD_PORT),
                             str(HERE/'context.json'), str(HERE/'params.json'), str(NEW_LOG),
                             str(OLD_LOG), str(DECK)],
                            cwd=HERE, capture_output=True, text=True, timeout=180)
    print(client.stdout)
    if client.stderr:
        print('--- client stderr:', client.stderr[-2000:])
    (HERE/'client-result.json').write_text(client.stdout)
    if client.returncode != 0:
        sys.exit(client.returncode)
finally:
    for process in (new, old):
        if process.poll() is None:
            process.terminate()
    for name, process in (('new', new), ('old', old)):
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        show(name, process)
