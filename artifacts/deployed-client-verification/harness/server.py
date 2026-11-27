"""Model-free ds41f ordinary server for real-client refusal verification.

--checkout selects this checkout; without it the installed package is imported
(launch with -I from a directory outside the checkout for the deployed source).
The Scheduler/Lane/cache are real; native load/start/settle are stubbed.
"""
import argparse, json, os, sys, time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument('--checkout', type=Path)
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--log', type=Path, required=True)
parser.add_argument('--force-capacity', action='store_true')
args = parser.parse_args()
if args.checkout is not None:
    sys.path.insert(0, str(args.checkout))
import ds41f_mlx
from ds41f_mlx import execution_identity
from ds41f_mlx.mtp_identity import checkpoint_variant, config
import json as _json, sysconfig
manifest = Path(sysconfig.get_paths()['purelib'])/'ds41f_mlx/execution_manifest.json'
execution_identity._admitted_variant = checkpoint_variant(_json.loads(manifest.read_text()))
from ds41f_mlx.observability import Projection
from ds41f_mlx.serving.production_mtp import ProductionMTPBackend, ProductionScheduler
from ds41f_mlx.serving.paired_checkpoint import PairedCheckpointAuthority
from ds41f_mlx.serving.server import create_app
import uvicorn

MX = SimpleNamespace(eval=lambda *arrays: None)
previous = dict(os.environ)
backend = ProductionMTPBackend(runtime_config=config(profile='mtp-serving-v1'))
backend.dependency_identity = 'client-verify'
backend._model = object()
backend.load = lambda: None
backend._retire = lambda rec: None
backend._settle = lambda rec, trace: None
backend.telemetry = Projection()
backend.telemetry.lifecycle('READY')
scheduler = object.__new__(ProductionScheduler)
scheduler.checkpoints = PairedCheckpointAuthority('identity', MX)
scheduler.waiting, scheduler.running, scheduler.requests = deque(), {}, {}
scheduler.request_id_to_uid, scheduler.uid_to_request_id = {}, {}
scheduler._pending_abort_ids, scheduler._completed = set(), []
scheduler.last_settlement = None
scheduler.session_leases = {}
scheduler.total_prompt_tokens = scheduler.total_completion_tokens = 0
scheduler.batch_generator = None
scheduler.close_serving = lambda: None
scheduler.backend = backend
def add_request(req):
    req.prompt_token_ids = list(req.prompt)
    req.num_prompt_tokens = len(req.prompt_token_ids)
    scheduler.waiting.append(req)
    scheduler.requests[req.request_id] = req
scheduler.add_request = add_request
backend.scheduler = scheduler
if args.force_capacity:
    def forced_schedule(self):
        request = self.waiting.popleft()
        trace = request.trace
        trace['failure_stage'] = 'fresh_vision_workload'
        try:
            from ds41f_mlx.capacity_rejection import CapacityRejection, PATCH_BUDGET
            mm = request.prepared.multimodal
            diagnostic = (mm.workload_diagnostic(0) if mm is not None else
                          dict(image_count=8, total_patches=38272, fresh_patches=38272,
                               patch_budget=36864, fresh_frontier=0, restored_frontier=None))
            exc = CapacityRejection(PATCH_BUDGET,
                'aggregate image patch budget exceeded (fresh Vision workload)', diagnostic=diagnostic)
            exc.annotate(cache_outcome='no_candidate')
        except ImportError:
            exc = ValueError('aggregate image patch budget exceeded (fresh Vision workload)')
        if request.prepared.multimodal is not None:
            request.prepared.multimodal.release_sources()
        self._retire(request, error=exc)
        return [], []
    ProductionScheduler._schedule_waiting = forced_schedule

app = create_app(profile='mtp-serving-v1', runtime_config=backend.runtime_config, backend=backend)

class Counting:
    def __init__(self, inner, log):
        self.inner, self.log = inner, log
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.inner(scope, receive, send)
        chunks, statuses = [], []
        async def counting_receive():
            message = await receive()
            if message.get('type') == 'http.request' and message.get('body'):
                chunks.append(message['body'])
            return message
        async def counting_send(message):
            if message.get('type') == 'http.response.start':
                statuses.append(message['status'])
            await send(message)
        try:
            return await self.inner(scope, counting_receive, counting_send)
        finally:
            body = b''.join(chunks)
            record = {'method': scope['method'], 'path': scope['path'],
                      'status': statuses[:1], 'body_bytes': len(body), 't': time.time()}
            if scope['method'] == 'POST' and b'"messages"' in body:
                try:
                    payload = _json.loads(body)
                except ValueError:
                    payload = {}
                record['keys'] = sorted(k for k in payload if isinstance(k, str))
                record['message_count'] = len(payload.get('messages') or [])
                record['tool_count'] = len(payload.get('tools') or [])
            with open(self.log, 'a') as handle:
                handle.write(_json.dumps(record) + '\n')

args.log.write_text('')
print('serving', Path(ds41f_mlx.__file__).resolve().parent, 'on', args.port, flush=True)
try:
    uvicorn.run(Counting(app, args.log), host='127.0.0.1', port=args.port,
                log_level='error', access_log=False)
finally:
    os.environ.clear(); os.environ.update(previous)
