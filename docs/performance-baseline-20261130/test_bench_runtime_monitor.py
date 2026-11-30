"""Unit test for the measurement instance's trace monitor.

Two failure modes this pins down:

1. `session_traces` is a `deque(maxlen=32)`, so a monitor that diffs by length
   silently stops recording at request 33.
2. A monitor that clears its `seen` set wholesale re-emits the entries the deque
   still holds, so a long run duplicates traces with no new settlement.
3. A failed history read must not be treated as an empty history: pruning `seen`
   against `[]` re-emits everything on the next successful read.

No model, no server, no MLX: the helpers are pure.
"""
import collections
import importlib.util
from pathlib import Path


def load_helpers():
    # Import the module without executing main(); it only defines functions and
    # imports stdlib + (inside main) the Runtime.
    path = Path(__file__).with_name('bench_runtime_server.py')
    spec = importlib.util.spec_from_file_location('bench_runtime_server_helpers', path)
    module = importlib.util.module_from_spec(spec)
    source = path.read_text()
    # Execute just the helper definitions to avoid importing MLX/ds41f_mlx.
    head = source.split('def main() -> int:')[0]
    namespace: dict = {}
    exec(compile(head, str(path), 'exec'), namespace)
    return (namespace['poll_once'], namespace['poll_traces'],
            namespace['pending_traces'], namespace['trace_key'])


def main() -> int:
    poll_once, poll_traces, pending_traces, trace_key = load_helpers()
    hist = collections.deque(maxlen=32)
    seen: set[str] = set()
    written: list[str] = []

    def poll() -> int:
        return poll_traces(list(hist), seen, lambda item: written.append(item['response_id']))

    # 1. 40 settlements through a 32-entry history: nothing is lost.
    for i in range(40):
        hist.append({'response_id': f'r{i}'})
        poll()
    assert written == [f'r{i}' for i in range(40)], written
    # history unchanged: a further poll must add nothing.
    assert poll() == 0 and len(written) == 40, 're-emitted without a new settlement'

    # 2. the old bug's threshold: past 8,192 keys the monitor must still not
    #    re-emit or duplicate.
    written.clear(); seen.clear(); hist.clear()
    for i in range(8193):
        hist.append({'response_id': f'k{i}'})
        poll()
    assert len(written) == 8193, len(written)
    assert len(set(written)) == 8193, 'duplicate trace written'
    before = len(written)
    assert poll() == 0, 're-emitted the deque contents after the 8,193rd settlement'
    assert len(written) == before
    assert len(seen) <= hist.maxlen, f'seen grew to {len(seen)}'

    # 3. a failed read must not re-open already written traces.
    written.clear(); seen.clear(); hist.clear()
    for i in range(3):
        hist.append({'response_id': f'f{i}'})
    assert poll_once(lambda: hist, seen, lambda item: written.append(item['response_id'])) == 3

    def broken():
        raise RuntimeError('transient history read failure')

    assert poll_once(broken, seen, lambda item: written.append('DUP')) == 0
    assert 'DUP' not in written
    # same history readable again: nothing new, nothing repeated
    assert poll_once(lambda: hist, seen, lambda item: written.append('DUP')) == 0
    assert written == ['f0', 'f1', 'f2'], written

    assert trace_key({'scheduler_request_id': 'x'}) == 'x'
    assert trace_key({}).startswith('obj:')
    print('PASS: 40/40 through a maxlen=32 deque, 8,193 unique with no re-emission, '
          f'failed read does not duplicate (seen bounded to {len(seen)})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
