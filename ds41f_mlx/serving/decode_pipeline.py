# SPDX-License-Identifier: MIT
"""E11: hand the lazy decode pass to MLX every N layers (scheduling only).

The verify pass builds all ~40 target layers lazily and blocks once, when the
scheduler reads the logits. On this host that leaves the CPU encoding the whole
chain before the GPU receives work, so submission and encode sit on the
critical path. Evaluating the running hidden state every N blocks with
``mx.async_eval`` hands the queued graph to MLX in chunks and lets the next
chunks' encode overlap the earlier chunks' execution; the final logits read
still evaluates exactly the same arrays.

Measured on the production payload (same-process pairs, temperature 0):
-5.82 / -5.17 / -5.67 / -4.98 % per token at 2K / 8K / 32K / 128K over 12/12
eligible pairs, with an identical canonical sequence, identical verify-cycle
count and bit-identical published checkpoints (283 slots at every context); a
live two-turn session (-6.46 % / -7.15 %) and a 256-token generation (-5.09 %)
reproduce it. See docs/performance-e11-pipeline.

Scope and safety:

* scheduling only — no arithmetic is added or removed, no cache slot is
  touched, and no result is read earlier than the pass already reads it;
* off by default — ``ProductionMTPBackend`` installs a pipeline only when one
  is injected explicitly (the implementation trial), so ``ds41f-serve`` runs
  exactly as before;
* one process/one model — installation patches ``Block.__call__`` once and a
  second pipeline in the same process is refused;
* a failed ``async_eval`` is counted and swallowed, never raised: a scheduling
  hint must not fail a request, and the pass then runs exactly the lazy graph
  it ran before. ``failures``/``first_error`` stay observable.
"""

from __future__ import annotations

import threading

_INSTALL_LOCK = threading.Lock()
_ACTIVE = None

# Bounded per-thread attribution: the serving path has one inference thread,
# but a diagnostic process may import and call the model from several.
_MAX_THREAD_NAMES = 8


class DecodePipeline:
    """Install one async-eval cadence over the loaded model's Block calls.

    ``interval`` is the number of consecutive ``Block.__call__`` results between
    ``mx.async_eval`` calls. The pass rebuilds its 40-layer chain on every
    verify cycle, so the cadence resets with the call sequence (the counter is
    continuous; 40 is divisible by every production interval below 40, and a
    reset mid-chain would only move one boundary).
    """

    def __init__(self, interval: int = 8):
        if type(interval) is not int or interval <= 0:
            raise ValueError('decode pipeline interval must be a positive int')
        self.interval = interval
        self.blocks = 0
        self.attempts = 0
        self.failures = 0
        self.first_error: str | None = None
        self._threads: dict[str, int] = {}
        self._original = None
        self._language = None

    @property
    def installed(self) -> bool:
        return self._original is not None

    def install(self) -> 'DecodePipeline':
        """Patch the installed oMLX ``Block.__call__``; idempotent refusal on twice."""
        global _ACTIVE
        import mlx.core as mx
        with _INSTALL_LOCK:
            if _ACTIVE is not None:
                raise RuntimeError(
                    f'a decode pipeline is already installed in this process ({_ACTIVE!r})')
            from omlx.patches.deepseek_v41 import language
            self._language = language
            self._original = language.Block.__call__
            pipeline = self

            def pipelined(block, *args, **kwargs):
                out = pipeline._original(block, *args, **kwargs)
                pipeline.blocks += 1
                name = threading.current_thread().name
                if name in pipeline._threads:
                    pipeline._threads[name] += 1
                elif len(pipeline._threads) < _MAX_THREAD_NAMES:
                    pipeline._threads[name] = 1
                else:
                    pipeline._threads['other'] = pipeline._threads.get('other', 0) + 1
                if pipeline.blocks % pipeline.interval == 0:
                    try:
                        if isinstance(out, tuple):
                            values = [value for value in out if value is not None]
                        else:
                            values = [] if out is None else [out]
                        if values:
                            pipeline.attempts += 1
                            mx.async_eval(*values)
                    except Exception as exc:  # noqa: BLE001 - counted, never hides a request
                        pipeline.failures += 1
                        if pipeline.first_error is None:
                            pipeline.first_error = f'{type(exc).__name__}: {exc}'[:300]
                return out

            language.Block.__call__ = pipelined
            _ACTIVE = self
        return self

    def uninstall(self) -> None:
        global _ACTIVE
        with _INSTALL_LOCK:
            if _ACTIVE is not self:
                return
            self._language.Block.__call__ = self._original
            self._original = None
            _ACTIVE = None

    def to_json(self) -> dict:
        return dict(interval=self.interval, installed=self.installed,
                    blocks=self.blocks, attempts=self.attempts,
                    failures=self.failures, first_error=self.first_error,
                    threads=dict(sorted(self._threads.items())))

    def __repr__(self) -> str:
        return (f'DecodePipeline(interval={self.interval}, installed={self.installed}, '
                f'blocks={self.blocks}, attempts={self.attempts}, '
                f'failures={self.failures})')
