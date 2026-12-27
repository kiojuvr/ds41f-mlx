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
from typing import Sequence

_INSTALL_LOCK = threading.Lock()
_ACTIVE = None

# Bounded per-thread attribution: the serving path has one inference thread,
# but a diagnostic process may import and call the model from several.
_MAX_THREAD_NAMES = 8

# Maximum sequence width treated as a decode/verify forward (covers wide 32-row copy
# verify and 2..32 warm short-suffix decode). Anything wider is prefill (P6 chunked append
# or ordinary prefill), which owns its own cadence and must not be interrupted or
# phase-shifted by DecodePipeline.
DEFAULT_MAX_DECODE_ROWS = 32


def engram_aware_boundaries(
    n_layers: int,
    interval: int,
    engram_layer_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Compute decode-only layer boundaries that avoid redundant splits near Engram.

    ``language.py`` already emits ``mx.async_eval(h, pre)`` immediately before
    and after every Engram layer (effective boundaries ``e - 1`` and ``e``).
    Dropping interval boundaries within ``±1`` of an Engram layer (``e - 1``,
    ``e``, ``e + 1``) avoids double-splitting around Engram while keeping even
    chunks across the remaining layers (e.g. ``(7, 23, 31)`` for Flash-1017's
    40 layers with ``engram_layer_ids=(1, 14)`` and ``interval=8``).
    """
    skip = set()
    for e in engram_layer_ids:
        ei = int(e)
        skip.update((ei - 1, ei, ei + 1))
    boundaries = []
    pos = interval - 1
    while pos < n_layers - 1:
        if pos not in skip:
            boundaries.append(pos)
        pos += interval
    return tuple(boundaries)


class DecodePipeline:
    """Install one decode-only, layer-aligned async-eval cadence over ``Block.__call__``.

    Prefill forwards (``h.shape[1] > max_decode_rows``) are skipped untouched so
    P6 chunked prefill neither incurs extra sync splits nor drifts the decode
    phase. When the loaded block exposes ``block.attn._layer`` and ``block._config``,
    boundaries are anchored to exact layer indices via ``engram_aware_boundaries``
    (or explicit ``layers``); synthetic blocks without layer metadata fall back
    to the monotonic ``interval`` counter.
    """

    def __init__(
        self,
        interval: int = 8,
        *,
        max_decode_rows: int = DEFAULT_MAX_DECODE_ROWS,
        layers: Sequence[int] | None = None,
    ):
        if type(interval) is not int or interval <= 0:
            raise ValueError('decode pipeline interval must be a positive int')
        if type(max_decode_rows) is not int or max_decode_rows <= 0:
            raise ValueError('decode pipeline max_decode_rows must be a positive int')
        if layers is not None:
            parsed = tuple(int(x) for x in layers)
            if any(type(x) is not int or x < 0 for x in layers):
                raise ValueError('decode pipeline layers must be non-negative ints')
            self.layers: tuple[int, ...] | None = parsed
            self._resolved_layers: frozenset[int] | None = frozenset(parsed)
        else:
            self.layers = None
            self._resolved_layers = None
        self.interval = interval
        self.max_decode_rows = max_decode_rows
        self.blocks = 0
        self.skipped_prefill = 0
        self.attempts = 0
        self.failures = 0
        self.first_error: str | None = None
        self._threads: dict[str, int] = {}
        self._original = None
        self._language = None

    @property
    def installed(self) -> bool:
        return self._original is not None

    def _boundaries_for(self, block) -> frozenset[int] | None:
        if self._resolved_layers is not None:
            return self._resolved_layers
        cfg = getattr(block, '_config', None)
        n_layers = getattr(cfg, 'n_layers', None) if cfg is not None else None
        if isinstance(n_layers, int) and n_layers > 0:
            engram = getattr(cfg, 'engram_layer_ids', ()) or ()
            self._resolved_layers = frozenset(
                engram_aware_boundaries(n_layers, self.interval, engram)
            )
            return self._resolved_layers
        return None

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
                h = args[0] if args else kwargs.get('h')
                shape = getattr(h, 'shape', None)
                if shape is not None and len(shape) >= 2 and int(shape[1]) > pipeline.max_decode_rows:
                    pipeline.skipped_prefill += 1
                    return out
                pipeline.blocks += 1
                name = threading.current_thread().name
                if name in pipeline._threads:
                    pipeline._threads[name] += 1
                elif len(pipeline._threads) < _MAX_THREAD_NAMES:
                    pipeline._threads[name] = 1
                else:
                    pipeline._threads['other'] = pipeline._threads.get('other', 0) + 1
                layer_id = getattr(getattr(block, 'attn', None), '_layer', None)
                if isinstance(layer_id, int):
                    boundaries = pipeline._boundaries_for(block)
                    should_eval = (
                        layer_id in boundaries
                        if boundaries is not None
                        else ((layer_id + 1) % pipeline.interval == 0)
                    )
                else:
                    should_eval = (pipeline.blocks % pipeline.interval == 0)
                if should_eval:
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
        return dict(
            interval=self.interval,
            max_decode_rows=self.max_decode_rows,
            resolved_layers=(
                None if self._resolved_layers is None else sorted(self._resolved_layers)
            ),
            installed=self.installed,
            blocks=self.blocks,
            skipped_prefill=self.skipped_prefill,
            attempts=self.attempts,
            failures=self.failures,
            first_error=self.first_error,
            threads=dict(sorted(self._threads.items())),
        )

    def __repr__(self) -> str:
        return (
            f'DecodePipeline(interval={self.interval}, max_decode_rows={self.max_decode_rows}, '
            f'installed={self.installed}, blocks={self.blocks}, '
            f'skipped_prefill={self.skipped_prefill}, attempts={self.attempts}, '
            f'failures={self.failures})'
        )
