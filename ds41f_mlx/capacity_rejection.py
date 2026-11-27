"""Deterministic admission refusals that repeating the same input cannot satisfy.

One allowlist serves both the bounded failure record and the client error object.
Only frozen codes, bounded numeric workload facts and a cache-outcome enum cross
that boundary: never a prompt, image, request body, path, exception text, local
or traceback. A refusal here means the current input can never execute as sent;
it is not a transient capacity/availability condition.
"""
from __future__ import annotations

# Client-visible rejection codes. Patch and pixel budgets are chargeable-input
# limits; coverage is a cache/history relation that a smaller image set does not
# automatically resolve, so the two must not share one "reduce" remedy.
PATCH_BUDGET = 'fresh_vision_patch_budget'
PIXEL_BUDGET = 'fresh_vision_pixel_budget'
COVERAGE = 'historical_image_coverage'
CODES = frozenset({PATCH_BUDGET, PIXEL_BUDGET, COVERAGE})

# Why the paired cache lookup produced no restoration for an independent request.
NO_CANDIDATE = 'no_candidate'
LEASE_UNAVAILABLE = 'lease_unavailable'
PAYLOAD_UNAVAILABLE = 'payload_unavailable'
RESTORE_FAILED = 'restore_failed'
REFUSED = 'refused'
RESTORED = 'restored'
RETAINED_LEASE_UNAVAILABLE = 'retained_lease_unavailable'
RETAINED_PAYLOAD_UNAVAILABLE = 'retained_payload_unavailable'
RETAINED_RESTORE_FAILED = 'retained_restore_failed'
CACHE_OUTCOMES = frozenset({NO_CANDIDATE, LEASE_UNAVAILABLE, PAYLOAD_UNAVAILABLE,
                            RESTORE_FAILED, REFUSED, RESTORED,
                            RETAINED_LEASE_UNAVAILABLE, RETAINED_PAYLOAD_UNAVAILABLE,
                            RETAINED_RESTORE_FAILED})

# Bounded workload facts. Absent/None means "not observed"; a missing restored
# frontier must never be published as zero, which would read as a cache hit.
NUMERIC_FIELDS = ('image_count', 'covered_images', 'total_patches', 'fresh_patches',
                  'fresh_pixels', 'fresh_frontier', 'candidate_frontier',
                  'restored_frontier', 'required_image_frontier',
                  'patch_budget', 'pixel_budget')

REMEDIATION = ('reduce the images in the conversation history, or start a new '
               'conversation with a text handoff')
STATUS_CODE = 400
RETRYABLE = False


def bounded_diagnostic(values: dict | None) -> dict:
    """Keep only bounded scalar workload facts; drop everything unrecognized."""
    record = {}
    for key, value in (values or {}).items():
        if key not in NUMERIC_FIELDS:
            continue
        # bool is an int subclass; keep it discrete rather than coercing.
        if value is None or isinstance(value, (bool, int)):
            record[key] = value
        elif isinstance(value, float) and value == value and abs(value) != float('inf'):
            record[key] = value
    return record


class CapacityRejection(ValueError):
    """A bounded, non-retryable admission refusal.

    ``message`` is a fixed content-free description. ``diagnostic`` is numeric
    workload evidence; ``cache_outcome`` is the bounded lookup classification.
    """
    category = 'capacity_rejection'
    retryable = RETRYABLE
    status_code = STATUS_CODE

    def __init__(self, code: str, message: str, *, diagnostic: dict | None = None,
                 cache_outcome: str | None = None):
        if code not in CODES:
            raise ValueError('unknown capacity rejection code')
        super().__init__(message)
        self.code = code
        self.message = message
        self.diagnostic = bounded_diagnostic(diagnostic)
        self.cache_outcome = cache_outcome if cache_outcome in CACHE_OUTCOMES else None
        self.remediation = REMEDIATION

    def annotate(self, *, cache_outcome: str | None = None, **values) -> 'CapacityRejection':
        """Replace cache/restored context with what the scheduler actually observed."""
        self.diagnostic.update(bounded_diagnostic(values))
        if cache_outcome in CACHE_OUTCOMES:
            self.cache_outcome = cache_outcome
        return self

    def fill(self, values: dict | None) -> 'CapacityRejection':
        """Supply workload facts only when the raise site did not already know them."""
        for key, value in bounded_diagnostic(values).items():
            self.diagnostic.setdefault(key, value)
        return self

    def failure_record(self) -> dict:
        """Bounded fields for one failure record; no text beyond frozen codes."""
        record = dict(rejection_code=self.code, capacity=dict(self.diagnostic))
        if self.cache_outcome is not None:
            record['cache_outcome'] = self.cache_outcome
        return record

    def wire_fields(self) -> dict:
        """Same bounded facts for the client error object, plus the remedy."""
        return dict(code=self.code, retryable=self.retryable,
                    remediation=self.remediation, capacity=dict(self.diagnostic))
