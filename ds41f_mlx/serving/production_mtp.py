"""Default ordinary serving over the pinned Scheduler and qualified MTP core.

Scheduler queues/IDs/abort admission remain upstream. Only its model-specific
external-prefill, decode, and completion hooks differ: qualified P5/recipe
settlement replaces generic prefill/parser/backend-finish cache publication.
"""
import asyncio
import logging
from time import perf_counter, monotonic
from uuid import uuid4

from anyio import CancelScope
from fastapi.responses import JSONResponse
from omlx.scheduler import Scheduler, SchedulerConfig, SchedulerOutput
from omlx.request import Request, RequestOutput, RequestStatus, SamplingParams

from .decode_pipeline import DecodePipeline
from .internal_mtp import InternalMTPQualificationBackend, QualificationSession
from .paired_checkpoint import PairedCheckpointAuthority
from .capacity import context_envelope, validate_ordinary_capacity
from ds41f_mlx.capacity_rejection import COVERAGE, CapacityRejection
from ds41f_mlx.observability import phase, metrics, failure
from ds41f_mlx.runtime.mtp_resources import (
    DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES,
    DEFAULT_IDLE_RESIDENCY_REFRESH_SECONDS,
    DEFAULT_IDLE_WIRED_HOLD_SECONDS,
    MAX_IDLE_WIRED_HOLD_SECONDS,
    IdleWiredLimitHold,
)

logger = logging.getLogger('ds41f.operator.settlement')

# HTTP transport liveness only; never a Recipe event or inference deadline.
SSE_HEARTBEAT_INTERVAL = 15.0


class ProductionScheduler(Scheduler):
    def __init__(self, backend):
        import mlx.core as mx
        from mlx_lm.generate import generation_stream
        tokenizer = getattr(backend._execution_tokenizer, 'tokenizer', backend._execution_tokenizer)
        super().__init__(backend._model.language_model, tokenizer,
                         SchedulerConfig(max_num_seqs=1, completion_batch_size=1,
                                         prefill_step_size=2048, decode_fairness=False,
                                         model_name=backend.dependency_identity), generation_stream)
        self.backend = backend
        from .production_sessions import ProductionSessions
        # One pin per retained logical conversation plus two publication slots.
        # All pairs remain in the SAME upstream refcounted authority, with
        # root-tail lookup capacity matched to retention so auxiliary /v1/messages
        # calls cannot silently orphan still-retained conversation checkpoints.
        retained = ProductionSessions.MAX_LIVE + 2
        self.checkpoints = PairedCheckpointAuthority(
            backend.dependency_identity, mx,
            retained_checkpoints=retained, context_tokens=backend.context_tokens,
            tail_index_limit=retained,
        )
        self.paged_cache_manager = self.checkpoints.paged
        self._completed = []
        self._pending_cache_clear = False
        self.last_settlement = None
        self.session_leases = {}

    def flush_deferred_cache_clear(self):
        if not getattr(self, '_pending_cache_clear', False):
            return
        self._pending_cache_clear = False
        clear = getattr(self.backend, 'clear_mlx_cache', None)
        if callable(clear):
            clear()

    def _new_batch(self, *args, **kwargs):
        from mlx_lm.generate import BatchGenerator
        if self.batch_generator is not None:
            raise RuntimeError('Scheduler already owns an executable batch')
        self.batch_generator = BatchGenerator(*args, **kwargs)
        return self.batch_generator

    @staticmethod
    def _coverage_rejection(mm, message, frontier, request):
        """Bounded coverage refusal at the frontier the decision used."""
        diagnostic = mm.workload_diagnostic(frontier)
        diagnostic['required_image_frontier'] = request.required_image_frontier
        return CapacityRejection(COVERAGE, message, diagnostic=diagnostic)

    def _annotate_rejection(self, request, trace, restored, exc):
        """Attach observed cache context to a refusal before it is recorded."""
        if not isinstance(exc, CapacityRejection):
            return
        exc.annotate(cache_outcome=trace.get('cache_outcome'),
                     restored_frontier=None if restored is None else len(restored[2]))
        candidate = trace.get('candidate_frontier')
        if candidate is not None:
            exc.annotate(candidate_frontier=candidate)
        mm = request.prepared.multimodal
        if mm is not None and 'total_patches' not in exc.diagnostic:
            frontier = candidate if candidate is not None else (
                None if restored is None else len(restored[2]))
            exc.fill(mm.workload_diagnostic(frontier))
            exc.diagnostic.setdefault('required_image_frontier', request.required_image_frontier)

    def _schedule_waiting(self):
        if self.running or not self.waiting:
            return [], []
        self.flush_deferred_cache_clear()
        request = self.waiting.popleft()
        rec, trace = request.execution, request.trace
        primary_failed = False
        restored = None
        def capture(target, rings, tokens):
            from .prefix_resume import freeze_provenance
            if isinstance(self.checkpoints, PairedCheckpointAuthority):
                prov = freeze_provenance(getattr(rec, 'provenance', None), kind='prompt_end')
                request.prompt_checkpoint = self.checkpoints.capture(
                    target, rings, tokens, request.image_identities, provenance=prov
                )
            else:
                request.prompt_checkpoint = self.checkpoints.capture(target, rings, tokens, request.image_identities)
        try:
            phase(self.backend, trace, 'CACHE_LOOKUP')
            logical = getattr(request, 'logical_session', None)
            # Ordinary prefix hints are bounded and may forget a pinned root
            # tail. Sessions restore the SAME authority's exact upstream lease,
            # never a longer ordinary hit or replay from a shorter hint/miss.
            observe = lambda name: phase(self.backend, trace, name)
            admit = None
            mm = request.prepared.multimodal
            if mm is not None:
                from ds41f_mlx.runtime.multimodal import MAX_REQUEST_PATCHES
                if sum(s.grid[0] * s.grid[1] for s in mm.spans) > MAX_REQUEST_PATCHES:
                    def admit(checkpoint):
                        trace['failure_stage'] = 'admission'
                        from .paired_checkpoint import pair_bytes, projected_pair_bytes
                        from ds41f_mlx.mtp_identity import image_capability
                        cap = image_capability()
                        if not cap.historical_patch_discount:
                            raise ValueError('aggregate image patch budget exceeded (unqualified numerical profile)')
                        C = len(checkpoint.tokens)
                        trace['candidate_frontier'] = C
                        trace['failure_stage'] = 'historical_image_coverage'
                        mm.validate_prefix(C, list(checkpoint.images))
                        reconstruct_messages = (
                            request.prepared.protocol == 'messages'
                            and logical is None
                            and rec.owner is None
                            and mm.sequential_patch_validation
                            and cap.sequential_patches
                        )
                        if C < request.required_image_frontier and not reconstruct_messages:
                            raise self._coverage_rejection(mm,
                                'historical image pair unavailable; image replay/re-encode forbidden', C, request)
                        trace['failure_stage'] = 'fresh_vision_workload'
                        mm.validate_workload(C)
                        # Layout/byte qualification below is admission evidence,
                        # not a chargeable fresh-workload capacity decision.
                        trace['failure_stage'] = 'admission'
                        # Include the pinned five-position speculative block,
                        # not only the canonical output reservation.
                        end = len(request.prompt_token_ids) + self.backend.request_max_tokens(request.prepared) + 5
                        roots = sum(pair_bytes(c) for c in self.checkpoints._payloads.values())
                        projected = (pair_bytes(checkpoint)
                                     if reconstruct_messages and C < 128
                                     else projected_pair_bytes(checkpoint, end))
                        stats = self.checkpoints.paged.get_stats()
                        # Logical nbytes are not allocator reservations or process
                        # footprint. Keep the layout validator, not the obsolete
                        # qualification ceilings. Selection/leases stay upstream.
                        trace.update(historical_patch_discount=True,
                            historical_planned_patches=sum(s.grid[0] * s.grid[1] for s in mm.spans),
                            fresh_encoder_patches=sum(s.grid[0] * s.grid[1] for s in mm.spans if s.start >= C),
                            selected_pair_frontier=C, selected_pair_bytes=pair_bytes(checkpoint),
                            retained_pair_bytes=roots, projected_pair_bytes=projected,
                            requested_pair_frontier=end, retained_pair_roots=len(self.checkpoints._payloads),
                            paired_free_blocks=stats.free_blocks,
                            paired_evictable_blocks=len(self.checkpoints.paged.get_evictable_blocks(len(self.checkpoints._payloads))),
                            legacy_pair_bytes_exceeded=projected > 12 * 1024**2,
                            legacy_root_bytes_exceeded=roots > 192 * 1024**2)
                        metrics(self.backend, trace)
            if logical is not None and logical.canonical:
                restored = self.checkpoints.acquire_retained(self.session_leases.get(logical.session_id),
                    request.prompt_token_ids, timings=trace, observe=observe, images=request.image_identities, admit=admit)
            else:
                restored = self.checkpoints.acquire(request.prompt_token_ids, timings=trace, observe=observe,
                                                    images=request.image_identities, admit=admit)
            from .prefix_resume import (
                LEVEL_OFF,
                configured_prefix_resume_level,
                provenance_for_cold,
                provenance_for_exact_restore,
                provenance_for_resume,
            )
            if restored is not None:
                rec.cache, rec.rings, rec.canonical = restored
                rec.provenance = provenance_for_exact_restore(
                    getattr(self.checkpoints, 'last_restored_provenance', None),
                    len(rec.canonical),
                )
            elif logical is None and request.prepared.multimodal is None:
                resume_level = configured_prefix_resume_level()
                resumed = None
                if resume_level != LEVEL_OFF and hasattr(self.checkpoints, 'acquire_prefix_resume'):
                    lm = getattr(getattr(self.backend, '_model', None), 'language_model', None)
                    hasher = getattr(lm, '_hasher', None)
                    resumed = self.checkpoints.acquire_prefix_resume(
                        request.prompt_token_ids,
                        level=resume_level,
                        images=request.image_identities,
                        hasher=hasher,
                    )
                if resumed is not None:
                    plan, donor_ckpt, rec.cache, rec.rings, guard = resumed
                    rec.canonical = list(request.prompt_token_ids[:plan.replay_start])
                    rec.resume_plan = plan
                    rec.resume_guard = guard
                    donor_prov = getattr(donor_ckpt, 'provenance', None)
                    rec.provenance = provenance_for_resume(donor_prov, plan)
                    trace.update(
                        prefix_resume_level=plan.level,
                        prefix_resume_replay_start=plan.replay_start,
                        prefix_resume_keep_len=plan.keep_len,
                        prefix_resume_saved_rows=plan.saved_rows,
                        prefix_resume_donor_kind=(
                            donor_prov.kind if donor_prov is not None else 'unknown'
                        ),
                    )
                else:
                    rec.provenance = provenance_for_cold()
            else:
                rec.provenance = provenance_for_cold()
            logical = getattr(request, 'logical_session', None)
            if logical is not None and logical.canonical and tuple(rec.canonical) != logical.canonical:
                raise RuntimeError('canonical session pair unavailable or mismatched; prompt replay forbidden')
            if request.prepared.multimodal is not None:
                restored_frontier = None if restored is None else len(rec.canonical)
                trace['failure_stage'] = 'historical_image_coverage'
                request.prepared.multimodal.validate_prefix(len(rec.canonical),
                    [s for s in request.image_identities if s['start'] < len(rec.canonical)])
                # Wire age is not a numerical input. Independent Messages may
                # reconstruct from a genuine miss or the actual validated pair,
                # never a fractional image or an already executable owner.
                reconstruct_messages = (request.prepared.protocol == 'messages' and logical is None
                    and rec.owner is None and
                    ((restored is None and not rec.canonical and rec.cache is None and rec.rings is None)
                     or (restored is not None and bool(rec.canonical))))
                if len(rec.canonical) < request.required_image_frontier and not reconstruct_messages:
                    raise self._coverage_rejection(request.prepared.multimodal,
                        'historical image pair unavailable; image replay/re-encode forbidden',
                        restored_frontier, request)
                trace['failure_stage'] = 'fresh_vision_workload'
                # A genuine no-restoration refusal states the restored frontier
                # as absent; zero would be indistinguishable from a cache hit.
                request.prepared.multimodal.validate_workload(restored_frontier)
                # Validate every fresh source before _start can create native
                # state. Preparation already decoded these immutable bytes.
                trace['failure_stage'] = 'vision_preparation'
                request.prepared.multimodal.validate_sources(len(rec.canonical))
            request.cached_tokens = trace['cached_tokens'] = (
                0 if getattr(rec, 'resume_plan', None) is not None else len(rec.canonical)
            )
            request.remaining_tokens = request.prompt_token_ids[len(rec.canonical):]
            trace['remaining_suffix_tokens'] = len(request.remaining_tokens)
            metrics(self.backend, trace)
            trace['failure_stage'] = 'native_start'
            request.native_started = True
            trace['native_started'] = True
            metrics(self.backend, trace)
            acquire_hold = getattr(self.backend, '_acquire_idle_wired_hold', None)
            if callable(acquire_hold):
                acquire_hold()
                request._wired_hold_acquired = True
            self.backend._start(rec, request.prepared, request.recipe_tokenizer, trace,
                                checkpoint_capture=capture, batch_generator_factory=self._new_batch)
            # P5 revoked the producer and inserted the held-out terminal into
            # THIS Scheduler's native batch. Register the unique request/UID.
            uid = rec.owner.uid
            if rec.owner._bg is not self.batch_generator or uid is None:
                raise RuntimeError('foreign P5 executable owner')
            request.batch_uid = uid
            self.request_id_to_uid[request.request_id] = uid
            self.uid_to_request_id[uid] = request.request_id
            request.status = RequestStatus.RUNNING
            self.running[request.request_id] = request
            self.total_prompt_tokens += request.num_prompt_tokens
            return [request], []
        except BaseException as exc:
            primary_failed = True
            try:
                self._annotate_rejection(request, trace, restored, exc)
            except BaseException:
                pass  # diagnostics never replace the admission refusal
            self._retire(request, error=exc)
            return [], []
        finally:
            if request.prepared.multimodal is not None:
                try:
                    request.prepared.multimodal.release_sources()
                except BaseException as exc:
                    if primary_failed:
                        failure(self.backend, dict(trace, failure_stage='cleanup'), exc,
                                scheduler_id=request.request_id, secondary=True,
                                native_started=request.native_started,
                                fatal=bool(self.backend.fatal_error))
                    else:
                        trace['failure_stage'] = 'cleanup'
                        self._retire(request, error=exc)

    def _retire(self, request, *, error=None, cancelled=False):
        rec, trace = request.execution, request.trace
        primary_stage = trace.get('failure_stage', 'unexpected')
        secondary = []
        # Release failures must not erase the original admission/execution error.
        try:
            if request.prepared.multimodal is not None:
                request.prepared.multimodal.release_sources()
        except BaseException as exc:
            if error is not None:
                secondary.append(exc)
            else:
                error, primary_stage = exc, 'cleanup'
        publication = False
        final_capture_s = 0.
        publish_s = 0.
        retire_s = 0.
        phase(self.backend, trace, 'SETTLING')
        try:
            if error is None:
                if rec.owner is not None:
                    self.backend._settle(rec, trace)
                if cancelled and rec.owner is None and 'quiescence' not in trace:
                    # Cancel-park: if an immutable validated prompt checkpoint was already
                    # captured before cancellation, park it so retries / edited prompts
                    # reuse the completed prefill work via exact hit or Prefix Resume.
                    from .prefix_resume import cancel_park_checkpoint
                    if cancel_park_checkpoint(self.checkpoints, request):
                        publication = True
                        trace['cancel_parked'] = True
                elif 'quiescence' not in trace or rec.owner is not None:
                    raise RuntimeError('publication without canonical settlement')
                elif not rec.poisoned:
                    # Both payloads are immutable before their hashes become
                    # discoverable. A prompt capture is never an active alias.
                    # At the envelope ceiling no admitted future prompt can
                    # extend this frontier with a genuine append, P5 holdout
                    # and at least one output token. Keep the earlier prompt
                    # pair instead. This is extendability, not an 8K limit.
                    trace['failure_stage'] = 'publication'
                    t_cap = perf_counter()
                    if len(rec.canonical) + 3 <= self.checkpoints.context_tokens:
                        from .prefix_resume import freeze_provenance
                        if isinstance(self.checkpoints, PairedCheckpointAuthority):
                            prov = freeze_provenance(getattr(rec, 'provenance', None), kind='finish_end')
                            final = self.checkpoints.capture(
                                rec.cache, rec.rings, rec.canonical, request.image_identities,
                                transfer=True, provenance=prov,
                            )
                            rec.cache = rec.rings = None
                        else:
                            final = self.checkpoints.capture(
                                rec.cache, rec.rings, rec.canonical, request.image_identities
                            )
                    else:
                        final = None
                    final_capture_s = perf_counter() - t_cap
                    t_pub = perf_counter()
                    if request.prompt_checkpoint is not None:
                        self.checkpoints.publish(request.prompt_checkpoint)
                    if final is not None:
                        self.checkpoints.publish(final)
                    publish_s = perf_counter() - t_pub
                    publication = True
                    logical = getattr(request, 'logical_session', None)
                    if logical is not None and final is not None:
                        lease = self.checkpoints.retain(rec.canonical, final.images)
                        previous = self.session_leases.get(logical.session_id)
                        self.session_leases[logical.session_id] = lease
                        if previous is not None:
                            self.checkpoints.release(previous)
                        request.session_pair_retained = True
        except BaseException as exc:
            if error is not None:
                secondary.append(exc)
            else:
                error, primary_stage = exc, trace.get('failure_stage', 'settlement')
            rec.poisoned = True
        finally:
            t_ret = perf_counter()
            defer_clear = isinstance(self.backend, InternalMTPQualificationBackend)
            if defer_clear:
                self.backend._defer_cache_clear = True
            try:
                self.backend._retire(rec)
            except BaseException as exc:
                if error is not None:
                    secondary.append(exc)
                else:
                    error, primary_stage = exc, 'cleanup'
            finally:
                if defer_clear:
                    self.backend._defer_cache_clear = False
                    self._pending_cache_clear = True
                retire_s = perf_counter() - t_ret
            # Even native retirement failure cannot leave an executable alias
            # eligible for the next request. Fail the engine, rather than replay.
            if error is not None and request.native_started:
                self.backend.fatal_error = repr(error)
                try:
                    self.checkpoints.clear()
                except BaseException as exc:
                    secondary.append(exc)
            if getattr(request, '_wired_hold_acquired', False):
                request._wired_hold_acquired = False
                release_hold = getattr(self.backend, '_release_idle_wired_hold', None)
                if callable(release_hold):
                    try:
                        release_hold(force=bool(self.backend.fatal_error))
                    except BaseException as exc:
                        secondary.append(exc)
            self.waiting = type(self.waiting)(r for r in self.waiting if r.request_id != request.request_id)
            self.batch_generator = None
            uid = self.request_id_to_uid.pop(request.request_id, None)
            if uid is not None:
                self.uid_to_request_id.pop(uid, None)
            self.running.pop(request.request_id, None)
            self.requests.pop(request.request_id, None)
            request.prompt_checkpoint = None
            response = trace.get('response') or {}
            if request.prepared.protocol == 'messages':
                semantic_finish = response.get('stop_reason') or 'end_turn'
                length_capped = semantic_finish == 'max_tokens'
            else:
                choices = response.get('choices') or []
                semantic_finish = (choices[0].get('finish_reason') if choices else None) or 'stop'
                length_capped = semantic_finish == 'length'
            request.status = (RequestStatus.FINISHED_ABORTED if cancelled else
                              RequestStatus.FINISHED_LENGTH_CAPPED if length_capped else
                              RequestStatus.FINISHED_STOPPED)
            request.output_token_ids = list(trace.get('canonical_generated', ()))
            self.total_completion_tokens += len(request.output_token_ids)
            trace.update(cancelled=cancelled, cache_published=publication,
                         native_started=request.native_started, canonical_settled='quiescence' in trace,
                         final_checkpoint_capture_s=final_capture_s,
                         checkpoint_publish_s=publish_s,
                         retire_s=retire_s,
                         elapsed_s=perf_counter()-trace['t0'])
            self.last_settlement = trace
            if getattr(request, 'logical_session', None) is not None:
                if rec.certificate is not None:
                    rec.certificate.pop('witness', None)  # no diagnostic second history owner
                try:
                    self.backend.production_sessions.publish(request, error)
                except BaseException as exc:
                    if error is not None:
                        secondary.append(exc)
                    else:
                        error, primary_stage = exc, 'publication'
                    self.backend.fatal_error = repr(exc)
                    try:
                        self.checkpoints.clear()
                    except BaseException as cleanup:
                        secondary.append(cleanup)
                    try:
                        self.backend.production_sessions.publish(request, error)
                    except BaseException as cleanup:
                        secondary.append(cleanup)
            if error is not None:
                context = dict(scheduler_id=request.request_id,
                    native_started=request.native_started, settled='quiescence' in trace,
                    published=publication, fatal=bool(self.backend.fatal_error))
                failure(self.backend, dict(trace, failure_stage=primary_stage), error, **context)
                for exc in secondary[:4]:
                    failure(self.backend, dict(trace, failure_stage='cleanup'), exc,
                            secondary=True, **context)
            metrics(self.backend, trace)
            projection = getattr(self.backend, 'telemetry', None)
            if projection is not None:
                try:
                    projection.cache_summary(self.checkpoints.paged.get_stats().to_dict())
                except Exception:
                    pass
                projection.finish(trace.get('diagnostic_id'),
                                  'error' if error else 'abort' if cancelled else semantic_finish)
                if self.backend.fatal_error:
                    projection.lifecycle('FAILED')
            try:
                logger.info('MTP settled request=%s cached=%d canonical=%s published=%s cancelled=%s error=%s replay=%s repack=%s',
                            request.request_id, request.cached_tokens, trace.get('canonical_frontier'),
                            publication, cancelled, type(error).__name__ if error else None,
                            trace.get('prompt_replay'), trace.get('full_cache_repack'))
            except Exception:
                pass  # logging is never settlement or delivery authority
            output = RequestOutput(request_id=request.request_id, finished=True,
                                   finish_reason='error' if error else 'abort' if cancelled else semantic_finish,
                                   error=str(error) if error else None)
            if isinstance(error, CapacityRejection):
                # Structured, bounded refusal for the API layer. The failure
                # record already carries the same numbers, not exception text.
                record = error.failure_record()
                output.error_code = error.code
                output.error_metadata = dict(capacity=record['capacity'],
                                             remediation=error.remediation)
                if 'cache_outcome' in record:
                    output.error_metadata['cache_outcome'] = record['cache_outcome']
            if request.prepared.protocol == 'messages' and (cancelled or rec.poisoned):
                output.error = str(error or trace.get('recovery_error') or 'Messages request cancelled')
            if output.error or cancelled:
                output.recipe_events = ()
                output.recipe_event_names = ()
            elif hasattr(rec, 'pending_delivery_slice'):
                output.recipe_events = rec.pending_delivery_slice(request.delivery_cursor)
                output.recipe_event_names = (
                    rec.pending_delivery_names_slice(request.delivery_cursor)
                    if hasattr(rec, 'pending_delivery_names_slice') else None
                )
            else:
                output.recipe_events = rec.pending_delivery[request.delivery_cursor:]
                output.recipe_event_names = None
            output.recipe_response = trace.get('response')
            output.serving_trace = trace
            self._completed.append(output)
            if getattr(rec, 'resume_guard', None) is not None and rec.cache is not None:
                rec.resume_guard.detach(rec.cache)
            rec.resume_guard = rec.resume_plan = rec.provenance = None
            rec.guard = rec.processor = rec.owner = None
            rec.cache = rec.rings = None
            rec.canonical.clear()

    def _do_abort_request(self, request_id):
        request = self.requests.get(request_id)
        if request is None:
            return False
        if request_id not in self.running:
            if request.prepared.multimodal is not None:
                request.prepared.multimodal.release_sources()
            self.waiting = type(self.waiting)(r for r in self.waiting if r.request_id != request_id)
            self.requests.pop(request_id, None)
            projection = getattr(self.backend, 'telemetry', None)
            if projection is not None:
                projection.finish(request.trace.get('diagnostic_id'), 'abort')
            output = RequestOutput(request_id=request_id, finished=True, finish_reason='abort')
            output.recipe_events, output.recipe_response = (), None
            if getattr(request, 'logical_session', None) is not None:
                self.backend.production_sessions.unstarted(request.logical_session, request_id,
                                                          'cancelled before native admission; no committed turn')
            self._completed.append(output)
        else:
            self._retire(request, cancelled=True)
        return True

    def step(self):
        # No generic cache-corruption recovery/re-prefill: failed mutations burn.
        # The qualified physical adapter is subordinate to this Scheduler and
        # operates only its batch; it has no independent queues or admission.
        output = SchedulerOutput()
        self._process_pending_aborts()
        if self.backend.fatal_error:
            for rid in list(self.requests):
                self._retire(self.requests[rid], error=RuntimeError(self.backend.fatal_error))
        else:
            scheduled, _ = self._schedule_waiting()
            output.scheduled_request_ids = [r.request_id for r in scheduled]
            for request in list(self.running.values()):
                rec = request.execution
                try:
                    request.trace['failure_stage'] = 'native_execution'
                    is_native_backend = isinstance(self.backend, InternalMTPQualificationBackend)
                    if is_native_backend:
                        self.backend._defer_step_metrics = True
                        try:
                            self.backend._advance_application(rec, request.trace)
                            # Drain all already-committed tokens from this verify cycle's
                            # queue in the same worker turn (zero extra GPU cycles,
                            # avoiding m redundant threadpool/event-loop hops and
                            # throttling observability.metrics to once per cycle).
                            while not request.trace.get('application_terminal') and getattr(rec, 'owner', None) is not None:
                                bg = getattr(rec.owner, '_bg', None)
                                gb = getattr(bg, '_generation_batch', None)
                                st = getattr(gb, '_omlx_mtp_state', None)
                                if st is None or not getattr(st, 'queue', None):
                                    break
                                self.backend._advance_application(rec, request.trace)
                        finally:
                            self.backend._defer_step_metrics = False
                        if not request.trace.get('application_terminal'):
                            metrics(self.backend, request.trace)
                    else:
                        self.backend._advance_application(rec, request.trace)
                    if request.trace.get('application_terminal'):
                        self._retire(request)
                    else:
                        if hasattr(rec, 'pending_delivery_len'):
                            end = rec.pending_delivery_len()
                            raw_pending = rec._pending_delivery_list
                        else:
                            raw_pending = rec.pending_delivery
                            end = len(raw_pending)
                        if request.prepared.protocol == 'messages':
                            # A tool block stop is not effect authority. Hold the
                            # tool suffix until the SAME worker canonically settles.
                            names_list = getattr(rec, '_pending_delivery_names', None)
                            for i in range(request.delivery_cursor, end):
                                if (names_list is not None and i < len(names_list)
                                        and names_list[i] not in (None, 'content_block_start')):
                                    continue
                                raw_ev = raw_pending[i]
                                if '"tool_use"' not in raw_ev:
                                    continue
                                import json
                                event = json.loads(raw_ev)
                                if event.get('content_block', {}).get('type') == 'tool_use':
                                    end = i
                                    break
                        events = (
                            rec.pending_delivery_slice(request.delivery_cursor, end)
                            if hasattr(rec, 'pending_delivery_slice')
                            else raw_pending[request.delivery_cursor:end]
                        )
                        event_names = (
                            rec.pending_delivery_names_slice(request.delivery_cursor, end)
                            if hasattr(rec, 'pending_delivery_names_slice')
                            else None
                        )
                        request.delivery_cursor = end
                        item = RequestOutput(request_id=request.request_id)
                        item.recipe_events, item.recipe_response = events, None
                        item.recipe_event_names = event_names
                        output.outputs.append(item)
                except BaseException as exc:
                    self._retire(request, error=exc)
        output.outputs.extend(self._completed)
        self._completed.clear()
        output.finished_request_ids = {r.request_id for r in output.outputs if r.finished}
        output.has_work = bool(output.outputs or self.waiting or self.running)
        return output

    def release_session(self, session_id):
        lease = self.session_leases.pop(session_id, None)
        if lease is not None:
            self.checkpoints.release(lease)

    def close_serving(self):
        for rid in list(self.requests):
            self._do_abort_request(rid)
        self.session_leases.clear()
        self.checkpoints.clear()
        shutdown_hold = getattr(self.backend, '_shutdown_idle_wired_hold', None)
        if callable(shutdown_hold):
            shutdown_hold()
        self.shutdown()


class ProductionMTPBackend(InternalMTPQualificationBackend):
    # Chunked per-segment Vision embeddings bound live embedding residency to
    # O(1 P6 segment) regardless of total image count and reduce cold footprint.
    vision_embedding_mode = 'chunked'

    def __init__(
        self,
        *,
        decode_pipeline: DecodePipeline | None = None,
        idle_wired_hold_seconds: float = DEFAULT_IDLE_WIRED_HOLD_SECONDS,
        idle_wired_watermark_bytes: int | None = None,
        idle_cache_clear_threshold_bytes: int = DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES,
        idle_residency_refresh_seconds: float = DEFAULT_IDLE_RESIDENCY_REFRESH_SECONDS,
        **kwargs,
    ):
        if decode_pipeline is not None and not isinstance(decode_pipeline, DecodePipeline):
            raise TypeError('decode_pipeline must be a DecodePipeline')
        hold_f = float(idle_wired_hold_seconds)
        if not (0.0 <= hold_f <= MAX_IDLE_WIRED_HOLD_SECONDS):
            raise ValueError(
                f'idle_wired_hold_seconds must be in [0, {MAX_IDLE_WIRED_HOLD_SECONDS}], got {idle_wired_hold_seconds!r}'
            )
        refresh_f = float(idle_residency_refresh_seconds)
        if not (0.05 <= refresh_f <= MAX_IDLE_WIRED_HOLD_SECONDS):
            raise ValueError(
                f'idle_residency_refresh_seconds must be in [0.05, {MAX_IDLE_WIRED_HOLD_SECONDS}], got {idle_residency_refresh_seconds!r}'
            )
        super().__init__(**kwargs)
        # Off unless injected explicitly; `ds41f-serve` never passes one.
        self.decode_pipeline = decode_pipeline
        self._idle_wired_hold_seconds = hold_f
        self._idle_wired_watermark_bytes = idle_wired_watermark_bytes
        self._idle_cache_clear_threshold_bytes = int(idle_cache_clear_threshold_bytes)
        self._idle_residency_refresh_seconds = refresh_f
        self._idle_wired_hold: IdleWiredLimitHold | None = None
        self._wired_hold_timer_task = None
        self.scheduler = None
        self._deliveries = {}
        self._settled = {}
        self._pump_task = None
        self._retirement_task = None
        self.serving_traces = self.session_traces
        from ds41f_mlx.runtime.multimodal import VisionFeatureCache
        self.vision_feature_cache = VisionFeatureCache()
        from .production_sessions import ProductionSessions
        self.production_sessions = ProductionSessions(self)
        self.sessions = self.production_sessions.records

    def _ensure_idle_wired_hold(self) -> IdleWiredLimitHold | None:
        if getattr(self, '_idle_wired_hold_seconds', 0.0) <= 0.0:
            return None
        if getattr(self, '_idle_wired_hold', None) is None:
            import mlx.core as mx
            from mlx_lm.generate import generation_stream
            self._idle_wired_hold = IdleWiredLimitHold(
                mx,
                generation_stream,
                hold_seconds=self._idle_wired_hold_seconds,
                watermark_bytes=self._idle_wired_watermark_bytes,
                on_release_clear_cache=lambda: self.clear_mlx_cache(force=True),
            )
        return self._idle_wired_hold

    def _acquire_idle_wired_hold(self) -> None:
        hold = self._ensure_idle_wired_hold()
        if hold is not None:
            hold.acquire()

    def _release_idle_wired_hold(self, *, force: bool = False) -> None:
        hold = getattr(self, '_idle_wired_hold', None)
        if hold is not None:
            hold.release_to_idle(force=force)

    def tick_idle_wired_hold(self) -> bool:
        hold = getattr(self, '_idle_wired_hold', None)
        if hold is None:
            return False
        return hold.tick()

    def _tick_and_refresh_idle_wired_hold(self) -> bool:
        """Tick TTL/watermark first; if still held and idle, refresh Metal residency."""
        hold = getattr(self, '_idle_wired_hold', None)
        if hold is None:
            return True
        if hold.tick() or hold.state != 'held':
            return True
        sched = getattr(self, 'scheduler', None)
        if sched is not None and (sched.running or sched.waiting):
            return False
        hold.refresh_residency()
        return False

    def _shutdown_idle_wired_hold(self) -> None:
        hold = getattr(self, '_idle_wired_hold', None)
        if hold is not None:
            hold.shutdown()

    def clear_mlx_cache(self, *, force: bool = False):
        hold = getattr(self, '_idle_wired_hold', None)
        if not force and hold is not None:
            if hold.tick():
                return
            if hold.should_skip_cache_clear(threshold_bytes=self._idle_cache_clear_threshold_bytes):
                hold.stats.cache_clears_skipped += 1
                return
        super().clear_mlx_cache()
        if hold is not None:
            hold.stats.cache_clears_executed += 1

    def _cancel_wired_hold_timer(self) -> None:
        task = getattr(self, '_wired_hold_timer_task', None)
        if task is not None and not task.done():
            task.cancel()
        self._wired_hold_timer_task = None

    def _schedule_wired_hold_timer(self) -> None:
        hold = getattr(self, '_idle_wired_hold', None)
        if hold is None or hold.state != 'held':
            return
        self._cancel_wired_hold_timer()
        async def _watch():
            try:
                while True:
                    remaining = hold.time_until_expiry()
                    if remaining is None:
                        return
                    # Wake every ~1s to check TTL/watermark and refresh Metal
                    # residency before macOS 26.5 IOGPU's ~2.0-2.5s idle unwire window.
                    await asyncio.sleep(
                        min(self._idle_residency_refresh_seconds, max(0.05, remaining))
                    )
                    released = await self._call(self._tick_and_refresh_idle_wired_hold)
                    if released or hold.state != 'held':
                        return
            except asyncio.CancelledError:
                return
            except Exception:
                logging.getLogger('ds41f.diagnostic').exception(
                    'idle wired-limit hold watcher failed'
                )
                return
            finally:
                if self._wired_hold_timer_task is asyncio.current_task():
                    self._wired_hold_timer_task = None
        self._wired_hold_timer_task = asyncio.create_task(_watch())

    def load(self):
        # Freeze the admitted capacity document before the long model load; a
        # later loss of checkpoint file access must not break a loaded Runtime.
        if getattr(self, '_model', None) is not None:
            return
        t_prod0 = perf_counter()
        from .capacity import freeze_checkpoint_config
        t_freeze0 = perf_counter()
        freeze_checkpoint_config(self.checkpoint)
        freeze_config_s = perf_counter() - t_freeze0
        super().load()
        t_pipe0 = perf_counter()
        if self.decode_pipeline is not None and not self.decode_pipeline.installed:
            self.decode_pipeline.install()
        decode_pipeline_install_s = perf_counter() - t_pipe0
        total_s = perf_counter() - t_prod0
        if getattr(self, 'load_timings', None) is None:
            self.load_timings = {}
        self.load_timings.update(
            freeze_config_s=freeze_config_s,
            decode_pipeline_install_s=decode_pipeline_install_s,
            total_load_s=total_s,
        )
        logging.getLogger('ds41f.operator.startup').info(
            'ProductionMTP load breakdown: total=%.3fs freeze=%.3fs omlx_load=%.3fs configure_mtp=%.3fs pipeline=%.3fs',
            total_s,
            freeze_config_s,
            self.load_timings.get('omlx_load_s', 0.0),
            self.load_timings.get('configure_mtp_s', 0.0),
            decode_pipeline_install_s,
        )

    def close(self):
        self._cancel_wired_hold_timer()
        self._shutdown_idle_wired_hold()
        if getattr(self, 'vision_feature_cache', None) is not None:
            self.vision_feature_cache.clear()
        if self.decode_pipeline is not None and self.decode_pipeline.installed:
            self.decode_pipeline.uninstall()
        super().close()

    def _encode_new_images(self, multimodal, frontier):
        import mlx.core as mx
        from omlx.patches.deepseek_v41.model import Model
        model = self._model
        if type(model) is not Model or not model.config.preserve_mtp:
            raise RuntimeError('Vision requires the admitted pinned MTP Model')
        def encode_span(patches, height, width, kinds):
            # Only this NEW span is embedded; no language forward, prompt
            # replay, cache mutation, or second model/weight owner is involved.
            ids = mx.full((1, len(kinds)), model.config.image_token_id, dtype=mx.int32)
            return model.get_input_embeddings(ids, pixel_values=patches,
                image_grids=[(height, width)], image_spans=[(0, len(kinds))],
                image_types=[list(kinds)]).inputs_embeds[0]
        feat_cache = getattr(self, 'vision_feature_cache', None)
        if getattr(self, 'vision_embedding_mode', 'eager') == 'chunked':
            return multimodal.encode_stream(model, frontier, span_encoder=encode_span, feature_cache=feat_cache)
        return multimodal.encode_new(model, frontier, span_encoder=encode_span, feature_cache=feat_cache)

    def _prefill_tap_start(self, ids, frontier, rings):
        from ds41f_mlx.prefill_fp8_mlx.p6_append import P6_FINAL_TAIL_THRESHOLD
        capacity = rings[0].max_size
        if any(r.max_size != capacity for r in rings):
            raise RuntimeError('incompatible DSpark ring capacities')
        prompt_capture = len(ids) - 2
        # Reuse qualified DwarfStar for the bulk, then an ordinary completing
        # append for every row needed by the bounded physical DSpark rings.
        # No target token is run twice and no long late-layer tensor is retained.
        return prompt_capture - capacity if prompt_capture - frontier >= P6_FINAL_TAIL_THRESHOLD else frontier

    @property
    def context_tokens(self):
        return context_envelope(self.checkpoint)

    @staticmethod
    def validate_ordinary(raw):
        from .ordinary_admission import convert_ordinary
        converted, _, _ = convert_ordinary(raw)
        return converted

    def _enqueue(self, prepared, tokenizer, request_id, logical_session=None, body=None, application_id=None):
        if self.fatal_error:
            raise RuntimeError(self.fatal_error)
        self.load()
        if self.scheduler is None:
            self.scheduler = ProductionScheduler(self)
        from .generation_policy import policy_for
        policy = policy_for(prepared)
        request = Request(request_id=request_id, prompt=list(prepared.token_ids),
                          sampling_params=policy.sampling_params(self.request_max_tokens(prepared)))
        request.prepared, request.recipe_tokenizer = prepared, tokenizer
        request.native_started = False
        request.image_identities = () if prepared.multimodal is None else tuple(prepared.multimodal.identities())
        # Prior-turn images require retained executable state, never replay.
        origins = prepared.image_is_historical
        if origins is None:
            if prepared.protocol == 'messages' and request.image_identities:
                raise ValueError('Messages image source origin unavailable')
            messages = prepared.conversation_request.conversation.messages
            historical = sum(len(m.image_sources) for m in messages[:-1])
            origins = tuple(i < historical for i in range(len(request.image_identities)))
        request.required_image_frontier = max(
            (s['start'] + s['length'] for s, historical in
             zip(request.image_identities, origins, strict=True) if historical), default=0)
        request.execution = QualificationSession(request_id)
        request.logical_session = logical_session
        request.session_pair_retained = False
        if logical_session is not None:
            request.session_body, request.application_id = body, application_id
            request.execution.reconstruction_body = body
            request.execution.reconstruction_tokenizer = tokenizer
        request.prompt_checkpoint, request.delivery_cursor = None, 0
        request.trace = dict(response_id='chatcmpl-'+request_id,
                             t0=getattr(prepared, 'arrival_t0', perf_counter()), generated=0,
                             decode_s=0., first_canonical_s=None, canonical_emitted=0)
        request.trace.update(getattr(prepared, 'phase_timings', {}))
        request.trace['generation_policy'] = policy.to_json()
        request.trace['diagnostic_id'] = getattr(prepared, 'diagnostic_id', None)
        projection = getattr(self, 'telemetry', None)
        if projection is not None:
            projection.correlate(getattr(prepared, 'diagnostic_id', None), request_id)
        request.trace['scheduler_request_id'] = request_id
        request.trace['failure_stage'] = 'admission'
        self.scheduler.add_request(request)
        # Projection only: logical requests wait on the existing Scheduler lane.
        phase(self, request.trace, 'QUEUED')

    async def _pump(self):
        self._cancel_wired_hold_timer()
        try:
            while True:
                result = await self._call(self.scheduler.step)
                for output in result.outputs:
                    queue = self._deliveries.get(output.request_id)
                    if queue is not None:
                        queue.put_nowait(output)
                    if output.finished:
                        for rec in self.sessions.values():
                            if rec.active_request_id == output.request_id:
                                rec.active_request_id = None
                                rec.touched_at = monotonic()
                        event = self._settled.get(output.request_id)
                        if event is not None:
                            event.set()
                        if hasattr(output, 'serving_trace'):
                            self.serving_traces.append(output.serving_trace)
                if not self.scheduler.requests:
                    if getattr(self.scheduler, '_pending_cache_clear', False):
                        # Yield once so awaiting SSE coroutines flush [DONE] /
                        # message_stop before freeing Metal cache buffers on idle.
                        await asyncio.sleep(0)
                        await self._call(self.scheduler.flush_deferred_cache_clear)
                    self._schedule_wired_hold_timer()
                    break
                await asyncio.sleep(0)
        finally:
            self._pump_task = None

    async def _cancel(self, request_id):
        if self.scheduler is not None:
            # _call waits for any in-flight mutation before queuing the abort.
            with CancelScope(shield=True):
                await self._call(self.scheduler.abort_request, request_id)
                if self._pump_task is None and self.scheduler.requests:
                    self._pump_task = asyncio.create_task(self._pump())
                event = self._settled.get(request_id)
                if event is not None and request_id in self.scheduler.requests:
                    await event.wait()
        self._deliveries.pop(request_id, None)
        self._settled.pop(request_id, None)

    async def ordinary_response(self, prepared, *, tokenizer, http_request=None,
                                request_id=None, logical_session=None, body=None, application_id=None):
        from .server import InferenceStreamingResponse, sse_frame
        if prepared.protocol not in ('chat_completions', 'messages'):
            raise ValueError('ordinary MTP supports Chat Completions and Messages only')
        if logical_session is not None and prepared.protocol != 'chat_completions':
            raise ValueError('production sessions support Chat Completions only')
        if prepared.image_sources and prepared.multimodal is None:
            raise ValueError('image input was not prepared')
        if getattr(prepared, 'multimodal', None) is not None and any(
                s.start + s.length > len(prepared.token_ids)-2 for s in prepared.multimodal.spans):
            raise ValueError('Vision requires two terminal text tokens for paired P5 handoff')
        limit = self.request_max_tokens(prepared)
        envelope = (context_envelope(self.checkpoint, multimodal=True, ordinary=True)
                    if getattr(prepared, 'multimodal', None) is not None else self.context_tokens)
        validate_ordinary_capacity(len(prepared.token_ids), limit, envelope)
        if len(prepared.token_ids) < 3:
            raise ValueError('encoded prompt must contain at least 3 tokens')
        rid = request_id or uuid4().hex
        queue = self._deliveries[rid] = asyncio.Queue()
        self._settled[rid] = asyncio.Event()
        try:
            with CancelScope(shield=True):
                if logical_session is None:
                    await self._call(self._enqueue, prepared, tokenizer, rid)
                else:
                    await self._call(self._enqueue, prepared, tokenizer, rid, logical_session, body, application_id)
        except BaseException as exc:
            failure(self, dict(diagnostic_id=getattr(prepared, 'diagnostic_id', None),
                               failure_stage='admission'), exc, scheduler_id=rid)
            try:
                await self._cancel(rid)
            except BaseException as cleanup:
                failure(self, dict(diagnostic_id=getattr(prepared, 'diagnostic_id', None),
                                   failure_stage='cleanup'), cleanup, scheduler_id=rid, secondary=True)
            raise
        if self._pump_task is None:
            self._pump_task = asyncio.create_task(self._pump())
        completed = False
        # JSON responses do not have StreamingResponse's receive/close loop.
        # Use Starlette's request-scoped disconnect probe for both transports;
        # either the probe or streaming iterator cleanup settles the SAME ID.
        watcher_stopped = False
        async def watch_disconnect():
            while not watcher_stopped and rid in self._deliveries:
                if await http_request.is_disconnected():
                    await self._cancel(rid)
                    return
                await asyncio.sleep(0.05)
        watcher = asyncio.create_task(watch_disconnect()) if http_request is not None else None
        async def stop_watcher():
            nonlocal watcher_stopped
            # Request.is_disconnected uses a cancelling AnyIO scope and can
            # swallow task.cancel(). A stop predicate prevents cleanup from
            # waiting forever on a probe whose cancellation was consumed.
            watcher_stopped = True
            if watcher is not None:
                watcher.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(watcher, return_exceptions=True)
        async def cleanup_delivery(primary):
            try:
                if not completed:
                    await self._cancel(rid)
                await stop_watcher()
                self._deliveries.pop(rid, None)
                self._settled.pop(rid, None)
            except BaseException as exc:
                failure(self, dict(diagnostic_id=getattr(prepared, 'diagnostic_id', None),
                                   failure_stage='cleanup'), exc, scheduler_id=rid,
                        secondary=primary is not None, fatal=bool(self.fatal_error))
                if primary is None:
                    raise
        async def chunks():
            nonlocal completed
            # Native stepping runs on the shielded worker. Time only HTTP silence,
            # not queue activity: withheld tool suffixes produce empty outputs.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + SSE_HEARTBEAT_INTERVAL
            try:
                while True:
                    try:
                        async with asyncio.timeout_at(deadline):
                            output = await queue.get()
                    except TimeoutError:
                        yield ': keepalive\n\n'
                        deadline = loop.time() + SSE_HEARTBEAT_INTERVAL
                        continue
                    if output.error:
                        if output.error_code:
                            # A deterministic refusal is not a broken stream: one
                            # machine-readable error event replaces the success
                            # terminator, and nothing is retried or replayed here.
                            from .server import capacity_stream_frames
                            completed = True
                            for frame in capacity_stream_frames(prepared.protocol, output):
                                yield frame
                            break
                        completed = output.finished
                        raise RuntimeError(output.error)
                    event_names = getattr(output, 'recipe_event_names', None)
                    for idx, event in enumerate(output.recipe_events):
                        if prepared.protocol == 'messages':
                            name = (event_names[idx]
                                    if (event_names is not None and idx < len(event_names))
                                    else None)
                            if name is None:
                                import json
                                name = json.loads(event)['type']  # Native serialized event, unchanged.
                        else:
                            name = None
                        yield sse_frame(name, event)
                        deadline = loop.time() + SSE_HEARTBEAT_INTERVAL
                    if output.finished:
                        completed = True
                        from deepseek_recipe import ChatCompletionResponse, MessagesResponse
                        response_type = MessagesResponse if prepared.protocol == 'messages' else ChatCompletionResponse
                        done = response_type.sse_done_data()
                        if done is not None:
                            yield sse_frame(None, done)
                        break
            except Exception as exc:
                failure(self, dict(diagnostic_id=getattr(prepared, 'diagnostic_id', None),
                                   failure_stage='delivery'), exc, scheduler_id=rid,
                        fatal=bool(self.fatal_error))
                raise
            finally:
                import sys
                await cleanup_delivery(sys.exception())
        if prepared.stream:
            backend = self
            class OwnedResponse(InferenceStreamingResponse):
                async def __call__(self, scope, receive, send):
                    try:
                        await super().__call__(scope, receive, send)
                    finally:
                        import sys
                        await cleanup_delivery(sys.exception())
            return OwnedResponse(chunks(), media_type='text/event-stream', headers={
                'X-DS41F-Request-ID': rid, 'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})
        try:
            while True:
                output = await queue.get()
                if output.finished:
                    completed = True
                    if output.error:
                        if output.error_code:
                            # 4xx, not 503: the identical input can never execute.
                            from .server import (RequestError, capacity_error_details,
                                                 capacity_error_message)
                            raise RequestError(capacity_error_message(output), 400,
                                output.error_code,
                                capacity_error_details(output.error_code, output.error_metadata))
                        raise RuntimeError(output.error)
                    return JSONResponse(output.recipe_response)
        except Exception as exc:
            failure(self, dict(diagnostic_id=getattr(prepared, 'diagnostic_id', None),
                               failure_stage='delivery'), exc, scheduler_id=rid,
                    fatal=bool(self.fatal_error))
            raise
        finally:
            import sys
            await cleanup_delivery(sys.exception())

    def start_idle_retirement(self):
        if self._retirement_task is None:
            self._retirement_task = asyncio.create_task(self._retire_idle())

    async def _retire_idle(self):
        while True:
            await asyncio.sleep(30)
            await self.retire_idle_sessions()
            if getattr(self, '_idle_wired_hold', None) is not None:
                await self._call(self.tick_idle_wired_hold)

    async def retire_idle_sessions(self):
        for sid in self.production_sessions.expired():
            if sid not in self.production_sessions.expired():
                continue  # A heartbeat may have arrived while another pin released.
            # Expiry observes logical inactivity only. Never cancel active/queued
            # work or evict a pin while it owns a canonical settlement.
            try:
                await self.close_stateful_session(sid)
            except (KeyError, RuntimeError):
                pass

    async def create_stateful_session(self, *, session_id=None):
        await self.retire_idle_sessions()
        return self.production_sessions.create(session_id)

    def get_stateful_session(self, session_id):
        return self.production_sessions.get(session_id)

    async def close_stateful_session(self, session_id):
        rec = self.get_stateful_session(session_id)
        if rec.busy:
            raise RuntimeError('session has an active request; cancel/reconcile before close')
        # Reserve close against admission while releasing the sole Scheduler pin.
        rec.closing = True
        try:
            with CancelScope(shield=True):
                if self.scheduler is not None:
                    await self._call(self.scheduler.release_session, session_id)
                rec.closed = True
                result = rec.to_json()
                result['active_request_id'] = None
                del self.sessions[session_id]
                return result
        finally:
            rec.closing = False

    async def production_session_response(self, session_id, prepared, *, tokenizer, body,
                                          expected_count, application_id, http_request=None):
        import json
        if prepared.protocol != 'chat_completions':
            raise ValueError('production sessions support Chat Completions only')
        if not prepared.stream:
            raise ValueError('production session Chat Completions requires streaming; no legacy turn path')
        payload = json.loads(body)
        rid = uuid4().hex
        rec = self.production_sessions.reserve(session_id, prepared, payload,
                                               expected_count, application_id, rid)
        try:
            return await self.ordinary_response(prepared, tokenizer=tokenizer, http_request=http_request,
                request_id=rid, logical_session=rec, body=payload, application_id=application_id)
        except BaseException as exc:
            if self.scheduler is not None and rid in self.scheduler.requests:
                # Failed transport cleanup is NOT proof of non-admission. Leave
                # the active identity fenced until Scheduler proves retirement.
                rec.publication = dict(rec.publication, state='unrecoverable', last_error=str(exc))
            else:
                self.production_sessions.unstarted(rec, rid, exc)
            raise

    async def cancel_stateful_stream(self, session_id, request_id):
        rec = self.get_stateful_session(session_id)
        if rec.active_request_id != request_id:
            if (rec.publication['last_turn'] or {}).get('request_id') == request_id:
                return dict(request_id=request_id, completed=True, cancelled=False)
            raise RuntimeError('active request identity mismatch')
        await self._cancel(request_id)
        return dict(request_id=request_id, state=rec.to_json()['state'])

    async def qualification_response(self, *args, **kwargs):
        raise RuntimeError('qualification execution is not a production capability')

    async def run_stateful_chat_turn(self, *args, **kwargs):
        raise RuntimeError('legacy stateful execution is not a production capability')

    async def open_stateful_stream(self, *args, **kwargs):
        raise RuntimeError('standard-OFF execution is not a production capability')

    async def shutdown_serving(self):
        self._cancel_wired_hold_timer()
        if self._retirement_task is not None:
            self._retirement_task.cancel()
            await asyncio.gather(self._retirement_task, return_exceptions=True)
            self._retirement_task = None
        with CancelScope(shield=True):
            for rid in list(self._deliveries):
                await self._cancel(rid)
            for sid in list(self.sessions):
                await self.close_stateful_session(sid)
            if self.scheduler is not None:
                await self._call(self.scheduler.close_serving)
                self.scheduler = None
            if getattr(self, '_idle_wired_hold', None) is not None:
                await self._call(self._shutdown_idle_wired_hold)
        self.close()
