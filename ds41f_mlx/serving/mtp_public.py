"""Public projection and ingress around the qualified guarded singleton.

No alternate cache/parser/lifecycle owner. Ordinary serving trusts a private LAN;
the singleton profile retains its literal loopback authority.
"""
import asyncio
import json
import re
from uuid import uuid4

from fastapi.responses import JSONResponse
from ds41f_mlx.mtp_profile import PROFILE, LIMITS, certificate_projection, sequence
from .internal_mtp import InternalMTPQualificationBackend


def public_record(rec):
    raw = rec.to_json()
    keys = ('id','state','request_count','canonical_frontier','outcome_state',
            'request_fence','next_sequence')
    return {**{k:raw[k] for k in keys}, 'profile':PROFILE,
            'certificate':certificate_projection(rec.certificate, rec.reconstruction_body,
                rec.last_turn.get('response') if rec.last_turn else None)}


class ProfileConflict(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class LocalMTPBackend(InternalMTPQualificationBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from deepseek_recipe import ConversionOptions
        self.conversion_options = ConversionOptions(default_thinking_mode=False)

    def _finalize_application_certificate(self, rec, trace):
        from ds41f_mlx.mtp_profile import validate_completed_calls
        try:
            choices = trace['response'].get('choices', [])
            if len(choices) != 1:
                raise ValueError('one choice required')
            validate_completed_calls(choices[0]['message'])
            rec.certificate['profile_supported'] = True
        except ValueError:
            # A schema-unsupported completed native output is a negative profile
            # outcome, not permission to execute or repair it. Core finally owns
            # retirement exactly as for other unrepresentable settlements.
            rec.unrecoverable = rec.poisoned = True
            rec.certificate.update(representable=False, executable_tools=False,
                                   profile_supported=False)
            trace['certificate'] = rec.certificate

    async def qualification_response(self, session_id, request, *, tokenizer, body=None, sequence=None, outcome_projection=False):
        if sequence is None:
            raise ValueError('mandatory request sequence missing')
        rec = self.get_stateful_session(session_id)
        def identity_error(exc):
            code = {'request sequence body mismatch':'request_body_mismatch',
                    'expired or out-of-order request sequence':
                        ('request_expired' if sequence <= rec.consumed_sequence else 'request_sequence_gap')}.get(str(exc))
            if code or 'canonical prefix' in str(exc):
                raise ProfileConflict(code or 'canonical_prefix_mismatch') from exc
            raise exc
        from .request_fence import observe_retry
        try:
            observe_retry(rec, sequence, body)
        except ValueError as exc:
            identity_error(exc)
        except RuntimeError as exc:
            raise ProfileConflict('request_active') from exc
        if rec.reconstruction_body is not None and (rec.fence is None or sequence != rec.fence['sequence']):
            current = json.loads(body)
            previous = rec.reconstruction_body
            if current.get('tools') != previous.get('tools') or current.get('reasoning_effort', 'none') != previous.get('reasoning_effort', 'none'):
                raise ProfileConflict('retained_envelope_changed')
            if rec.certificate and rec.certificate['representable']:
                prefix = previous['messages'] + [rec.last_turn['response']['choices'][0]['message']]
                if current['messages'][:len(prefix)] != prefix:
                    raise ProfileConflict('certified_history_changed')
        try:
            response = await super().qualification_response(session_id, request,
                tokenizer=tokenizer, body=body, sequence=sequence, outcome_projection=outcome_projection)
        except ValueError as exc:
            identity_error(exc)
        if isinstance(response, JSONResponse):
            value = json.loads(response.body)
            if 'outcome_state' in value:
                rec = self.get_stateful_session(session_id)
                value['certificate'] = certificate_projection(value['certificate'],
                    rec.reconstruction_body, value.get('response'))
                value['profile'] = PROFILE
                value['body_sha256'] = rec.fence['body_sha256']
                # Worker-certified metrics are immutable too: socket elapsed
                # time must not make two observations of one outcome conflict.
                value['metrics'] = value.get('metrics', {})
                return JSONResponse(value)
        return response


class LocalBoundary:
    """One bounded body/preparation slot; sends have finite stalls.

    Transport timeouts never revoke native ownership. Response finally blocks own
    shielded settlement. GET can observe busy while preparation/generation runs.
    """
    def __init__(self, app, *, authority, body_timeout=30, send_timeout=30, ordinary=False, telemetry=None,
                 production_sessions=False):
        self.app, self.authority = app, authority
        self.ordinary = ordinary
        self.production_sessions = production_sessions
        self.telemetry = telemetry
        self.body_timeout, self.send_timeout = body_timeout, send_timeout
        self.preparing = False
        self.preparation_lock = asyncio.Lock() if ordinary else None

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        if self.ordinary:
            # R1 correlation starts at ingress so even a request rejected by the
            # boundary carries the same id as its Projection failure record.
            scope.setdefault('ds41f.diagnostic_id', uuid4().hex)
        async def deny(status, code):
            rid = scope.get('ds41f.diagnostic_id')
            headers = {'X-Request-ID': rid} if isinstance(rid, str) and rid else None
            await JSONResponse({'error':{'code':code,'message':code}}, status_code=status, headers=headers)(scope, receive, send)
        headers = scope['headers']
        def values(key):
            return [v for k,v in headers if k.lower() == key]
        hosts = values(b'host')
        if self.ordinary:
            # Host names the client-facing interface, not the wildcard bind.
            # Keep one syntactically bounded authority; no literal-IP allowlist.
            valid_host = len(hosts) == 1 and re.fullmatch(
                rb'(?:[A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?', hosts[0])
        else:
            valid_host = hosts == [self.authority.encode()]
        if not valid_host or values(b'origin'):
            return await deny(400, 'local_authority_required')
        if values(b'upgrade'):
            return await deny(400, 'unsupported_capability')
        method, path = scope['method'], scope['path']
        sid = r'mtp_[0-9a-f]{32}_[0-9a-f]{32}'
        create = path == '/v1/sessions' and method == 'POST'
        chat = re.fullmatch(r'/v1/sessions/[^/]+/chat/completions', path) and method == 'POST'
        lifecycle = re.fullmatch(r'/v1/sessions/[^/]+', path) and path != '/v1/sessions/restore' and method in ('GET','DELETE')
        file_list = self.ordinary and method == 'GET' and path == '/v1/files'
        file_upload = self.ordinary and method == 'POST' and path == '/v1/files'
        file_delete = self.ordinary and method == 'DELETE' and re.fullmatch(r'/v1/files/[^/]+', path)
        supported = create or chat or lifecycle or (method == 'GET' and path in ('/health','/v1/models'))
        if self.ordinary:
            session_control = method == 'POST' and re.fullmatch(r'/v1/sessions/[^/]+/(budget|cancel)', path)
            supported = (file_list or file_upload or file_delete or (method == 'POST' and path in ('/v1/chat/completions', '/v1/messages')) or
                         (method == 'GET' and path in ('/health','/v1/models')) or
                         (self.production_sessions and (create or chat or lifecycle or session_control)))
        known = path in ('/v1/chat/completions','/v1/responses','/v1/messages','/v1/sessions/restore',
                         '/docs','/redoc','/openapi.json','/_ds41f/diagnostics') or re.fullmatch(r'/v1/sessions/[^/]+/(persist|responses|messages)', path)
        if not supported:
            return await deny(400 if known else 404, 'unsupported_capability' if known else 'not_found')
        # The Anthropic SDK's beta namespace marks Messages with ?beta=true. The
        # marker selects the SDK's routing, not Runtime input, so admit exactly
        # that form on the ordinary Messages endpoint and keep every other query
        # (and every other route) fail-closed.
        messages_beta = (self.ordinary and method == 'POST' and path == '/v1/messages'
                         and scope.get('query_string') == b'beta=true')
        if scope.get('query_string') and not file_list and not messages_beta:
            return await deny(400, 'unsupported_query')
        if values(b'content-encoding'):
            return await deny(400, 'json_uncompressed_required')
        if method == 'GET' and (values(b'transfer-encoding') or values(b'content-length') not in ([], [b'0'])):
            return await deny(400, 'get_body_unavailable')
        if file_upload:
            ct = values(b'content-type')
            if len(ct) != 1 or len(ct[0]) > 1024 or not ct[0].lower().startswith(b'multipart/form-data;'):
                return await deny(400, 'multipart_required')
        elif method == 'DELETE' and self.ordinary:
            # Ordinary DELETE carries no body (the ingress loop rejects one), so
            # the JSON Content-Type used to frame POST bodies is not required.
            pass
        elif method in ('POST','DELETE'):
            if values(b'content-type') != [b'application/json'] or values(b'content-encoding'):
                return await deny(400, 'json_uncompressed_required')
        if chat:
            if self.ordinary:
                if len(values(b'x-ds41f-expected-request-count')) != 1 or len(values(b'x-ds41f-application-request-id')) != 1:
                    return await deny(400, 'production_session_fences_required')
            else:
                try:
                    sequence(headers)
                except ValueError:
                    return await deny(400, 'invalid_request_sequence')
        owned = False
        def release_preparation():
            nonlocal owned
            if owned:
                self.preparing = owned = False
                if self.preparation_lock is not None:
                    self.preparation_lock.release()
        if self.ordinary:
            scope['ds41f.release_preparation'] = release_preparation
        from .capacity import ORDINARY_BODY_BYTES
        body_limit = ORDINARY_BODY_BYTES if self.ordinary else LIMITS['body_bytes']
        if file_upload:
            from .image_files import UPLOAD_BODY_BYTES
            body_limit = UPLOAD_BODY_BYTES
        if method in ('POST','DELETE'):
            cl = values(b'content-length')
            if len(cl) > 1 or (cl and not re.fullmatch(rb'[0-9]+', cl[0])):
                return await deny(400, 'invalid_content_length')
            if cl and int(cl[0]) > body_limit:
                return await deny(413, 'body_limit')
            if self.telemetry is not None and self.ordinary and (chat or path in ('/v1/chat/completions', '/v1/messages')):
                scope.setdefault('ds41f.diagnostic_id', uuid4().hex)
                self.telemetry.begin(scope['ds41f.diagnostic_id'])
                if self.preparation_lock.locked():
                    self.telemetry.phase(scope['ds41f.diagnostic_id'], 'QUEUED', queue_reason='http_preparation')
            if self.preparation_lock is not None:
                # Transport/tokenizer capacity lease only, released immediately
                # after recipe conversion. Executable requests queue exclusively
                # in Scheduler, never behind this HTTP preparation semaphore.
                # File uploads wait for the single slot instead of being
                # rejected while another request prepares: DSH 0.3 uploads up
                # to three images concurrently and turns any upload failure
                # into a whole-request inline fallback.
                try:
                    await asyncio.wait_for(self.preparation_lock.acquire(), self.body_timeout)
                except TimeoutError:
                    if self.telemetry is not None:
                        self.telemetry.finish(scope.get('ds41f.diagnostic_id'))
                    return await deny(503, 'upload_busy' if file_upload else 'preparation_busy')
            elif self.preparing:
                return await deny(409, 'preparation_busy')
            self.preparing = owned = True
        total = 0
        body_complete = False
        deadline = asyncio.get_running_loop().time() + self.body_timeout
        async def bounded_receive():
            nonlocal total, body_complete
            if body_complete:
                return await receive()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise IngressError(408, 'body_timeout')
            try:
                event = await asyncio.wait_for(receive(), remaining)
            except TimeoutError as exc:
                raise IngressError(408, 'body_timeout') from exc
            if event['type'] == 'http.request':
                total += len(event.get('body', b''))
                if total > body_limit:
                    raise IngressError(413, 'body_limit')
                body_complete = not event.get('more_body', False)
            return event
        started = False
        async def bounded_send(event):
            nonlocal owned, started
            if event['type'] == 'http.response.start':
                started = True
                status = event.get('status')
                rid = scope.get('ds41f.diagnostic_id')
                if self.ordinary and isinstance(rid, str) and rid and isinstance(status, int) and status >= 400:
                    headers = list(event.get('headers') or ())
                    if not any(name.lower() == b'x-request-id' for name, _ in headers):
                        headers.append((b'x-request-id', rid.encode()))
                        event = dict(event, headers=headers)
                release_preparation()
            try:
                await asyncio.wait_for(send(event), self.send_timeout)
            except Exception as exc:
                if self.telemetry is not None:
                    self.telemetry.failure(scope.get('ds41f.diagnostic_id'), exc, stage='delivery')
                raise
        try:
            # DELETE bodies are unsupported, but still read under the ingress bound.
            if method == 'DELETE':
                while True:
                    event = await bounded_receive()
                    if event['type'] == 'http.disconnect':
                        return
                    if event.get('body'):
                        raise IngressError(400, 'delete_body_unavailable')
                    if not event.get('more_body'):
                        break
                await self.app(scope, receive, bounded_send)
            else:
                await self.app(scope, bounded_receive if owned else receive, bounded_send)
        except IngressError as exc:
            if self.telemetry is not None:
                self.telemetry.failure(scope.get('ds41f.diagnostic_id'), exc, stage='admission')
            if not started:
                await deny(exc.status, exc.code)
            else:
                raise
        finally:
            release_preparation()
            if self.telemetry is not None:
                self.telemetry.finish(scope.get('ds41f.diagnostic_id'))


class IngressError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code
