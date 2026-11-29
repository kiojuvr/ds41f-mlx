/**
 * [L] Content-free attempt recorder.
 *
 * Log unit: one `ctx.llm.stream` call, not one HTTP request (the transport may
 * upload Files or retry a stale Files id inside one call). Coordinates come
 * from `agent/request` and are confirmed only by the durable
 * `assistant/attempt` or `assistant/message` at the same turn/step; a stream
 * with no such event is finalized with `turn`/`step` `"unknown"`.
 *
 * Matching is ordered and single-use per session, mirroring the P1 regression:
 * one `agent/request` consumes one loop stream; the following durable
 * assistant event binds to the earliest open attempt; `llm/retry` binds to the
 * failed attempt it follows; `llm/retry-started` binds to the retry attempt it
 * precedes. A failure that never produced a stream (for example an `admit`
 * refusal) becomes a `kind: "failure"` record at the step boundary.
 */
import { failureClass, projectCall, projectFailure, projectUsage } from './projection.js'

const UNKNOWN = 'unknown'
const FINALIZE_TIMEOUT_MS = 30_000
const MAX_SESSIONS = 256

/** Normalize one finish reason to the log's outcome vocabulary. */
function finishOutcome(reason) {
  switch (reason?.kind) {
    case 'error': return 'error'
    case 'aborted': return 'aborted'
    default: return 'ok'
  }
}

export class CallRecorder {
  /**
   * @param {object} options
   * @param {string} options.route - provider route this recorder owns.
   * @param {object} options.probe - ProbeCache.
   * @param {object} options.log - AttemptLog.
   * @param {number} options.defaultMaxTokens - configured output default.
   * @param {(options: object) => boolean} options.isAgentLoopRequest - host predicate.
   * @param {() => number} [options.now] - clock seam.
   * @param {(error: unknown, where: string) => void} [options.onError] - contained diagnostics.
   */
  constructor({
    route, probe, log, defaultMaxTokens, isAgentLoopRequest,
    estimate = null, visionRecord = false,
    now = () => Date.now(), onError = () => {},
  }) {
    this.route = route
    this.probe = probe
    this.log = log
    this.defaultMaxTokens = defaultMaxTokens
    this.isAgentLoopRequest = isAgentLoopRequest
    this.estimate = estimate
    this.visionRecord = visionRecord
    this.now = now
    this.onError = onError
    this.sessions = new Map()
    this.disposed = false
  }

  stateFor(sessionId) {
    const key = sessionId ?? '__no-session__'
    let state = this.sessions.get(key)
    if (state === undefined) {
      state = {
        key,
        sessionId,
        seq: 0,
        attempts: [],
        pending: null,
        retryStarted: null,
        lastRequestShapeDigest: null,
        lastActivity: this.now(),
      }
      this.sessions.set(key, state)
      this.pruneSessions()
    }
    state.lastActivity = this.now()
    return state
  }

  pruneSessions() {
    if (this.sessions.size <= MAX_SESSIONS) return
    const closed = [...this.sessions.values()]
      .filter(state => state.attempts.length === 0
        && state.pending === null
        && state.retryStarted === null)
      .sort((left, right) => left.lastActivity - right.lastActivity)
    for (const state of closed) {
      if (this.sessions.size <= MAX_SESSIONS) break
      this.sessions.delete(state.key)
    }
  }

  /** Snapshot facts recorded beside one call; the full probe object is not retained. */
  probeFacts() {
    const snapshot = this.probe.current()
    if (snapshot === null) return null
    return Object.freeze({
      status: snapshot.status ?? null,
      modelReady: snapshot.modelReady ?? null,
      contextLength: snapshot.contextLength ?? null,
      patchBudget: snapshot.patchBudget ?? null,
    })
  }

  createAttempt(state, { turn, step, provider, model, loop }) {
    const attempt = {
      state,
      seq: ++state.seq,
      sessionId: state.sessionId,
      turn: Number.isInteger(turn) ? turn : null,
      step: Number.isInteger(step) ? step : null,
      provider: provider ?? this.route,
      model: model ?? null,
      loop,
      isRetry: false,
      retryId: null,
      retryScheduled: false,
      stream: null,
      exited: false,
      assistant: null,
      coordinateMismatch: false,
      outcome: null,
      failure: null,
      usage: null,
      durationMs: null,
      handBuilt: !loop,
      projection: null,
      probe: null,
      requestShapeChanged: null,
      estimator: null,
      finalized: false,
      finalizeReason: null,
      timer: null,
      startedAt: null,
    }
    if (state.retryStarted !== null
      && state.retryStarted.turn === attempt.turn
      && state.retryStarted.step === attempt.step) {
      attempt.isRetry = true
      attempt.retryId = state.retryStarted.retryId
      state.retryStarted = null
    }
    return attempt
  }

  /**
   * `agent/request` waterfall listener body. It records the attempt and never
   * changes the proposed config.
   * @returns {boolean} whether the payload belonged to this route.
   */
  agentRequest(payload) {
    if (this.disposed) return false
    try {
      const agent = payload?.agent
      if (agent === undefined || agent === null) return false
      let selection
      try {
        selection = agent.model?.current?.()
      } catch {
        selection = undefined
      }
      const provider = selection?.provider ?? agent.options?.provider
      if (provider !== this.route) return false
      const sessionId = agent.session?.id
      if (sessionId === undefined || sessionId === null) return false
      const state = this.stateFor(String(sessionId))
      const model = selection?.model ?? agent.options?.model
      const attempt = this.createAttempt(state, {
        turn: payload.turn,
        step: payload.step,
        provider,
        model,
        loop: true,
      })
      state.attempts.push(attempt)
      // One pending attempt per session: the agent loop is serial per session.
      state.pending = attempt
      return true
    } catch (error) {
      this.onError(error, 'agent/request')
      return false
    }
  }

  /** `llm/retry-started` body: the next attempt inherits this retry identity. */
  retryStarted(data) {
    const sessionId = data?.sessionId
    if (sessionId === undefined || sessionId === null) return
    const state = this.sessions.get(String(sessionId))
    if (state === undefined) return
    const started = {
      turn: Number.isInteger(data.turn) ? data.turn : null,
      step: Number.isInteger(data.step) ? data.step : null,
      retryId: typeof data.retryId === 'string' ? data.retryId : null,
    }
    state.retryStarted = started
    if (state.pending !== null
      && state.pending.turn === started.turn
      && state.pending.step === started.step
      && !state.pending.isRetry) {
      state.pending.isRetry = true
      state.pending.retryId = started.retryId
      state.retryStarted = null
    }
  }

  /** Find the attempt a durable `assistant/*` event confirms. */
  openAssistantAttempt(state) {
    return state.attempts.find(attempt => !attempt.finalized
      && attempt.stream !== null
      && attempt.exited === true
      && attempt.assistant === null)
  }

  assistantEvent(sessionId, type, data) {
    const state = this.sessions.get(sessionId)
    if (state === undefined) return
    const attempt = this.openAssistantAttempt(state)
    if (attempt === undefined) return
    const turn = Number.isInteger(data?.turn) ? data.turn : null
    const step = Number.isInteger(data?.step) ? data.step : null
    attempt.assistant = { type, turn, step }
    if (attempt.turn === null || attempt.step === null) {
      attempt.coordinateMismatch = true
    } else if (attempt.turn !== turn || attempt.step !== step) {
      attempt.coordinateMismatch = true
    }
    if (type === 'assistant/message') this.finalize(attempt, 'assistant')
  }

  retryEvent(sessionId, data) {
    const state = this.sessions.get(sessionId)
    if (state === undefined) return
    if (typeof data?.provider === 'string' && data.provider !== this.route) return
    const turn = Number.isInteger(data?.turn) ? data.turn : null
    const step = Number.isInteger(data?.step) ? data.step : null
    const candidates = state.attempts.filter(attempt => !attempt.finalized
      && attempt.assistant?.type === 'assistant/attempt'
      && attempt.retryScheduled === false)
    const attempt = [...candidates].reverse().find(candidate => (turn === null || candidate.turn === turn)
      && (step === null || candidate.step === step)) ?? candidates.at(-1)
    if (attempt === undefined) return
    attempt.retryScheduled = true
    attempt.retryId = typeof data?.retryId === 'string' ? data.retryId : attempt.retryId
    this.finalize(attempt, 'retry')
  }

  /** `session/event` listener for one session this recorder already knows. */
  sessionEvent(session, event) {
    if (this.disposed) return
    try {
      const sessionId = String(session?.id)
      const state = this.sessions.get(sessionId)
      if (state === undefined) return
      state.lastActivity = this.now()
      const data = event?.data ?? {}
      switch (event?.type) {
        case 'assistant/attempt':
        case 'assistant/message':
          this.assistantEvent(sessionId, event.type, data)
          break
        case 'llm/retry':
          this.retryEvent(sessionId, data)
          break
        case 'llm/retry-started':
          this.retryStarted({ ...data, sessionId })
          break
        case 'step/end':
          this.boundary(state, { kind: 'step' })
          break
        case 'turn/end':
          this.boundary(state, { kind: 'turn', reason: data.reason })
          break
        default:
          break
      }
    } catch (error) {
      this.onError(error, 'session/event')
    }
  }

  /** Finalize what a step/turn boundary makes decidable, and record pre-stream failures. */
  boundary(state, { kind, reason }) {
    for (const attempt of [...state.attempts]) {
      if (attempt.finalized) continue
      if (attempt.stream !== null) {
        if (attempt.assistant === null) {
          this.finalize(attempt, 'boundary')
        } else if (attempt.assistant.type === 'assistant/attempt' && !attempt.retryScheduled) {
          this.finalize(attempt, 'boundary')
        }
      } else if (kind === 'turn' && attempt === state.pending) {
        if (reason?.kind === 'error') {
          this.writeFailureRecord(state, attempt, reason.error)
        }
      }
    }
    // A step boundary can precede turn/end for a failure raised before the
    // stream (prepareCall/admit): keep the pending attempt until the turn
    // boundary decides it. Only the turn boundary clears coordination state.
    if (kind === 'turn') {
      state.pending = null
      state.retryStarted = null
    }
  }

  /** One attempt that failed before any stream could start (e.g. admit refusal). */
  writeFailureRecord(state, attempt, error) {
    const code = typeof error?.code === 'string' ? error.code : 'UNKNOWN'
    this.log.append({
      ts: new Date(this.now()).toISOString(),
      seq: attempt.seq,
      kind: 'failure',
      sessionId: state.sessionId,
      loop: true,
      purpose: null,
      turn: attempt.turn ?? UNKNOWN,
      step: attempt.step ?? UNKNOWN,
      coordinates: 'attempt',
      provider: attempt.provider,
      model: attempt.model,
      effort: null,
      maxTokens: null,
      effectiveMaxTokens: null,
      msgCount: 0,
      imageCount: 0,
      imageBytes: 0,
      digest: null,
      outcome: 'error',
      durationMs: 0,
      usage: null,
      failure: {
        code,
        status: Number.isInteger(error?.status) ? error.status : null,
        requestId: null,
        class: failureClass({ code, status: error?.status }),
      },
      retry: UNKNOWN,
      probe: this.probeFacts(),
      finalizeReason: 'boundary',
    })
    attempt.finalized = true
    attempt.finalizeReason = 'failure-before-stream'
    this.removeAttempt(attempt)
  }

  /** One `ctx.llm.stream` call, observed without changing its chunks. */
  stream(options, next) {
    if (this.disposed || options?.provider !== this.route) return next()
    let attempt = null
    try {
      attempt = this.enterStream(options)
    } catch (error) {
      this.onError(error, 'llm/stream')
    }
    if (attempt === null) return next()
    const self = this
    return (async function* observed() {
      let iterator = null
      let outcome = null
      let failure = null
      let usage = null
      const startedAt = self.now()
      try {
        iterator = next()[Symbol.asyncIterator]()
        while (true) {
          const nextChunk = await iterator.next()
          if (nextChunk.done === true) break
          const chunk = nextChunk.value
          if (chunk?.type === 'usage') usage = chunk.usage
          if (chunk?.type === 'finish') {
            outcome = finishOutcome(chunk.reason)
            failure = chunk.reason?.kind === 'error' || chunk.reason?.kind === 'aborted'
              ? chunk.reason.failure ?? null
              : null
          }
          yield chunk
        }
        if (outcome === null) outcome = 'aborted'
      } catch (error) {
        if (outcome === null) {
          outcome = 'throw'
          failure = {
            code: typeof error?.code === 'string' ? error.code : 'UNKNOWN',
            message: typeof error?.message === 'string' ? error.message : undefined,
            ...error?.failure === undefined ? {} : error.failure,
          }
        }
        throw error
      } finally {
        try {
          await iterator?.return?.()
        } catch {
          // Cancellation of an already-settled iterator is not a request result.
        }
        self.finishStream(attempt, {
          outcome: outcome ?? 'aborted',
          failure,
          usage,
          durationMs: self.now() - startedAt,
        })
      }
    })()
  }

  enterStream(options) {
    const sessionId = options.sessionId === undefined ? null : String(options.sessionId)
    const loop = (() => {
      try {
        return this.isAgentLoopRequest(options) === true
      } catch {
        return false
      }
    })()
    const state = this.stateFor(sessionId)
    let attempt
    if (loop && state.pending !== null) {
      attempt = state.pending
      state.pending = null
      attempt.provider = String(options.provider)
      attempt.model = String(options.model)
    } else {
      attempt = this.createAttempt(state, {
        turn: null,
        step: null,
        provider: options.provider,
        model: options.model,
        loop,
      })
      state.attempts.push(attempt)
    }
    attempt.startedAt = this.now()
    attempt.projection = projectCall(options, {
      defaultMaxTokens: this.defaultMaxTokens,
      probe: this.probe.current(),
      loop,
    })
    attempt.probe = this.probeFacts()
    if (loop && attempt.projection.purpose === null) {
      // This is a structural request-shape comparison, not a cache or
      // prefix-content prediction: two different system prompts of the same
      // length share a shape, while appended history changes it.
      const previous = state.lastRequestShapeDigest
      attempt.requestShapeChanged = previous !== null && previous !== attempt.projection.digest
      state.lastRequestShapeDigest = attempt.projection.digest
      if (this.estimate !== null) {
        try {
          attempt.estimator = this.estimate(options)
        } catch (error) {
          // G never affects the request; an estimator failure is recorded as
          // incomplete arithmetic and the call proceeds unchanged.
          attempt.estimator = Object.freeze({ error: 'estimate-failed' })
          this.onError(error, 'estimate')
        }
      }
    }
    return attempt
  }

  finishStream(attempt, { outcome, failure, usage, durationMs }) {
    if (attempt.finalized) return
    attempt.stream = true
    attempt.exited = true
    attempt.outcome = outcome
    attempt.failure = failure
    attempt.usage = usage
    attempt.durationMs = durationMs
    if (attempt.handBuilt) {
      this.finalize(attempt, 'non-loop')
      return
    }
    if (attempt.assistant !== null) {
      this.finalize(attempt, 'assistant')
      return
    }
    attempt.timer = setTimeout(() => {
      try {
        this.finalize(attempt, 'timeout')
      } catch (error) {
        this.onError(error, 'timeout')
      }
    }, FINALIZE_TIMEOUT_MS)
    attempt.timer.unref?.()
  }

  callRecord(attempt, reason) {
    const projection = attempt.projection
    const confirmed = attempt.assistant !== null
      && attempt.turn !== null
      && attempt.step !== null
      && attempt.assistant.turn === attempt.turn
      && attempt.assistant.step === attempt.step
      && attempt.coordinateMismatch === false
    let retry
    if (!projection.loop) {
      retry = UNKNOWN
    } else if (reason === 'retry') {
      retry = { scheduled: true, started: attempt.isRetry, retryId: attempt.retryId }
    } else if ((reason === 'assistant' || reason === 'boundary') && attempt.assistant !== null) {
      // A durable assistant event plus a step/turn boundary means the retry
      // decision is already settled. Without that event nothing is inferred.
      retry = {
        scheduled: false,
        started: attempt.isRetry,
        retryId: attempt.isRetry ? attempt.retryId : null,
      }
    } else {
      retry = UNKNOWN
    }
    return {
      ts: new Date(this.now()).toISOString(),
      seq: attempt.seq,
      kind: 'call',
      sessionId: projection.sessionId,
      loop: projection.loop,
      purpose: projection.purpose,
      turn: confirmed ? attempt.turn : UNKNOWN,
      step: confirmed ? attempt.step : UNKNOWN,
      ...attempt.coordinateMismatch ? { coordinateMismatch: true } : {},
      provider: projection.provider,
      model: projection.model,
      effort: projection.effort,
      maxTokens: projection.maxTokens,
      effectiveMaxTokens: projection.effectiveMaxTokens,
      msgCount: projection.msgCount,
      imageCount: projection.imageCount,
      imageBytes: projection.imageBytes,
      digest: projection.digest,
      outcome: attempt.outcome,
      durationMs: attempt.durationMs,
      usage: projectUsage(attempt.usage),
      failure: projectFailure(attempt.failure),
      ...projection.loop && projection.purpose === null
        ? { requestShapeChanged: attempt.requestShapeChanged === true }
        : {},
      ...this.visionRecord ? { estimator: attempt.estimator ?? null } : {},
      retry,
      probe: projection.probe,
      finalizeReason: reason,
    }
  }

  finalize(attempt, reason) {
    if (attempt.finalized) return
    attempt.finalized = true
    attempt.finalizeReason = reason
    if (attempt.timer !== null) {
      clearTimeout(attempt.timer)
      attempt.timer = null
    }
    if (attempt.projection !== null) this.log.append(this.callRecord(attempt, reason))
    this.removeAttempt(attempt)
  }

  /** Drop a confirmed attempt. Only open attempts and the next sequence remain. */
  removeAttempt(attempt) {
    const state = attempt.state
    if (state === undefined) return
    const index = state.attempts.indexOf(attempt)
    if (index >= 0) state.attempts.splice(index, 1)
  }

  /** Flush what is known when the plugin unloads. */
  dispose() {
    if (this.disposed) return
    for (const state of this.sessions.values()) {
      for (const attempt of [...state.attempts]) {
        if (!attempt.finalized) this.finalize(attempt, 'dispose')
      }
      state.attempts = []
      state.pending = null
      state.retryStarted = null
    }
    this.disposed = true
  }
}
