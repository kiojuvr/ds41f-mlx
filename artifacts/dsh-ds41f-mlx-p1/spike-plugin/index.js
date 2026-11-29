/**
 * Disposable P1 spike for dsh-ds41f-mlx (post-review revision).
 *
 * Answers two questions with evidence:
 *   1. import resolution: can a profile-installed bundle reach the shipped
 *      DSH DeepSeek transport, and is the module instance the host's copy?
 *   2. observability: which durable/agent events bind one Harness
 *      `ctx.llm.stream` call to (turn, step) and to a retry decision?
 *
 * Review corrections applied:
 *   - every listener is restricted to session ids this fixture creates;
 *   - no failure message text is recorded, only code/status/request-id;
 *   - attempts are matched one-to-one in record order (no timestamp reuse);
 *   - the retry scenario runs a second normal turn after 500, 500, 200.
 *
 * It never records prompts, message text, tool output, headers, or image bytes.
 */
import { createRequire } from 'node:module'
import http from 'node:http'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID } from 'node:crypto'
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'

const EVIDENCE = '/Volumes/SDXC-512/ds41f-mlx/artifacts/dsh-ds41f-mlx-p1/evidence'
const ACCOUNTING = { maxTokens: 256, contextWindow: 100_000 }
const TURN_TIMEOUT_MS = 30_000

function nowIso() { return new Date().toISOString() }

function safeString(value, max = 400) {
  return String(value === undefined ? '' : value).slice(0, max)
}

export const inject = ['llm', 'agents']

export function apply(ctx) {
  mkdirSync(EVIDENCE, { recursive: true })
  const jsonl = path.join(EVIDENCE, `events-${Date.now()}.jsonl`)
  const records = []
  const state = {
    disposed: false,
    server: null,
    handles: [],
    mode: 'idle',
    attempt: 0,
    conversationAttempt: 0,
    allowed: new Set(),
    seq: 0,
  }
  const rec = (entry) => {
    const row = { ts: nowIso(), ...entry }
    records.push(row)
    try { appendFileSync(jsonl, JSON.stringify(row) + '\n') } catch { /* evidence only */ }
    return row
  }
  ctx.effect(() => () => {
    state.disposed = true
    try { state.server?.close() } catch { /* closed */ }
    for (const handle of state.handles) { void handle.dispose().catch(() => {}) }
  })
  void run(ctx, state, rec, records, jsonl).catch((error) => {
    rec({ kind: 'fatal', error: safeString(error?.stack ?? error, 4000) })
    try {
      writeFileSync(path.join(EVIDENCE, 'fatal.json'), JSON.stringify({
        error: safeString(error?.stack ?? error, 4000),
      }, null, 2))
    } catch { /* evidence only */ }
  })
}

async function run(ctx, state, rec, records, jsonl) {
  const profile = ctx.profileContext ?? null
  const env = {
    dshInstallDir: process.env.DSH_INSTALL_DIR ?? null,
    dshProfileDir: process.env.DSH_PROFILE_DIR ?? null,
    dshHome: process.env.DSH_HOME ?? null,
    dshProfile: process.env.DSH_PROFILE ?? null,
    resourcesPath: process.resourcesPath ?? null,
    execPath: process.execPath ?? null,
    processType: process.type ?? null,
    envDshKeys: Object.keys(process.env).filter(key => /DSH|DEEPSEEK|HARNESS/.test(key)).sort(),
    profileContext: profile === null ? null : {
      name: profile.name,
      dir: profile.dir,
      patchPath: profile.patchPath,
      installAnchor: profile.installAnchor,
      cwd: profile.cwd,
      home: profile.home,
      startedBundles: profile.startedBundles,
      hasPackageManager: profile.packageManager !== undefined,
    },
    pluginUrl: import.meta.url,
    node: process.versions.node ?? null,
    electron: process.versions.electron ?? null,
  }
  rec({ kind: 'env', ...env })

  // ---------- 1. import resolution ----------
  const rawImports = {
    bareDeepseek: await testImport('@deepseek-ai/dsh-llm-deepseek'),
    bareLlm: await testImport('@deepseek-ai/dsh-llm'),
  }
  rec({ kind: 'import-test', imports: {
    bareDeepseek: summarizeImport(rawImports.bareDeepseek),
    bareLlm: summarizeImport(rawImports.bareLlm),
  } })

  const anchor = await loadAnchor(ctx, env)
  rec({ kind: 'import-anchor', anchor: {
    candidate: anchor.candidate,
    anchorPath: anchor.anchorPath,
    deepseekPackageJson: anchor.packageJsonPath,
    deepseekEntryUrl: anchor.deepseekUrl,
    llmEntryUrl: anchor.llmUrl,
    error: anchor.error,
  } })
  if (anchor.error) throw new Error(`anchor import failed: ${anchor.error}`)

  const identity = {
    bareDeepseekAdapterEqualsAnchor: rawImports.bareDeepseek.ok
      ? (rawImports.bareDeepseek.module?.DeepSeekAdapter === anchor.deepseek.DeepSeekAdapter)
      : 'bare import unavailable',
    bareLlmErrorEqualsAnchor: rawImports.bareLlm.ok
      ? (rawImports.bareLlm.module?.LlmError === anchor.llm.LlmError)
      : 'bare import unavailable',
    anchorAdapterExtendsAnchorLlmAdapter:
      anchor.deepseek.DeepSeekAdapter.prototype instanceof anchor.llm.LlmAdapter,
    isAgentLoopRequestExported: typeof anchor.llm.isAgentLoopRequest === 'function',
    resolveRetryPolicyExported: typeof anchor.llm.resolveRetryPolicy === 'function',
    createUserMessageExported: typeof anchor.llm.createUserMessage === 'function',
  }
  rec({ kind: 'identity', identity })

  // ---------- 2. fake Messages server ----------
  const server = http.createServer((req, res) => {
    void handleFakeRequest(req, res, state, rec)
  })
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  state.server = server
  const port = server.address().port
  rec({ kind: 'fake-server', port })

  // ---------- 3. register the dummy route from the anchor transport ----------
  const retryPolicy = anchor.llm.resolveRetryPolicy({
    mode: 'normal',
    maxRetries: 2,
    retryableCodes: ['SERVER', 'TRANSPORT'],
    backoff: { initialDelayMs: 50, maxDelayMs: 100, jitterRatio: 0 },
  }, 'p1spike')
  const adapter = new anchor.deepseek.DeepSeekAdapter({
    providerName: 'P1 spike',
    options: () => ({
      baseURL: `http://127.0.0.1:${port}`,
      defaults: { thinking: 'enabled', reasoningEffort: 'high' },
      maxTokens: ACCOUNTING.maxTokens,
      defaultContextWindow: ACCOUNTING.contextWindow,
      models: [{
        id: 'p1-test',
        name: 'P1 test model',
        contextWindow: ACCOUNTING.contextWindow,
        maxTokens: ACCOUNTING.maxTokens,
        inputModalities: ['text'],
      }],
      streamIdleTimeoutMs: 30_000,
      maxRequestFilesBytes: 8 * 1024 * 1024,
      maxInlineRequestImageBytes: 8 * 1024 * 1024,
      maxImagesPerRequest: 8,
      imageOffloadByteQuantum: 1024 * 1024,
      inlineImageOffloadByteQuantum: 1024 * 1024,
      imageOffloadCountQuantum: 1,
      filesApiTimeoutMs: 5000,
      filePolicy: { expiresAfterSeconds: 604800, refreshMarginSeconds: 3600, quotaCleanupBatch: 10 },
      retryPolicy,
    }),
    resolveAuth: async () => ({ headers: {} }),
    resolveUserId: () => 'p1-spike',
    resolveAttachments: () => undefined,
    prepareExtensions: async () => ({ fields: {}, accept: async () => {} }),
    discoverModels: async () => [{
      provider: 'p1spike',
      id: 'p1-test',
      name: 'P1 test model',
      inputModalities: ['text'],
    }],
  })
  ctx.llm.registerAdapter(['p1spike'], adapter)
  rec({ kind: 'route-registered', provider: 'p1spike', model: 'p1-test' })

  // ---------- 4. observability listeners (allowlisted sessions only) ----------
  const allowedSession = (sessionId) => sessionId !== null
    && sessionId !== undefined
    && state.allowed.has(String(sessionId))
  let callSeq = 0
  const usageByCall = new Map()

  ctx.on('llm/stream', (options, next) => {
    const sessionId = options.sessionId === undefined ? null : String(options.sessionId)
    if (state.disposed || !allowedSession(sessionId)) return next()
    const callId = ++callSeq
    rec({
      kind: 'stream-enter',
      callId,
      provider: options.provider,
      model: options.model,
      sessionId,
      loop: anchor.llm.isAgentLoopRequest(options),
      purpose: options.purpose ?? null,
      imageCount: countImages(options.messages),
      messageCount: options.messages.length,
      toolCount: options.tools?.length ?? 0,
      hasSystem: typeof options.system === 'string',
      reasoningEffort: options.reasoningEffort ?? null,
      maxTokens: options.maxTokens ?? null,
    })
    const input = next()
    return (async function* observe() {
      const started = Date.now()
      let outcome = 'no-finish'
      let failure = null
      try {
        for await (const chunk of input) {
          if (chunk.type === 'usage') usageByCall.set(callId, chunk.usage)
          if (chunk.type === 'finish') {
            outcome = chunk.reason.kind
            failure = chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted'
              ? {
                  code: chunk.reason.failure?.code ?? null,
                  status: chunk.reason.failure?.status ?? null,
                  requestId: chunk.reason.failure?.requestId ?? null,
                  offloadImages: chunk.reason.failure?.offloadImages ?? null,
                }
              : null
          }
          yield chunk
        }
      } catch (error) {
        outcome = 'throw'
        rec({ kind: 'stream-throw', callId, sessionId, name: error?.name ?? null, code: error?.code ?? null })
        throw error
      } finally {
        rec({
          kind: 'stream-exit',
          callId,
          sessionId,
          outcome,
          failure,
          usage: usageByCall.get(callId) ?? null,
          durationMs: Date.now() - started,
        })
      }
    })()
  })

  ctx.on('session/event', (session, event) => {
    const sessionId = String(session.id)
    if (state.disposed || !allowedSession(sessionId)) return
    const data = event?.data ?? {}
    const reason = data.reason
    rec({
      kind: 'session-event',
      sessionId,
      type: event.type,
      seq: event.seq ?? null,
      turn: typeof data.turn === 'number' ? data.turn : null,
      step: typeof data.step === 'number' ? data.step : null,
      retryId: data.retryId ?? null,
      reasonKind: typeof reason === 'string' ? reason : reason?.kind ?? null,
      reasonCode: reason?.error?.code ?? null,
      startsSeries: data.startsSeries ?? null,
      hasUsage: data.usage !== undefined,
      cacheReadTokens: data.usage?.cacheReadTokens ?? null,
      cacheWriteTokens: data.usage?.cacheWriteTokens ?? null,
    })
  })

  ctx.on('agent/request', (payload, next) => {
    const sessionId = String(payload.agent.session?.id ?? payload.agent.id)
    if (state.disposed || !allowedSession(sessionId)) return next()
    rec({
      kind: 'agent-request',
      agentId: String(payload.agent.id),
      sessionId,
      turn: payload.turn,
      step: payload.step,
    })
    return next()
  })

  ctx.on('agent/request-error', (payload, next) => {
    const sessionId = String(payload.agent.session?.id ?? payload.agent.id)
    if (state.disposed || !allowedSession(sessionId)) return next()
    rec({
      kind: 'agent-request-error',
      agentId: String(payload.agent.id),
      sessionId,
      turn: payload.turn,
      step: payload.step,
      provider: payload.provider,
      code: payload.failure?.code ?? null,
      status: payload.failure?.status ?? null,
      requestId: payload.failure?.requestId ?? null,
      retryPolicy: payload.retryPolicy === undefined ? null : {
        mode: payload.retryPolicy.mode,
        maxRetries: payload.retryPolicy.maxRetries,
        retryableCodes: payload.retryPolicy.retryableCodes,
      },
    })
    return next()
  })

  // ---------- 5. live scenarios ----------
  const scenarios = {}
  try {
    scenarios.retry = await runScenario(ctx, state, rec, anchor, 'retry', ['p1 retry', 'p1 next step'])
  } catch (error) {
    scenarios.retry = { error: safeString(error?.stack ?? error, 1500) }
    rec({ kind: 'scenario-failed', scenario: 'retry', error: safeString(error?.message, 300) })
  }
  try {
    scenarios.refusal = await runScenario(ctx, state, rec, anchor, 'refusal', ['p1 refusal'])
  } catch (error) {
    scenarios.refusal = { error: safeString(error?.stack ?? error, 1500) }
    rec({ kind: 'scenario-failed', scenario: 'refusal', error: safeString(error?.message, 300) })
  }

  // ---------- 6. one-to-one ordered analysis ----------
  const analysis = analyze(records, scenarios, state.allowed)
  rec({ kind: 'analysis', analysis })

  const result = {
    generatedAt: nowIso(),
    env,
    imports: {
      bareDeepseek: summarizeImport(rawImports.bareDeepseek),
      bareLlm: summarizeImport(rawImports.bareLlm),
    },
    anchor: {
      candidate: anchor.candidate,
      anchorPath: anchor.anchorPath,
      deepseekPackageJson: anchor.packageJsonPath,
      deepseekEntryUrl: anchor.deepseekUrl,
      llmEntryUrl: anchor.llmUrl,
    },
    identity,
    scenarios,
    analysis,
    jsonl,
    recordCount: records.length,
    sessionFilter: {
      allowed: [...state.allowed],
      recordedSessions: [...new Set(records.map(row => row.sessionId).filter(Boolean))],
    },
  }
  writeFileSync(path.join(EVIDENCE, 'result.json'), JSON.stringify(result, null, 2))
  writeFileSync(path.join(EVIDENCE, 'done.json'), JSON.stringify({ doneAt: nowIso(), jsonl }, null, 2))
  rec({ kind: 'done', records: records.length })
}

async function testImport(specifier) {
  const started = Date.now()
  let resolved = null
  try { resolved = import.meta.resolve(specifier) } catch (error) { resolved = `ERR:${error?.code ?? error}` }
  try {
    const module = await import(specifier)
    return { specifier, ok: true, resolved, ms: Date.now() - started, keys: Object.keys(module).slice(0, 24), module }
  } catch (error) {
    return {
      specifier,
      ok: false,
      resolved,
      ms: Date.now() - started,
      code: error?.code ?? null,
      message: safeString(error?.message, 400),
    }
  }
}

function summarizeImport(result) {
  const summary = { ...result }
  delete summary.module
  return summary
}

async function loadAnchor(ctx, env) {
  const candidates = []
  if (typeof ctx.profileContext?.installAnchor === 'string') {
    candidates.push({ candidate: 'profileContext.installAnchor', anchorPath: ctx.profileContext.installAnchor })
  }
  if (env.dshInstallDir) {
    candidates.push({ candidate: 'DSH_INSTALL_DIR', anchorPath: path.join(env.dshInstallDir, 'package.json') })
  }
  if (env.resourcesPath) {
    candidates.push({
      candidate: 'process.resourcesPath/app.asar',
      anchorPath: path.join(env.resourcesPath, 'app.asar', 'dsh', 'node_modules', '@deepseek-ai', 'dsh', 'package.json'),
    })
  }
  if (env.execPath) {
    candidates.push({
      candidate: 'execPath/../Resources/app.asar',
      anchorPath: path.join(path.dirname(env.execPath), '..', 'Resources', 'app.asar', 'dsh', 'node_modules', '@deepseek-ai', 'dsh', 'package.json'),
    })
  }
  const errors = []
  for (const entry of candidates) {
    try {
      const requireFromAnchor = createRequire(entry.anchorPath)
      const deepseekPackageJson = requireFromAnchor.resolve('@deepseek-ai/dsh-llm-deepseek/package.json')
      const llmPackageJson = requireFromAnchor.resolve('@deepseek-ai/dsh-llm/package.json')
      const deepseekEntry = path.join(path.dirname(deepseekPackageJson), 'lib', 'index.js')
      const llmEntry = path.join(path.dirname(llmPackageJson), 'lib', 'index.js')
      const deepseekUrl = pathToFileURL(deepseekEntry).href
      const llmUrl = pathToFileURL(llmEntry).href
      const deepseek = await import(deepseekUrl)
      const llm = await import(llmUrl)
      return { ...entry, packageJsonPath: deepseekPackageJson, deepseekUrl, llmUrl, deepseek, llm }
    } catch (error) {
      errors.push({ candidate: entry.candidate, error: safeString(error?.message ?? error, 300) })
    }
  }
  return { error: `all anchor candidates failed: ${JSON.stringify(errors)}` }
}

async function handleFakeRequest(req, res, state, rec) {
  const headers = {
    'x-request-id': `p1-reqid-${state.mode}-${++state.attempt}`,
    'x-ds41f-request-id': `p1-ds41f-${state.mode}-${state.attempt}`,
  }
  if (req.method === 'GET' && req.url?.startsWith('/v1/models')) {
    res.writeHead(200, { 'content-type': 'application/json', ...headers })
    res.end(JSON.stringify({
      object: 'list',
      data: [{ id: 'p1-test', object: 'model', context_length: ACCOUNTING.contextWindow, max_output_tokens: ACCOUNTING.maxTokens }],
    }))
    return
  }
  if (req.method !== 'POST' || !req.url?.startsWith('/v1/messages')) {
    res.writeHead(404, { 'content-type': 'application/json', ...headers })
    res.end('{"error":{"type":"not_found"}}')
    return
  }
  const chunks = []
  for await (const chunk of req) chunks.push(chunk)
  const raw = Buffer.concat(chunks).toString('utf8')
  let body = null
  try { body = JSON.parse(raw) } catch { body = null }
  const isConversation = Array.isArray(body?.tools) && body.tools.length > 0
  if (isConversation) state.conversationAttempt += 1
  rec({
    kind: 'wire-request',
    mode: state.mode,
    attempt: state.attempt,
    isConversation,
    conversationAttempt: state.conversationAttempt,
    path: req.url,
    bodyBytes: Buffer.byteLength(raw),
    keys: body === null ? null : Object.keys(body).sort(),
    model: body?.model ?? null,
    hasThinking: body?.thinking !== undefined,
    thinkingType: body?.thinking?.type ?? null,
    outputConfigEffort: body?.output_config?.effort ?? null,
    maxTokens: body?.max_tokens ?? null,
    messageCount: Array.isArray(body?.messages) ? body.messages.length : null,
    toolCount: Array.isArray(body?.tools) ? body.tools.length : null,
    hasSystem: body?.system !== undefined,
    apiKeyHeaderPresent: req.headers['x-api-key'] !== undefined,
    anthropicVersion: req.headers['anthropic-version'] ?? null,
    xDs41fRequestIdSentByClient: req.headers['x-ds41f-request-id'] ?? null,
  })
  const head = { 'content-type': 'application/json', ...headers }

  if (state.mode === 'refusal' && isConversation && state.conversationAttempt === 1) {
    res.writeHead(400, head)
    res.end(JSON.stringify({
      error: {
        code: 'fresh_vision_patch_budget',
        retryable: false,
        remediation: 'reduce the images in the conversation history, or start a new conversation with a text handoff',
        capacity: { image_count: 8, total_patches: 38272, fresh_patches: 38272, patch_budget: 36864, restored_frontier: null },
        cache_outcome: 'no_candidate',
        message: 'aggregate image patch budget exceeded (fresh Vision workload)',
        type: 'invalid_request_error',
        param: null,
      },
    }))
    return
  }
  if (state.mode === 'retry' && isConversation && state.conversationAttempt <= 2) {
    res.writeHead(500, head)
    res.end(JSON.stringify({ error: { type: 'api_error', message: 'p1 transient' } }))
    return
  }
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store', ...headers })
  const send = (event) => res.write(`data: ${JSON.stringify(event)}\n\n`)
  send({ type: 'message_start', message: { id: 'p1-msg', type: 'message', role: 'assistant', content: [], model: 'p1-test', usage: { input_tokens: 12, output_tokens: 1, cache_read_input_tokens: 0 } } })
  send({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } })
  send({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'p1-ok' } })
  send({ type: 'content_block_stop', index: 0 })
  send({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2, input_tokens: 12 } })
  send({ type: 'message_stop' })
  res.end()
}

async function runScenario(ctx, state, rec, anchor, name, texts) {
  state.mode = name
  state.attempt = 0
  state.conversationAttempt = 0
  const sessionId = `session-p1-${randomUUID()}`
  state.allowed.add(sessionId)
  const started = Date.now()
  const handle = await ctx.agents.create({
    sessionId,
    meta: { cwd: '/Volumes/SDXC-512/ds41f-mlx' },
    agentOptions: { provider: 'p1spike', model: 'p1-test', maxTokens: 128 },
    signal: AbortSignal.timeout(90_000),
  })
  state.handles.push(handle)
  rec({ kind: 'scenario-start', scenario: name, sessionId, mode: name, turns: texts.length })

  let turnCount = 0
  const turnWaiters = []
  const disposers = [
    ctx.on('session/event', (session, event) => {
      if (String(session.id) !== sessionId || event.type !== 'turn/end') return
      turnCount += 1
      for (const waiter of turnWaiters.splice(0)) {
        if (turnCount >= waiter.target) {
          clearTimeout(waiter.timer)
          waiter.resolve(turnCount)
        } else {
          turnWaiters.push(waiter)
        }
      }
    }),
  ]
  const waitTurn = (target) => {
    if (turnCount >= target) return Promise.resolve(turnCount)
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`turn ${target} timeout`)), TURN_TIMEOUT_MS)
      turnWaiters.push({ target, resolve, timer })
    })
  }

  for (const [index, text] of texts.entries()) {
    handle.agent.followup(anchor.llm.createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: 'user' },
    }))
    await waitTurn(index + 1)
    try { await handle.agent.whenIdle() } catch { /* idle */ }
  }
  for (const dispose of disposers) dispose()
  await handle.dispose()
  rec({
    kind: 'scenario-end',
    scenario: name,
    sessionId,
    turns: turnCount,
    durationMs: Date.now() - started,
    httpAttempts: state.attempt,
    conversationAttempts: state.conversationAttempt,
  })
  return {
    sessionId,
    turns: turnCount,
    durationMs: Date.now() - started,
    httpAttempts: state.attempt,
    conversationAttempts: state.conversationAttempt,
  }
}

/**
 * Ordered, single-use matching. Each attempt consumes exactly one stream, one
 * durable assistant event and its own retry bookkeeping; no event is reused.
 */
function analyze(records, scenarios, allowed) {
  const scenarioSessions = new Set(Object.values(scenarios).map(scenario => scenario?.sessionId).filter(Boolean))
  const relevantSessions = [...allowed].filter(sessionId => scenarioSessions.has(sessionId))
  const result = { sessions: {}, unmatched: {}, verdict: {} }

  for (const sessionId of relevantSessions) {
    const rows = records.filter(row => row.sessionId === sessionId)
    const attempts = []
    let pendingAttempt = null
    let retryStartedPending = 0
    const unmatchedStreams = []
    const unmatchedAssistants = []
    const unmatchedRetries = []

    const openAssistant = () => attempts.find(attempt => attempt.streams.length > 0
      && attempt.assistant === null
      && attempt.streams.every(stream => stream.exit !== null))
    const failedAwaitingRetry = () => [...attempts].reverse().find(attempt => attempt.streams.length > 0
      && attempt.streams.every(stream => stream.exit !== null)
      && attempt.assistant !== null
      && attempt.retryScheduled === 0)

    for (const row of rows) {
      if (row.kind === 'agent-request') {
        const attempt = {
          turn: row.turn,
          step: row.step,
          streams: [],
          assistant: null,
          retryScheduled: 0,
          retryStarted: 0,
          requestOrder: attempts.length,
        }
        if (retryStartedPending > 0) {
          attempt.retryStarted += retryStartedPending
          retryStartedPending = 0
        }
        attempts.push(attempt)
        pendingAttempt = attempt
        continue
      }
      if (row.kind === 'stream-enter' && row.loop === true && row.purpose === null) {
        if (pendingAttempt === null) {
          unmatchedStreams.push(row.callId)
          continue
        }
        pendingAttempt.streams.push({ callId: row.callId, exit: null })
        pendingAttempt = null
        continue
      }
      if (row.kind === 'stream-exit') {
        for (const attempt of attempts) {
          const stream = attempt.streams.find(candidate => candidate.callId === row.callId)
          if (stream !== undefined) {
            stream.exit = {
              outcome: row.outcome,
              failureCode: row.failure?.code ?? null,
              failureStatus: row.failure?.status ?? null,
              failureRequestId: row.failure?.requestId ?? null,
              usage: row.usage ?? null,
            }
            break
          }
        }
        continue
      }
      if (row.kind === 'session-event' && (row.type === 'assistant/attempt' || row.type === 'assistant/message')) {
        const attempt = openAssistant()
        if (attempt === undefined) {
          unmatchedAssistants.push({ type: row.type, turn: row.turn, step: row.step })
          continue
        }
        attempt.assistant = {
          type: row.type,
          turn: row.turn,
          step: row.step,
        }
        continue
      }
      if (row.kind === 'session-event' && row.type === 'llm/retry') {
        const attempt = failedAwaitingRetry()
        if (attempt === undefined) {
          unmatchedRetries.push({ type: row.type, turn: row.turn, step: row.step })
          continue
        }
        attempt.retryScheduled += 1
        continue
      }
      if (row.kind === 'session-event' && row.type === 'llm/retry-started') {
        retryStartedPending += 1
        continue
      }
    }

    const mapped = attempts.map(attempt => {
      const stream = attempt.streams[0] ?? null
      const assistant = attempt.assistant
      return {
        turn: attempt.turn,
        step: attempt.step,
        streams: attempt.streams.length,
        callId: stream?.callId ?? null,
        outcome: stream?.exit?.outcome ?? null,
        failureCode: stream?.exit?.failureCode ?? null,
        failureStatus: stream?.exit?.failureStatus ?? null,
        failureRequestId: stream?.exit?.failureRequestId ?? null,
        assistantType: assistant?.type ?? null,
        assistantTurn: assistant?.turn ?? null,
        assistantStep: assistant?.step ?? null,
        turnMatches: assistant === null ? false : assistant.turn === attempt.turn && assistant.step === attempt.step,
        retryScheduled: attempt.retryScheduled,
        retryStarted: attempt.retryStarted,
      }
    })

    const loopStreamCount = rows.filter(row => row.kind === 'stream-enter'
      && row.loop === true && row.purpose === null).length
    const assistantEventCount = rows.filter(row => row.kind === 'session-event'
      && (row.type === 'assistant/attempt' || row.type === 'assistant/message')).length
    const everyAttemptOneStream = mapped.every(attempt => attempt.streams === 1)
    const everyAttemptMatched = mapped.every(attempt => attempt.assistantType !== null)
    const everyTurnMatches = mapped.every(attempt => attempt.turnMatches === true)
    const noRetryReuse = mapped.every(attempt => attempt.retryScheduled <= 1 && attempt.retryStarted <= 1)

    result.sessions[sessionId] = {
      scenario: scenarioSessions.has(sessionId),
      agentRequests: attempts.length,
      loopStreams: loopStreamCount,
      assistantEvents: assistantEventCount,
      attempts: mapped,
      eventTypes: countTypes(rows),
    }
    result.unmatched[sessionId] = {
      streamsWithoutAttempt: unmatchedStreams,
      assistantsWithoutAttempt: unmatchedAssistants,
      retriesWithoutAttempt: unmatchedRetries,
      retryStartedPending,
    }
    result.sessions[sessionId].orderedMatch = everyAttemptOneStream
      && everyAttemptMatched
      && everyTurnMatches
      && noRetryReuse
      && unmatchedStreams.length === 0
      && unmatchedAssistants.length === 0
      && unmatchedRetries.length === 0
      && retryStartedPending === 0
      && loopStreamCount === attempts.length
      && assistantEventCount === attempts.length
  }

  const sessionEntries = Object.entries(result.sessions)
  const retrySession = scenarios.retry?.sessionId
  const retryAttempts = retrySession === undefined ? [] : result.sessions[retrySession]?.attempts ?? []
  const nextNormalStep = retryAttempts.length > 0
    ? retryAttempts[retryAttempts.length - 1]
    : null

  result.verdict = {
    orderedMatch: sessionEntries.length > 0
      ? sessionEntries.every(([, session]) => session.orderedMatch === true)
      : false,
    scenarioSessions: sessionEntries.length,
    attemptsMatched: sessionEntries.reduce((sum, [, session]) => sum + session.attempts.filter(attempt => attempt.assistantType !== null).length, 0),
    retriesBound: sessionEntries.reduce((sum, [, session]) => sum + session.attempts.reduce((inner, attempt) => inner + attempt.retryScheduled + attempt.retryStarted, 0), 0),
    nextNormalStep: nextNormalStep === null ? null : {
      turn: nextNormalStep.turn,
      step: nextNormalStep.step,
      retryScheduled: nextNormalStep.retryScheduled,
      retryStarted: nextNormalStep.retryStarted,
      outcome: nextNormalStep.outcome,
    },
    refusalRequestId: (() => {
      const sessionId = scenarios.refusal?.sessionId
      const attempt = sessionId === undefined ? undefined : result.sessions[sessionId]?.attempts?.[0]
      return attempt?.failureRequestId ?? null
    })(),
    refusalCode: (() => {
      const sessionId = scenarios.refusal?.sessionId
      const attempt = sessionId === undefined ? undefined : result.sessions[sessionId]?.attempts?.[0]
      return attempt?.failureCode ?? null
    })(),
  }
  return result
}

function countTypes(rows) {
  const counts = {}
  for (const row of rows) {
    if (row.kind !== 'session-event') continue
    counts[row.type] = (counts[row.type] ?? 0) + 1
  }
  return counts
}

function countImages(messages) {
  let count = 0
  for (const message of messages ?? []) {
    const content = message?.content
    if (!Array.isArray(content)) continue
    for (const block of content) if (block?.type === 'image' && block.offloaded !== true) count += 1
  }
  return count
}
