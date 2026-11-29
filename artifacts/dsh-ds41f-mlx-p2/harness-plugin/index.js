/**
 * Disposable P2 fake-server harness for dsh-ds41f-mlx.
 *
 * Installed alongside the production bundle in a throwaway profile session.
 * It starts an in-process fake Messages server on the plugin's default
 * endpoint, drives real Harness agents over the installed `ds41f-mlx` route,
 * and verifies the plugin log against A2/A3/A6/A7/A9.
 *
 * It records no prompt, model output, tool output, image bytes or headers in
 * evidence: turns are referenced by session id and counts; wire observations
 * keep keys, numbers and booleans only.
 */
import { createRequire } from 'node:module'
import http from 'node:http'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID } from 'node:crypto'
import { appendFileSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'

const WORKSPACE = '/Volumes/SDXC-512/ds41f-mlx'
const RUNTIME_CONTEXT = 1_048_576
const PROBE_INTERVAL_WAIT_MS = 15_500

export const inject = ['llm', 'agents']

function safe(error, max = 600) {
  return String(error?.stack ?? error?.message ?? error).slice(0, max)
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function nowIso() {
  return new Date().toISOString()
}

export function apply(ctx, config) {
  void run(ctx, config).catch(async (error) => {
    const directory = config?.evidenceDir
    try {
      if (typeof directory === 'string') {
        mkdirSync(directory, { recursive: true })
        writeFileSync(join(directory, 'fatal.json'), JSON.stringify({ at: nowIso(), error: safe(error, 4000) }, null, 2))
        writeFileSync(join(directory, 'done.json'), JSON.stringify({ doneAt: nowIso(), fatal: true }, null, 2))
      }
    } catch {
      // Evidence is best effort.
    }
  })
}

async function run(ctx, config) {
  const startedAt = nowIso()
  const evidenceDir = config.evidenceDir
  mkdirSync(evidenceDir, { recursive: true })
  const eventsPath = join(evidenceDir, `harness-events-${Date.now()}.jsonl`)
  const records = []
  const rec = (entry) => {
    const row = { ts: nowIso(), ...entry }
    records.push(row)
    try { appendFileSync(eventsPath, `${JSON.stringify(row)}\n`) } catch { /* evidence only */ }
    return row
  }

  const profile = ctx.profileContext
  const route = config.route
  const fakePort = config.fakePort
  const probeModelId = config.probeModelId
  const fallbackModelId = config.fallbackModelId
  const logDir = typeof config.pluginLogDir === 'string' && config.pluginLogDir.length > 0
    ? config.pluginLogDir
    : join(profile.home, 'logs', 'ds41f-mlx')
  const allowed = new Set()
  const sessionState = new Map()
  const handles = []
  const scenes = {}
  const wire = []
  const checks = []
  const failures = []

  function check(name, condition, detail) {
    const pass = condition === true
    checks.push({ name, pass, ...detail === undefined ? {} : { detail } })
    if (!pass) failures.push({ name, ...detail === undefined ? {} : { detail } })
    return pass
  }

  function acceptance(prefix) {
    const scoped = checks.filter(entry => entry.name.startsWith(`${prefix}:`))
    return scoped.length > 0 && scoped.every(entry => entry.pass === true)
  }

  rec({ kind: 'start', startedAt, evidenceDir, route, fakePort })

  // ---------- anchor and bare-import identity ----------
  const anchor = await loadAnchor(ctx)
  let bare
  try {
    await import('@deepseek-ai/dsh-llm-deepseek')
    bare = { ok: true, code: null }
  } catch (error) {
    bare = { ok: false, code: error?.code ?? null }
  }
  const identity = {
    bareImportFails: bare.ok === false && bare.code === 'ERR_MODULE_NOT_FOUND',
    adapterExtendsHostLlmAdapter: anchor.identity.adapterExtendsHostLlmAdapter,
    anchorPath: anchor.anchorPath,
    deepseekVersion: anchor.versions['@deepseek-ai/dsh-llm-deepseek'],
    llmVersion: anchor.versions['@deepseek-ai/dsh-llm'],
  }
  rec({
    kind: 'anchor',
    bare,
    identity,
    installedPackage: readInstalledPackage(profile.dir),
    node: process.versions.node ?? null,
    electron: process.versions.electron ?? null,
  })
  check('A2:bare-import-fails', identity.bareImportFails, { code: bare.code })
  check('A2:anchor-host-copy', identity.adapterExtendsHostLlmAdapter === true, {
    deepseekVersion: identity.deepseekVersion,
    llmVersion: identity.llmVersion,
  })

  // ---------- fake Messages server ----------
  const serverState = {
    health: 'stopped',
    modelsStatus: 200,
    scenario: 'idle',
    conversationAttempts: 0,
    listening: false,
    requestSeq: 0,
    titleSeq: 0,
  }
  const server = createFakeServer({ state: serverState, probeModelId, wire, rec })
  const closeServer = () => new Promise((resolve) => {
    if (!serverState.listening) return resolve()
    server.close(() => resolve())
  })

  try {
    // ---------- route registration ----------
    const providerSnapshot = () => {
      try {
        return ctx.llm.listProviders().map(provider => provider.id)
      } catch (error) {
        return { error: String(error?.message ?? error).slice(0, 200) }
      }
    }
    const adapterEvents = []
    ctx.on('llm/adapters-updated', () => {
      const value = { at: nowIso(), providers: providerSnapshot() }
      adapterEvents.push(value)
      try { rec({ kind: 'adapters-updated', ...value }) } catch { /* evidence only */ }
    })
    rec({ kind: 'providers-at-start', providers: providerSnapshot() })
    try {
      await waitFor(
        'route registration',
        () => {
          const providers = providerSnapshot()
          return Array.isArray(providers) && providers.includes(route)
        },
        20_000,
      )
    } catch (error) {
      rec({ kind: 'route-timeout', providers: providerSnapshot(), adapterEvents })
      throw error
    }
    rec({ kind: 'route', providers: providerSnapshot() })
    check('A2:route-registered', (() => {
      const providers = providerSnapshot()
      return Array.isArray(providers) && providers.includes(route)
    })())

    // ---------- listeners: allowlisted sessions only ----------
    ctx.on('session/event', (session, event) => {
      try {
        const sessionId = String(session.id)
        if (!allowed.has(sessionId)) return
        const state = sessionState.get(sessionId)
        if (state === undefined) return
        const data = event?.data ?? {}
        if (event.type === 'llm/retry') state.retries += 1
        if (event.type === 'llm/retry-started') state.retryStarted += 1
        if (event.type === 'assistant/attempt') state.assistantAttempts += 1
        if (event.type === 'assistant/message') state.assistantMessages += 1
        if (event.type === 'turn/end') {
          state.turns += 1
          state.reasons.push({ kind: data.reason?.kind ?? null, code: data.reason?.error?.code ?? null })
        }
        rec({
          kind: 'session-event',
          sessionId,
          type: event.type,
          turn: Number.isInteger(data.turn) ? data.turn : null,
          step: Number.isInteger(data.step) ? data.step : null,
          reasonKind: data.reason?.kind ?? null,
          reasonCode: data.reason?.error?.code ?? null,
        })
      } catch (error) {
        try { rec({ kind: 'harness-error', where: 'session/event', name: error?.name ?? null, code: error?.code ?? null }) } catch { /* evidence only */ }
      }
    })

    ctx.effect(() => () => {
      void closeServer()
      for (const handle of handles) void handle.dispose().catch(() => {})
    }, 'p2-harness: close fake server')

    // ---------- helpers ----------
    const waitTurn = (sessionId, target) => waitFor(
      `turn ${target} of ${sessionId}`,
      () => (sessionState.get(sessionId)?.turns ?? 0) >= target,
      45_000,
    )

    const runTurn = async (sessionId, handle, text, targetTurn) => {
      handle.agent.followup(anchor.llm.createUserMessage({
        content: [{ type: 'text', text }],
        source: { kind: 'user' },
      }))
      await waitTurn(sessionId, targetTurn)
      try { await handle.agent.whenIdle() } catch { /* idle */ }
    }

    const createAgent = async (sessionId, model) => {
      allowed.add(sessionId)
      sessionState.set(sessionId, {
        turns: 0,
        retries: 0,
        retryStarted: 0,
        assistantAttempts: 0,
        assistantMessages: 0,
        reasons: [],
      })
      const handle = await ctx.agents.create({
        sessionId,
        meta: { cwd: WORKSPACE },
        agentOptions: { provider: route, model, maxTokens: 128 },
        signal: AbortSignal.timeout(120_000),
      })
      handles.push(handle)
      return handle
    }

    const sessionRecords = (sessionId, kind = 'call') => readPluginRecords(logDir, startedAt)
      .filter(record => record.kind === kind && record.sessionId === sessionId)
    const sessionCalls = sessionId => sessionRecords(sessionId, 'call').filter(record => record.loop === true)
    const waitSessionCalls = async (label, sessionId, count) => {
      await waitFor(label, () => sessionCalls(sessionId).length >= count, 15_000)
      return sessionCalls(sessionId)
    }

    // A failed probe is cached for a short retry floor; a catalog load may
    // legitimately observe the pre-server failure once. Poll until the
    // advertised id proves the probe has seen the fake Runtime.
    const refreshCatalog = async (expectedId) => {
      let models = []
      for (let attempt = 0; attempt < 100; attempt += 1) {
        models = await ctx.llm.listModels(route)
        if (models[0]?.id === expectedId) return models
        await sleep(150)
      }
      return models
    }

    const waitSessionRecords = async (label, sessionId, kind, count) => {
      await waitFor(label, () => sessionRecords(sessionId, kind).length >= count, 15_000)
      return sessionRecords(sessionId, kind)
    }

    const summarizeCall = (record) => ({
      seq: record.seq,
      turn: record.turn,
      step: record.step,
      loop: record.loop,
      purpose: record.purpose,
      outcome: record.outcome,
      failure: record.failure,
      retry: record.retry,
      maxTokens: record.maxTokens,
      effectiveMaxTokens: record.effectiveMaxTokens,
      msgCount: record.msgCount,
      imageCount: record.imageCount,
      finalizeReason: record.finalizeReason,
    })

    const scenario = async (name, body) => {
      serverState.scenario = name
      serverState.conversationAttempts = 0
      try {
        scenes[name] = { ok: true, ...await body() }
      } catch (error) {
        scenes[name] = { ok: false, error: safe(error) }
        check(`${name}:completed`, false, { error: safe(error, 300) })
      }
    }

    // ---------- A7a: Runtime stopped ----------
    await scenario('degraded', async () => {
      const sessionId = `session-p2-degraded-${randomUUID()}`
      const handle = await createAgent(sessionId, fallbackModelId)
      await runTurn(sessionId, handle, 'p2 degraded turn', 1)
      const state = sessionState.get(sessionId)
      const reason = state.reasons.at(-1) ?? {}
      check('A7:stopped-bounded-failure', reason.kind === 'error' && reason.code === 'TRANSPORT', reason)
      const calls = await waitSessionCalls('degraded calls', sessionId, 3)
        .catch(() => sessionCalls(sessionId))
      check('A7:stopped-three-attempts', calls.length === 3, { count: calls.length })
      check('A7:stopped-no-success', calls.every(record => record.outcome === 'error'), { outcomes: calls.map(record => record.outcome) })
      check('A7:stopped-transport-class', calls.every(record => record.failure?.code === 'TRANSPORT' && record.failure?.class === 'transient'), {
        codes: calls.map(record => record.failure?.code ?? null),
      })
      check('A7:stopped-bounded-retry', calls.length === 3
        && calls[0]?.retry?.scheduled === true
        && calls[1]?.retry?.scheduled === true
        && calls[2]?.retry?.scheduled === false, { retry: calls.map(record => record.retry) })
      check('A7:stopped-no-http', serverState.conversationAttempts === 0, { httpAttempts: serverState.conversationAttempts })
      check('A7:stopped-coordinates', calls.every(record => record.turn === 1 && record.step === 1), {
        coordinates: calls.map(record => [record.turn, record.step]),
      })
      await handle.dispose()
      return { sessionId, calls: calls.map(summarizeCall) }
    })

    // ---------- A7b: alive, not ready ----------
    await scenario('not-ready', async () => {
      await startServer(server, fakePort, serverState)
      serverState.health = 'alive'
      const models = await refreshCatalog(probeModelId)
      check('A7:alive-catalog', models[0]?.id === probeModelId, { ids: models.map(model => model.id) })
      const resolved = await ctx.llm.resolveModelInfo(route, probeModelId)
      check('A7:alive-context', resolved.context?.contextWindow === RUNTIME_CONTEXT, {
        contextWindow: resolved.context?.contextWindow ?? null,
      })
      const sessionId = `session-p2-alive-${randomUUID()}`
      const handle = await createAgent(sessionId, probeModelId)
      await runTurn(sessionId, handle, 'p2 alive turn', 1)
      const state = sessionState.get(sessionId)
      const reason = state.reasons.at(-1) ?? {}
      check('A7:alive-fails-fast', reason.kind === 'error' && reason.code === 'SERVER', reason)
      const failureRecords = await waitSessionRecords('alive failure record', sessionId, 'failure', 1)
        .catch(() => sessionRecords(sessionId, 'failure'))
      check('A7:alive-failure-record', failureRecords.length === 1
        && failureRecords[0].failure?.code === 'SERVER'
        && failureRecords[0].turn === 1
        && failureRecords[0].step === 1, {
        count: failureRecords.length,
        code: failureRecords[0]?.failure?.code ?? null,
      })
      check('A7:alive-no-conversation', serverState.conversationAttempts === 0, {
        httpAttempts: serverState.conversationAttempts,
      })
      await handle.dispose()
      return { sessionId, failureRecords: failureRecords.map(summarizeCall) }
    })

    // ---------- A2: catalog + wire shape + admission ----------
    await scenario('wire', async () => {
      serverState.health = 'ready'
      await sleep(PROBE_INTERVAL_WAIT_MS)
      const models = await refreshCatalog(probeModelId)
      check('A2:catalog-from-probe', models.length === 1 && models[0].id === probeModelId, {
        ids: models.map(model => model.id),
      })
      check('A2:catalog-image-modality', models[0]?.inputModalities?.includes('image') === true)
      check('A2:catalog-local-badge', models[0]?.badge?.text?.en === 'local' && models[0]?.badge?.tone === 'neutral')
      const resolved = await ctx.llm.resolveModelInfo(route, probeModelId)
      check('A2:context-from-probe', resolved.context?.contextWindow === RUNTIME_CONTEXT)
      await assert.rejects(
        () => ctx.llm.prepareCall({ provider: route, model: 'not-advertised' }),
        error => error?.code === 'UNKNOWN_MODEL',
      )
      check('A2:admit-unknown-model', true)

      const sessionId = `session-p2-wire-${randomUUID()}`
      const handle = await createAgent(sessionId, probeModelId)
      await runTurn(sessionId, handle, 'P2_PROMPT_CANARY_WIRE', 1)
      const state = sessionState.get(sessionId)
      check('A2:turn-ok', ['stop', 'completed'].includes(state.reasons.at(-1)?.kind), state.reasons.at(-1) ?? {})
      await waitFor('wire calls', () => sessionCalls(sessionId).length >= 1, 15_000)
      const records = sessionRecords(sessionId, 'call')
      const loopCalls = records.filter(record => record.loop === true)
      const titleCalls = records.filter(record => record.loop === false && record.purpose === 'session-title')
      check('A2:loop-call-record', loopCalls.length === 1
        && loopCalls[0].turn === 1
        && loopCalls[0].step === 1
        && loopCalls[0].outcome === 'ok', loopCalls.map(summarizeCall))
      check('A2:title-call-record', titleCalls.length >= 1
        && titleCalls[0].turn === 'unknown'
        && titleCalls[0].retry === 'unknown', titleCalls.map(summarizeCall))

      const conversation = wire.filter(entry => entry.scenario === 'wire' && entry.conversation && entry.sessionId === sessionId)
      check('A2:one-conversation-request', conversation.length === 1, { count: conversation.length })
      const request = conversation[0]
      check('A2:wire-thinking', request?.thinkingType === 'enabled' && ['low', 'high', 'max'].includes(request?.effort) === true, {
        thinkingType: request?.thinkingType ?? null,
        effort: request?.effort ?? null,
      })
      check('A2:wire-no-official-extension', request !== undefined && request.unknownKeys.length === 0, {
        unknownKeys: request?.unknownKeys ?? null,
      })
      check('A2:wire-no-auth', request?.apiKeyHeaderPresent === false && request?.authorizationHeaderPresent === false)
      check('A2:wire-values', request?.model === probeModelId
        && request?.maxTokens === 128
        && request?.toolCount > 0
        && request?.hasSystem === true
        && request?.anthropicVersion === '2023-06-01'
        && request?.sessionHeader === true, request === undefined ? undefined : {
        model: request.model,
        maxTokens: request.maxTokens,
        toolCount: request.toolCount,
        hasSystem: request.hasSystem,
        anthropicVersion: request.anthropicVersion,
        sessionHeader: request.sessionHeader,
      })
      const titleWire = wire.filter(entry => entry.scenario === 'wire' && entry.conversation === false && entry.sessionId === sessionId)
      check('A2:title-wire', titleWire.length >= 1
        && titleWire[0].toolCount === 0
        && titleWire[0].apiKeyHeaderPresent === false, titleWire[0] === undefined ? {} : {
        toolCount: titleWire[0].toolCount,
        maxTokens: titleWire[0].maxTokens,
      })
      await handle.dispose()
      return {
        sessionId,
        calls: loopCalls.map(summarizeCall),
        titleCalls: titleCalls.length,
        conversation: conversation.map(stripWire),
      }
    })

    // ---------- A2: transient models failure keeps the last catalog ----------
    await scenario('catalog-retention', async () => {
      // Let the successful wire snapshot expire, then fail only /v1/models.
      // The plugin must retain the last advertised id and still dispatch it.
      serverState.modelsStatus = 503
      await sleep(PROBE_INTERVAL_WAIT_MS)
      const models = await ctx.llm.listModels(route)
      check('A2:catalog-retained', models[0]?.id === probeModelId, { ids: models.map(model => model.id) })
      const sessionId = `session-p2-catalog-${randomUUID()}`
      const handle = await createAgent(sessionId, probeModelId)
      await runTurn(sessionId, handle, 'p2 catalog retention turn', 1)
      const state = sessionState.get(sessionId)
      check('A2:catalog-retained-dispatch', state.reasons.at(-1)?.kind === 'completed', state.reasons.at(-1) ?? {})
      const conversation = wire.filter(entry => entry.scenario === 'catalog-retention' && entry.conversation && entry.sessionId === sessionId)
      check('A2:catalog-retained-wire', conversation.length === 1 && conversation[0].model === probeModelId, {
        count: conversation.length,
        model: conversation[0]?.model ?? null,
      })
      const calls = await waitSessionCalls('catalog retention calls', sessionId, 1)
      check('A2:catalog-retained-call', calls.length === 1
        && calls[0].model === probeModelId
        && calls[0].outcome === 'ok', calls.map(summarizeCall))
      await handle.dispose()
      serverState.modelsStatus = 200
      return { sessionId, calls: calls.map(summarizeCall), conversation: conversation.map(stripWire) }
    })

    // ---------- A3: refusal observability, no retry ----------
    await scenario('refusal', async () => {
      const sessionId = `session-p2-refusal-${randomUUID()}`
      const handle = await createAgent(sessionId, probeModelId)
      await runTurn(sessionId, handle, 'p2 refusal turn', 1)
      const state = sessionState.get(sessionId)
      const reason = state.reasons.at(-1) ?? {}
      check('A3:mapped-failure', reason.kind === 'error' && reason.code === 'INVALID_REQUEST', reason)
      const conversation = wire.filter(entry => entry.scenario === 'refusal' && entry.conversation)
      check('A3:no-resubmission', conversation.length === 1, { count: conversation.length })
      check('A3:no-retry-events', state.retries === 0 && state.retryStarted === 0, {
        retries: state.retries,
        retryStarted: state.retryStarted,
      })
      const calls = await waitSessionCalls('refusal call', sessionId, 1)
        .catch(() => sessionCalls(sessionId))
      const record = calls.find(call => call.loop === true)
      check('A3:log-failure-fields', record?.outcome === 'error'
        && record?.failure?.code === 'INVALID_REQUEST'
        && record?.failure?.status === 400
        && record?.failure?.requestId === 'p2-reqid-refusal-1'
        && record?.failure?.class === 'refusal-suspect', record?.failure ?? {})
      check('A3:log-no-retry', record?.retry?.scheduled === false, record?.retry ?? {})
      check('A3:log-coordinates', record?.turn === 1 && record?.step === 1)
      const raw = readRawLog(logDir)
      check('A3:no-provider-code-claim', raw.includes('fresh_vision_patch_budget') === false)
      await handle.dispose()
      return { sessionId, call: record === undefined ? null : summarizeCall(record) }
    })

    // ---------- A9: 500, 500, 200 and a second normal turn ----------
    await scenario('retry', async () => {
      const sessionId = `session-p2-retry-${randomUUID()}`
      const handle = await createAgent(sessionId, probeModelId)
      await runTurn(sessionId, handle, 'p2 retry first turn', 1)
      await runTurn(sessionId, handle, 'p2 retry second turn', 2)
      const state = sessionState.get(sessionId)
      check('A9:two-turns', state.turns === 2, { turns: state.turns })
      check('A9:retry-events', state.retries === 2 && state.retryStarted === 2, {
        retries: state.retries,
        retryStarted: state.retryStarted,
      })
      const conversation = wire.filter(entry => entry.scenario === 'retry' && entry.conversation && entry.sessionId === sessionId)
      check('A9:four-http-attempts', conversation.length === 4, { count: conversation.length })
      const calls = await waitSessionCalls('retry calls', sessionId, 4)
        .catch(() => sessionCalls(sessionId))
      const loopCalls = calls.filter(record => record.loop === true).sort((left, right) => left.seq - right.seq)
      check('A9:four-call-records', loopCalls.length === 4, { count: loopCalls.length })
      check('A9:coordinates', loopCalls.length === 4
        && loopCalls[0].turn === 1 && loopCalls[0].step === 1
        && loopCalls[1].turn === 1 && loopCalls[1].step === 1
        && loopCalls[2].turn === 1 && loopCalls[2].step === 1
        && loopCalls[3].turn === 2 && loopCalls[3].step === 1, {
        coordinates: loopCalls.map(record => [record.turn, record.step]),
      })
      check('A9:outcomes', loopCalls.map(record => record.outcome).join(',') === 'error,error,ok,ok', {
        outcomes: loopCalls.map(record => record.outcome),
      })
      check('A9:request-ids', loopCalls[0]?.failure?.requestId === 'p2-reqid-retry-1'
        && loopCalls[1]?.failure?.requestId === 'p2-reqid-retry-2', {
        ids: loopCalls.map(record => record.failure?.requestId ?? null),
      })
      check('A9:retry-fields', loopCalls.length === 4
        && loopCalls[0].retry?.scheduled === true && loopCalls[0].retry?.started === false
        && loopCalls[1].retry?.scheduled === true && loopCalls[1].retry?.started === true
        && loopCalls[2].retry?.scheduled === false && loopCalls[2].retry?.started === true
        && loopCalls[3].retry?.scheduled === false && loopCalls[3].retry?.started === false, {
        retry: loopCalls.map(record => record.retry),
      })
      check('A9:no-retry-in-second-turn', loopCalls[3]?.retry?.scheduled === false && loopCalls[3]?.retry?.started === false)
      await handle.dispose()
      return { sessionId, calls: loopCalls.map(summarizeCall) }
    })

    // ---------- A6: log privacy, scope, mode ----------
    await scenario('log-hygiene', async () => {
      const raw = readRawLog(logDir)
      check('A6:no-prompt-canary', raw.includes('P2_PROMPT_CANARY_WIRE') === false)
      check('A6:no-output-canary', raw.includes('P2_OUTPUT_CANARY') === false)
      check('A6:no-provider-code', raw.includes('fresh_vision_patch_budget') === false)
      const parsed = readPluginRecords(logDir, startedAt)
      check('A6:record-kinds', parsed.every(record => ['call', 'failure', 'probe'].includes(record.kind)), {
        kinds: [...new Set(parsed.map(record => record.kind))],
      })
      check('A6:no-message-field', parsed.every(record => record.message === undefined && record.messages === undefined))
      const sessionIds = [...new Set(parsed.map(record => record.sessionId).filter(Boolean))]
      check('A6:allowlisted-sessions', sessionIds.every(sessionId => allowed.has(sessionId)), {
        count: sessionIds.length,
        outside: sessionIds.filter(sessionId => !allowed.has(sessionId)).length,
      })
      check('A6:probe-recorded', parsed.some(record => record.kind === 'probe' && record.probeSource === 'catalog'))
      const files = listLogFiles(logDir)
      const modes = files.map(name => statSync(join(logDir, name)).mode & 0o777)
      check('A6:file-mode-0600', modes.length > 0 && modes.every(mode => mode === 0o600), { modes })
      check('A6:dir-mode-0700', (statSync(logDir).mode & 0o777) === 0o700, { mode: statSync(logDir).mode & 0o777 })
      return {
        recordCount: parsed.length,
        files: files.length,
        sessionIds: sessionIds.length,
        kinds: [...new Set(parsed.map(record => record.kind))],
      }
    })

    const result = {
      generatedAt: nowIso(),
      startedAt,
      env: {
        node: process.versions.node ?? null,
        electron: process.versions.electron ?? null,
        profile: { name: profile.name, dir: profile.dir, installAnchor: profile.installAnchor },
        pluginHome: profile.home,
      },
      installedPackage: readInstalledPackage(profile.dir),
      anchor: identity,
      route: { id: route, providers: ctx.llm.listProviders() },
      scenes,
      wire: wire.map(stripWire),
      pluginLog: {
        dir: logDir,
        files: listLogFiles(logDir),
        records: readPluginRecords(logDir, startedAt).length,
      },
      checks,
      failures,
      acceptance: {
        A2: acceptance('A2'),
        A3: acceptance('A3'),
        A6: acceptance('A6'),
        A7: acceptance('A7'),
        A9: acceptance('A9'),
      },
      evidence: { eventsPath },
    }
    writeFileSync(join(evidenceDir, 'result.json'), JSON.stringify(result, null, 2))
    writeFileSync(join(evidenceDir, 'done.json'), JSON.stringify({
      doneAt: nowIso(),
      failures: failures.length,
      acceptance: result.acceptance,
    }, null, 2))
    rec({ kind: 'done', failures: failures.length, acceptance: result.acceptance })
  } finally {
    for (const handle of handles) {
      try { await handle.dispose() } catch { /* disposal best effort */ }
    }
    await closeServer()
  }
}

/** Start the fake server once; a second call is a no-op. */
function startServer(server, port, state) {
  if (state.listening) return Promise.resolve()
  return new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(port, '127.0.0.1', () => {
      state.listening = true
      resolve()
    })
  })
}

export function createFakeServer({ state, probeModelId, wire, rec }) {
  return http.createServer((req, res) => {
    // A test fixture must never crash the Host: every handler failure becomes
    // a recorded diagnostic and, when possible, a JSON 500 response.
    Promise.resolve()
      .then(() => handleFakeRequest(req, res, state, probeModelId, wire, rec))
      .catch((error) => {
        try {
          rec({ kind: 'fake-server-error', where: 'request', name: error?.name ?? null, code: error?.code ?? null })
        } catch {
          // Evidence is best effort.
        }
        try {
          if (!res.headersSent) {
            json(res, 500, { error: { type: 'api_error', message: 'p2 fake server internal error' } })
          } else {
            res.destroy()
          }
        } catch {
          // A closed socket has nothing left to answer.
        }
      })
  })
}

function json(res, status, body, headers = {}) {
  res.writeHead(status, { 'content-type': 'application/json', ...headers })
  res.end(JSON.stringify(body))
}

function sse(res, text, headers = {}, model = 'p2-fake-model') {
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store', ...headers })
  const send = event => res.write(`data: ${JSON.stringify(event)}\n\n`)
  send({
    type: 'message_start',
    message: {
      id: 'p2-msg',
      type: 'message',
      role: 'assistant',
      content: [],
      model,
      usage: { input_tokens: 12, output_tokens: 1, cache_read_input_tokens: 0 },
    },
  })
  send({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } })
  send({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } })
  send({ type: 'content_block_stop', index: 0 })
  send({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2, input_tokens: 12 } })
  send({ type: 'message_stop' })
  res.end()
}

async function readBody(req) {
  const chunks = []
  for await (const chunk of req) chunks.push(chunk)
  return Buffer.concat(chunks).toString('utf8')
}

const ALLOWED_WIRE_KEYS = new Set([
  'max_tokens', 'messages', 'model', 'output_config', 'stream', 'system', 'thinking', 'tools',
])

async function handleFakeRequest(req, res, state, probeModelId, wire, rec) {
  if (req.method === 'GET' && req.url === '/v1/models') {
    if (state.modelsStatus !== 200) {
      json(res, state.modelsStatus, { error: { type: 'api_error', message: 'p2 models temporarily unavailable' } })
      return
    }
    json(res, 200, {
      object: 'list',
      data: [{
        id: probeModelId,
        object: 'model',
        owned_by: 'ds41f',
        aliases: [],
        context_length: 1_048_576,
        max_output_tokens: 393_216,
        vision_admission: {
          fresh_workload_budget: { patches: 36_864, pixels: null },
          historical_images_require_paired_cache: true,
          implemented_total_tokens: 1_048_576,
        },
      }],
    })
    return
  }
  if (req.method === 'GET' && req.url === '/health') {
    const ready = state.health === 'ready'
    json(res, 200, {
      status: ready ? 'ready' : state.health === 'stopped' ? 'unavailable' : 'alive',
      process_alive: true,
      model_ready: ready,
      fatal_error: null,
      capabilities: {
        vision_admission: {
          fresh_workload_budget: { patches: 36_864, pixels: null },
          historical_images_require_paired_cache: true,
        },
      },
    })
    return
  }
  if (req.method !== 'POST' || typeof req.url !== 'string' || !req.url.startsWith('/v1/messages')) {
    json(res, 404, { error: { type: 'not_found', message: 'p2 fake server' } })
    return
  }

  const raw = await readBody(req)
  let body = null
  try { body = JSON.parse(raw) } catch { body = null }
  const conversation = Array.isArray(body?.tools) && body.tools.length > 0
  if (conversation) state.conversationAttempts += 1
  const attempt = conversation ? state.conversationAttempts : (state.titleSeq += 1)
  const requestId = conversation
    ? `p2-reqid-${state.scenario}-${attempt}`
    : `p2-reqid-title-${attempt}`
  const sessionId = req.headers['x-deepseek-harness-session-id']
  const keys = body === null ? null : Object.keys(body).sort()
  const summary = {
    scenario: state.scenario,
    conversation,
    attempt,
    requestId,
    sessionId: typeof sessionId === 'string' ? sessionId : null,
    path: req.url,
    bodyBytes: Buffer.byteLength(raw),
    keys,
    unknownKeys: keys === null ? [] : keys.filter(key => !ALLOWED_WIRE_KEYS.has(key)),
    model: body?.model ?? null,
    maxTokens: body?.max_tokens ?? null,
    thinkingType: body?.thinking?.type ?? null,
    effort: body?.output_config?.effort ?? null,
    messageCount: Array.isArray(body?.messages) ? body.messages.length : null,
    toolCount: Array.isArray(body?.tools) ? body.tools.length : 0,
    hasSystem: body?.system !== undefined,
    apiKeyHeaderPresent: req.headers['x-api-key'] !== undefined,
    authorizationHeaderPresent: req.headers.authorization !== undefined,
    anthropicVersion: req.headers['anthropic-version'] ?? null,
    sessionHeader: typeof sessionId === 'string' && sessionId.length > 0,
  }
  wire.push(summary)
  rec({ kind: 'wire-request', ...summary, keys: undefined })

  const headers = {
    'x-request-id': requestId,
    'x-ds41f-request-id': `p2-ds41f-${requestId}`,
  }
  if (!conversation) {
    sse(res, 'p2 title ok', headers, probeModelId)
    return
  }
  switch (state.scenario) {
    case 'refusal': {
      json(res, 400, {
        error: {
          code: 'fresh_vision_patch_budget',
          retryable: false,
          remediation: 'reduce the images in the conversation history, or start a new conversation with a text handoff',
          capacity: {
            image_count: 8,
            total_patches: 38_272,
            fresh_patches: 38_272,
            patch_budget: 36_864,
            restored_frontier: null,
          },
          cache_outcome: 'no_candidate',
          message: 'aggregate image patch budget exceeded (fresh Vision workload)',
          type: 'invalid_request_error',
          param: null,
        },
      }, headers)
      return
    }
    case 'retry': {
      if (attempt <= 2) {
        json(res, 500, { error: { type: 'api_error', message: 'p2 transient' } }, headers)
        return
      }
      sse(res, `p2 retry ok ${attempt}`, headers, probeModelId)
      return
    }
    default: {
      sse(res, 'P2_OUTPUT_CANARY', headers, probeModelId)
    }
  }
}

function waitFor(label, predicate, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  return new Promise((resolve, reject) => {
    const tick = () => {
      let value
      try {
        value = predicate()
      } catch (error) {
        reject(new Error(`${label}: ${error?.message ?? error}`))
        return
      }
      if (value) {
        resolve(value)
        return
      }
      if (Date.now() >= deadline) {
        reject(new Error(`timeout after ${timeoutMs}ms waiting for ${label}`))
        return
      }
      setTimeout(tick, 100)
    }
    tick()
  })
}

function listLogFiles(logDir) {
  try {
    return readdirSync(logDir).filter(name => /^attempts-.*\.jsonl$/u.test(name)).sort()
  } catch {
    return []
  }
}

function readPluginRecords(logDir, startedAt) {
  const records = []
  for (const name of listLogFiles(logDir)) {
    let text
    try { text = readFileSync(join(logDir, name), 'utf8') } catch { continue }
    for (const line of text.split('\n')) {
      if (line.length === 0) continue
      try {
        const record = JSON.parse(line)
        if (typeof record.ts === 'string' && record.ts >= startedAt) records.push(record)
      } catch {
        // A partial trailing line is ignored.
      }
    }
  }
  return records
}

function readRawLog(logDir) {
  let text = ''
  for (const name of listLogFiles(logDir)) {
    try { text += readFileSync(join(logDir, name), 'utf8') } catch { /* skip */ }
  }
  return text
}

function stripWire(entry) {
  return {
    scenario: entry.scenario,
    conversation: entry.conversation,
    attempt: entry.attempt,
    requestId: entry.requestId,
    sessionId: entry.sessionId,
    keys: entry.keys,
    unknownKeys: entry.unknownKeys,
    model: entry.model,
    maxTokens: entry.maxTokens,
    thinkingType: entry.thinkingType,
    effort: entry.effort,
    messageCount: entry.messageCount,
    toolCount: entry.toolCount,
    hasSystem: entry.hasSystem,
    apiKeyHeaderPresent: entry.apiKeyHeaderPresent,
    authorizationHeaderPresent: entry.authorizationHeaderPresent,
    anthropicVersion: entry.anthropicVersion,
    sessionHeader: entry.sessionHeader,
  }
}

function readInstalledPackage(profileDir) {
  try {
    const path = join(profileDir, 'node_modules', 'dsh-ds41f-mlx', 'package.json')
    const parsed = JSON.parse(readFileSync(path, 'utf8'))
    return { name: parsed.name ?? null, version: parsed.version ?? null, path }
  } catch (error) {
    return { error: safe(error, 200) }
  }
}

async function loadAnchor(ctx) {
  const anchorPath = ctx.profileContext?.installAnchor
  if (typeof anchorPath !== 'string') throw new Error('harness: installAnchor unavailable')
  const requireFromAnchor = createRequire(anchorPath)
  const resolveEntry = (name) => {
    const packageJsonPath = requireFromAnchor.resolve(`${name}/package.json`)
    return join(dirname(packageJsonPath), 'lib', 'index.js')
  }
  const deepseek = await import(pathToFileURL(resolveEntry('@deepseek-ai/dsh-llm-deepseek')).href)
  const llm = await import(pathToFileURL(resolveEntry('@deepseek-ai/dsh-llm')).href)
  const versions = {}
  for (const name of ['@deepseek-ai/dsh-llm-deepseek', '@deepseek-ai/dsh-llm']) {
    try {
      versions[name] = JSON.parse(readFileSync(requireFromAnchor.resolve(`${name}/package.json`), 'utf8')).version ?? null
    } catch {
      versions[name] = null
    }
  }
  return {
    llm,
    deepseek,
    versions,
    anchorPath,
    identity: {
      adapterExtendsHostLlmAdapter: deepseek.DeepSeekAdapter.prototype instanceof llm.LlmAdapter,
    },
  }
}
