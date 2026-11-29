/**
 * P5: one real Runtime call that the Runtime rejects non-2xx before generation.
 * The plugin's log requestId must equal the Runtime Projection failure record.
 */
import { appendFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID } from 'node:crypto'

const WORKSPACE = '/Volumes/SDXC-512/ds41f-mlx'
export const inject = ['llm', 'agents']

function nowIso() { return new Date().toISOString() }
function safe(error, max = 800) { return String(error?.stack ?? error?.message ?? error).slice(0, max) }

export function apply(ctx, config) {
  void run(ctx, config).catch((error) => {
    try {
      mkdirSync(config.evidenceDir, { recursive: true })
      writeFileSync(join(config.evidenceDir, 'fatal.json'), JSON.stringify({ at: nowIso(), error: safe(error, 4000) }, null, 2))
      writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({ doneAt: nowIso(), fatal: true }, null, 2))
    } catch { /* best effort */ }
  })
}

async function run(ctx, config) {
  const startedAt = nowIso()
  mkdirSync(config.evidenceDir, { recursive: true })
  const eventsPath = join(config.evidenceDir, `events-${Date.now()}.jsonl`)
  const rec = (entry) => appendFileSync(eventsPath, `${JSON.stringify({ ts: nowIso(), ...entry })}\n`)
  const sessions = new Map()
  const checks = []
  const failures = []
  const check = (name, pass, detail) => {
    checks.push({ name, pass: pass === true, ...detail === undefined ? {} : { detail } })
    if (pass !== true) failures.push({ name, ...detail === undefined ? {} : { detail } })
  }

  const anchor = await loadAnchor(ctx)
  rec({ kind: 'start', startedAt })
  await waitFor('route', () => ctx.llm.listProviders().some(provider => provider.id === config.route), 30_000)
  await ctx.llm.listModels(config.route)
  const attachments = ctx.get('attachments')
  if (attachments === undefined) throw new Error('attachments service unavailable')
  const manifest = JSON.parse(readFileSync(join(config.imageDir, 'manifest.json'), 'utf8'))
  const images = manifest.images.slice(0, 8).map(entry => ({
    data: new Uint8Array(readFileSync(join(config.imageDir, entry.file))),
  }))
  const refs = await attachments.saveImages(images.map((image) => {
    return { data: image.data, mediaType: 'image/png' }
  }))
  rec({ kind: 'attachments', count: refs.length })

  const sessionId = `session-p5-${randomUUID()}`
  const state = { reason: null, retries: 0, offloads: 0, attempts: 0, messages: 0 }
  sessions.set(sessionId, state)
  ctx.on('session/event', (session, event) => {
    if (String(session?.id) !== sessionId) return
    if (event.type === 'llm/retry') state.retries += 1
    if (event.type === 'image/offload') state.offloads += 1
    if (event.type === 'assistant/attempt') state.attempts += 1
    if (event.type === 'assistant/message') state.messages += 1
    if (event.type === 'turn/end') {
      state.reason = {
        kind: event.data.reason?.kind ?? null,
        code: event.data.reason?.error?.code ?? null,
        status: event.data.reason?.error?.status ?? null,
        requestId: event.data.reason?.error?.requestId ?? null,
      }
    }
  })

  const agent = await ctx.agents.create({
    sessionId,
    meta: { cwd: WORKSPACE },
    agentOptions: { provider: config.route, model: config.modelId, maxTokens: 8, reasoningEffort: 'off' },
    signal: AbortSignal.timeout(120_000),
  })
  try {
    agent.agent.followup(anchor.llm.createUserMessage({
      content: [
        { type: 'text', text: 'P5 non-2xx request-id correlation probe; reply with OK.' },
        ...refs.map(attachment => ({ type: 'image', attachment })),
      ],
      source: { kind: 'user' },
    }))
    await waitFor('turn end', () => state.reason !== null, 120_000)
    try { await agent.agent.whenIdle() } catch { /* idle */ }
    const calls = readPluginCalls(config.pluginLogDir, startedAt)
    const failureCall = calls.find(record => record.failure?.requestId !== undefined
      && record.failure?.requestId !== null) ?? calls.find(record => record.failure !== null)
    const status = await fetch(config.statusURL, { signal: AbortSignal.timeout(5_000) }).then(response => response.json())
    const runtimeFailure = (status.failures ?? []).find(failure => failure.request_id === failureCall?.failure?.requestId) ?? null
    const result = {
      generatedAt: nowIso(),
      startedAt,
      sessionId,
      reason: state.reason,
      retries: state.retries,
      offloads: state.offloads,
      attempts: state.attempts,
      messages: state.messages,
      calls,
      runtimeFailure,
      runtimeStatusSample: { failures: (status.failures ?? []).slice(-3), state: status.state },
      checks,
      failures,
    }
    rec({ kind: 'result', reason: state.reason, calls, runtimeFailure })
    check('P5:failure', state.reason?.kind === 'error', state.reason)
    check('P5:status-400', state.reason?.status === 400, { status: state.reason?.status ?? null })
    check('P5:request-id', typeof state.reason?.requestId === 'string' && state.reason.requestId.length > 0, {
      requestId: state.reason?.requestId ?? null,
    })
    check('P5:one-call', calls.length >= 1, { calls: calls.length })
    check('P5:no-retry', state.retries === 0, { retries: state.retries })
    check('P5:no-offload', state.offloads === 0, { offloads: state.offloads })
    check('P5:log-id-matches-failure', failureCall !== undefined
      && failureCall.failure?.requestId === state.reason?.requestId, {
      logRequestId: failureCall?.failure?.requestId ?? null,
      reasonRequestId: state.reason?.requestId ?? null,
    })
    check('P5:runtime-failure', runtimeFailure !== null, { runtimeFailure })
    writeFileSync(join(config.evidenceDir, 'result.json'), JSON.stringify(result, null, 2))
    writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({ doneAt: nowIso(), failures: failures.length }, null, 2))
    rec({ kind: 'done', failures: failures.length })
  } finally {
    await agent.dispose().catch(() => {})
  }
}

function readPluginCalls(dir, startedAt) {
  const files = readdirSync(dir).filter(name => name.endsWith('.jsonl')).sort()
  const records = []
  for (const name of files) {
    for (const line of readFileSync(join(dir, name), 'utf8').split('\n')) {
      if (!line.trim()) continue
      try {
        const record = JSON.parse(line)
        if (record.kind === 'call' && (record.ts ?? '') >= startedAt) records.push(record)
      } catch { /* skip malformed */ }
    }
  }
  return records
}

function waitFor(label, predicate, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  return new Promise((resolve, reject) => {
    const tick = async () => {
      let value
      try { value = await predicate() } catch (error) { reject(error); return }
      if (value) { resolve(true); return }
      if (Date.now() >= deadline) { reject(new Error(`timeout waiting for ${label}`)); return }
      setTimeout(tick, 200)
    }
    tick()
  })
}

async function loadAnchor(ctx) {
  const anchorPath = ctx.profileContext?.installAnchor
  if (typeof anchorPath !== 'string') throw new Error('installAnchor unavailable')
  const requireFromAnchor = createRequire(anchorPath)
  const packageJsonPath = requireFromAnchor.resolve('@deepseek-ai/dsh-llm/package.json')
  const llm = await import(pathToFileURL(join(dirname(packageJsonPath), 'lib', 'index.js')).href)
  return { llm }
}
