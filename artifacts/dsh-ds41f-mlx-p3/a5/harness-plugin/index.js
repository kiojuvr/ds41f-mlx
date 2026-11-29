/**
 * Disposable A5 harness for dsh-ds41f-mlx against the real ds41f-mlx Runtime.
 *
 * It saves synthetic PNGs as durable attachments, sends image blocks directly
 * through Harness agents on the ds41f-mlx route, and checks the record-only
 * estimator against real Runtime behavior. It stores no prompt, model output or
 * image bytes in evidence: only session ids, counts, outcomes and estimator
 * arithmetic are written.
 */
import { createRequire } from 'node:module'
import { mkdirSync, readFileSync, readdirSync, writeFileSync, appendFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID } from 'node:crypto'

export const inject = ['llm', 'agents', 'systemPrompt']

const TURN_TIMEOUT_MS = 15 * 60_000
const PROBE_TIMEOUT_MS = 15_000

function safe(error, max = 800) {
  return String(error?.stack ?? error?.message ?? error).slice(0, max)
}

function nowIso() {
  return new Date().toISOString()
}

/** Failures present after but not before one Runtime status sample. */
export function selectNewFailures(before, after) {
  const seen = new Set((before?.failures ?? []).map(failure => failure.request_id))
  return (after?.failures ?? []).filter(failure => !seen.has(failure.request_id))
}

/** The exact cold refusal shape A5(c) must observe, not any historical failure. */
export function isExpectedCapacityFailure(failure) {
  return failure?.rejection_code === 'fresh_vision_patch_budget'
    && failure?.stage === 'fresh_vision_workload'
    && failure?.category === 'capacity_rejection'
    && failure?.cache_outcome === 'no_candidate'
    && failure?.capacity?.covered_images === 0
    && failure?.capacity?.fresh_patches === 38_272
    && failure?.capacity?.patch_budget === 36_864
}

function waitFor(label, predicate, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  return new Promise((resolve, reject) => {
    const tick = () => {
      let value
      try { value = predicate() } catch (error) {
        reject(new Error(`${label}: ${error?.message ?? error}`))
        return
      }
      if (value) { resolve(value); return }
      if (Date.now() >= deadline) { reject(new Error(`timeout waiting for ${label}`)); return }
      setTimeout(tick, 250)
    }
    tick()
  })
}

export function apply(ctx, config) {
  void run(ctx, config).catch((error) => {
    try {
      mkdirSync(config.evidenceDir, { recursive: true })
      writeFileSync(join(config.evidenceDir, 'fatal.json'), JSON.stringify({ at: nowIso(), error: safe(error, 4000) }, null, 2))
      writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({ doneAt: nowIso(), fatal: true }, null, 2))
    } catch {
      // Evidence is best effort.
    }
  })
}

async function run(ctx, config) {
  const startedAt = nowIso()
  mkdirSync(config.evidenceDir, { recursive: true })
  mkdirSync(config.altCwd, { recursive: true })
  const eventsPath = join(config.evidenceDir, `events-${Date.now()}.jsonl`)
  const records = []
  const rec = (entry) => {
    const row = { ts: nowIso(), ...entry }
    records.push(row)
    try { appendFileSync(eventsPath, `${JSON.stringify(row)}\n`) } catch { /* evidence only */ }
    return row
  }

  const anchor = await loadAnchor(ctx)
  const allowed = new Set()
  const sessions = new Map()
  const handles = []
  const checks = []
  const failures = []
  const check = (name, pass, detail) => {
    checks.push({ name, pass: pass === true, ...detail === undefined ? {} : { detail } })
    if (pass !== true) failures.push({ name, ...detail === undefined ? {} : { detail } })
  }

  rec({ kind: 'start', startedAt, config: { route: config.route, modelId: config.modelId, imageDir: config.imageDir } })

  await waitFor('route registration', () => ctx.llm.listProviders().some(provider => provider.id === config.route), 20_000)
  const models = await ctx.llm.listModels(config.route)
  const model = config.modelId || models[0]?.id
  if (typeof model !== 'string' || model.length === 0) throw new Error('no model advertised by the route')
  rec({ kind: 'route', model, providers: ctx.llm.listProviders(), models: models.map(entry => entry.id) })

  const attachments = ctx.get('attachments')
  if (attachments === undefined) throw new Error('attachments service unavailable')
  const manifest = JSON.parse(readFileSync(join(config.imageDir, 'manifest.json'), 'utf8'))
  const images = manifest.images.map((entry) => ({
    ...entry,
    data: new Uint8Array(readFileSync(join(config.imageDir, entry.file))),
  }))
  const refs = await attachments.saveImages(images.map(image => ({
    data: image.data,
    mediaType: 'image/png',
    name: image.file,
  })))
  rec({
    kind: 'attachments',
    count: refs.length,
    bytes: images.reduce((sum, image) => sum + image.bytes, 0),
    dimensions: images.map(image => [image.width, image.height]),
  })

  ctx.on('session/event', (session, event) => {
    try {
      const sessionId = String(session.id)
      if (!allowed.has(sessionId)) return
      const state = sessions.get(sessionId)
      const data = event?.data ?? {}
      if (event.type === 'llm/retry') state.retries += 1
      if (event.type === 'llm/retry-started') state.retryStarted += 1
      if (event.type === 'image/offload') state.offloads += 1
      if (event.type === 'system/message') {
        const content = data.message?.content
        if (Array.isArray(content)) {
          state.systemChars += content.reduce((sum, block) => sum + (typeof block?.text === 'string' ? block.text.length : 0), 0)
        }
      }
      if (event.type === 'assistant/attempt') state.assistantAttempts += 1
      if (event.type === 'assistant/message') {
        state.assistantMessages += 1
        state.cacheRead = data.usage?.cacheReadTokens ?? state.cacheRead
        state.inputTokens = data.usage?.inputTokens ?? state.inputTokens
        state.outputTokens = data.usage?.outputTokens ?? state.outputTokens
      }
      if (event.type === 'turn/end') {
        state.turns += 1
        const message = data.reason?.error?.message
        state.reasons.push({
          kind: data.reason?.kind ?? null,
          code: data.reason?.error?.code ?? null,
          messageRemedy: typeof message === 'string'
            && (message.includes('reduce the images') || message.includes('new conversation')),
        })
      }
      rec({
        kind: 'session-event',
        sessionId,
        type: event.type,
        turn: Number.isInteger(data.turn) ? data.turn : null,
        step: Number.isInteger(data.step) ? data.step : null,
        reasonKind: data.reason?.kind ?? null,
        reasonCode: data.reason?.error?.code ?? null,
        cacheRead: data.usage?.cacheReadTokens ?? null,
      })
    } catch (error) {
      try { rec({ kind: 'harness-error', where: 'session/event', error: safe(error, 200) }) } catch { /* evidence only */ }
    }
  })

  ctx.effect(() => () => {
    for (const handle of handles) void handle.dispose().catch(() => {})
  }, 'a5-harness: dispose agents')

  const createAgent = async (sessionId, cwd) => {
    allowed.add(sessionId)
    sessions.set(sessionId, {
      turns: 0,
      retries: 0,
      retryStarted: 0,
      assistantAttempts: 0,
      assistantMessages: 0,
      cacheRead: null,
      systemChars: 0,
      offloads: 0,
      inputTokens: null,
      outputTokens: null,
      reasons: [],
    })
    const handle = await ctx.agents.create({
      sessionId,
      meta: { cwd },
      agentOptions: { provider: config.route, model, maxTokens: 8, reasoningEffort: 'off' },
      signal: AbortSignal.timeout(TURN_TIMEOUT_MS),
    })
    handles.push(handle)
    return handle
  }

  const forkAgent = async (sourceHandle, sessionId, cwd) => {
    allowed.add(sessionId)
    sessions.set(sessionId, {
      turns: 0,
      retries: 0,
      retryStarted: 0,
      assistantAttempts: 0,
      assistantMessages: 0,
      cacheRead: null,
      systemChars: 0,
      offloads: 0,
      inputTokens: null,
      outputTokens: null,
      reasons: [],
    })
    const source = sourceHandle.agent.session
    const events = source.snapshotEvents()
    const handle = await ctx.agents.create({
      sessionId,
      meta: { cwd, parentSession: source.id, isSeeded: true },
      inheritedEventCount: events.length,
      seed: events,
      agentOptions: { provider: config.route, model, maxTokens: 8, reasoningEffort: 'off' },
      signal: AbortSignal.timeout(TURN_TIMEOUT_MS),
    })
    handles.push(handle)
    return handle
  }

  const seedAgent = async (seed, sessionId, cwd, parentSession) => {
    allowed.add(sessionId)
    sessions.set(sessionId, {
      turns: 0,
      retries: 0,
      retryStarted: 0,
      assistantAttempts: 0,
      assistantMessages: 0,
      cacheRead: null,
      systemChars: 0,
      offloads: 0,
      inputTokens: null,
      outputTokens: null,
      reasons: [],
    })
    const handle = await ctx.agents.create({
      sessionId,
      meta: { cwd, ...parentSession === undefined ? {} : { parentSession, isSeeded: true } },
      inheritedEventCount: seed.length,
      seed,
      agentOptions: { provider: config.route, model, maxTokens: 8, reasoningEffort: 'off' },
      signal: AbortSignal.timeout(TURN_TIMEOUT_MS),
    })
    handles.push(handle)
    return handle
  }

  const waitTurn = async (sessionId, target) => {
    await waitFor(`turn ${target} of ${sessionId}`, () => (sessions.get(sessionId)?.turns ?? 0) >= target, TURN_TIMEOUT_MS)
    const state = sessions.get(sessionId)
    return state.reasons.at(-1) ?? {}
  }

  const message = (text, imageRefs) => anchor.llm.createUserMessage({
    content: [
      { type: 'text', text },
      ...imageRefs.map(attachment => ({ type: 'image', attachment })),
    ],
    source: { kind: 'user' },
  })

  const follow = async (handle, sessionId, text, imageRefs, targetTurn) => {
    handle.agent.followup(message(text, imageRefs))
    const reason = await waitTurn(sessionId, targetTurn)
    try { await handle.agent.whenIdle() } catch { /* idle */ }
    return reason
  }

  const withSystemSection = async (text, body) => {
    const dispose = ctx.systemPrompt.section({ name: 'a5:system-change', order: 9_999, text })
    try {
      return await body()
    } finally {
      dispose()
    }
  }

  const sessionCalls = (sessionId) => readPluginRecords(config.pluginLogDir, startedAt)
    .filter(record => record.kind === 'call' && record.loop === true && record.sessionId === sessionId)

  const waitCalls = async (sessionId, count) => {
    await waitFor(`calls of ${sessionId}`, () => sessionCalls(sessionId).length >= count, PROBE_TIMEOUT_MS)
    return sessionCalls(sessionId)
  }

  const scenario = {}
  try {
    // A5(a): one warm same-session follow-up with a text-only second turn.
    const warmId = `session-a5-warm-${randomUUID()}`
    const warm = await createAgent(warmId, '/Volumes/SDXC-512/ds41f-mlx')
    const warm1 = await follow(warm, warmId, 'A5 warm first turn: reply with OK.', [refs[0]], 1)
    const warm2 = await follow(warm, warmId, 'A5 warm second turn: reply with OK.', [], 2)
    const warmCalls = await waitCalls(warmId, 2)
    scenario.warm = {
      sessionId: warmId,
      turn1: warm1,
      turn2: warm2,
      calls: warmCalls.map(summarizeCall),
    }
    check('A5a:two-turns', warm1.kind === 'completed' && warm2.kind === 'completed', { turn1: warm1, turn2: warm2 })
    check('A5a:cache-read', (warmCalls[1]?.usage?.cacheRead ?? 0) > 0, { cacheRead: warmCalls[1]?.usage?.cacheRead ?? null })
    check('A5a:shape-after-history', warmCalls[1]?.requestShapeChanged === true, { field: warmCalls[1]?.requestShapeChanged ?? null })
    await warm.dispose()

    // A5(b): fork the seven-image session, then append one new image in the
    // child. The seven become historical and only the new image is fresh; the
    // estimator still records the whole history's 38,272-patch total.
    const warmSevenId = `session-a5-seven-${randomUUID()}`
    const warmSeven = await createAgent(warmSevenId, '/Volumes/SDXC-512/ds41f-mlx')
    const seven = await follow(warmSeven, warmSevenId, 'A5 seven-image prefix: reply with OK.', refs.slice(0, 7), 1)
    const crossId = `session-a5-cross-${randomUUID()}`
    const cross = await forkAgent(warmSeven, crossId, '/Volumes/SDXC-512/ds41f-mlx')
    const crossReason = await follow(cross, crossId, 'A5 one new image after the inherited prefix: reply with OK.', [refs[7]], 1)
    const crossCalls = await waitCalls(crossId, 1)
    scenario.crossSession = {
      warmSessionId: warmSevenId,
      warmReason: seven,
      sessionId: crossId,
      reason: crossReason,
      calls: crossCalls.map(summarizeCall),
    }
    check('A5b:warm-seven-completed', seven.kind === 'completed', seven)
    check('A5b:cross-completed', crossReason.kind === 'completed', crossReason)
    check('A5b:estimator-over-budget', crossCalls[0]?.estimator?.totalPatches === 38_272
      && crossCalls[0]?.estimator?.overBudget === true, {
      totalPatches: crossCalls[0]?.estimator?.totalPatches ?? null,
      overBudget: crossCalls[0]?.estimator?.overBudget ?? null,
    })
    check('A5b:no-failure', crossCalls[0]?.failure === null, { failure: crossCalls[0]?.failure ?? null })
    check('A5b:cache-restored', (crossCalls[0]?.usage?.cacheRead ?? 0) > 0, { cacheRead: crossCalls[0]?.usage?.cacheRead ?? null })

    // A5(c): fork the eight-image child with a different cwd (different system
    // prompt), then send a text-only turn. All eight images are historical and
    // the cache lookup misses, so the Runtime's capacity refusal is exercised.
    const coldId = `session-a5-cold-${randomUUID()}`
    const coldSeed = structuredClone(cross.agent.session.snapshotEvents())
    let coldImageIndex = 8
    let coldSeedImages = 0
    for (const event of coldSeed) {
      const containers = []
      if (Array.isArray(event?.data?.content)) containers.push(event.data.content)
      if (Array.isArray(event?.data?.message?.content)) containers.push(event.data.message.content)
      for (const content of containers) {
        for (const block of content) {
          if (block?.type !== 'image') continue
          coldSeedImages += 1
          const replacement = refs[coldImageIndex]
          if (replacement === undefined) throw new Error('not enough cold images')
          block.attachment = replacement
          coldImageIndex += 1
        }
      }
    }
    rec({ kind: 'cold-seed', events: coldSeed.length, images: coldSeedImages, replaced: coldImageIndex - 8 })
    const cold = await seedAgent(coldSeed, coldId, '/Volumes/SDXC-512/ds41f-mlx', cross.agent.session.id)
    const statusBefore = await runtimeStatus()
    const coldReason = await follow(cold, coldId, 'A5 cold eight-image history: reply with OK.', [], 1)
    const coldCalls = await waitCalls(coldId, 1)
    const coldState = sessions.get(coldId)
    const statusAfter = await runtimeStatus()
    const newFailures = selectNewFailures(statusBefore.body, statusAfter.body)
    scenario.cold = {
      sessionId: coldId,
      reason: coldReason,
      calls: coldCalls.map(summarizeCall),
      retries: coldState.retries,
      retryStarted: coldState.retryStarted,
      offloads: coldState.offloads,
      runtimeStatusBefore: statusBefore,
      runtimeStatusAfter: statusAfter,
      newFailures,
    }
    check('A5c:refused', coldReason.kind === 'error' && coldReason.code === 'INVALID_REQUEST', coldReason)
    check('A5c:remedy', coldReason.messageRemedy === true, { messageRemedy: coldReason.messageRemedy ?? null })
    check('A5c:one-call', coldCalls.length === 1, { calls: coldCalls.length })
    check('A5c:mapped-refusal', coldCalls[0]?.failure?.code === 'INVALID_REQUEST'
      && coldCalls[0]?.failure?.class === 'refusal-suspect', { failure: coldCalls[0]?.failure ?? null })
    check('A5c:estimator-over-budget', coldCalls[0]?.estimator?.totalPatches === 38_272
      && coldCalls[0]?.estimator?.overBudget === true, {
      totalPatches: coldCalls[0]?.estimator?.totalPatches ?? null,
      overBudget: coldCalls[0]?.estimator?.overBudget ?? null,
    })
    check('A5c:no-retry', coldState.retries === 0 && coldState.retryStarted === 0, {
      retries: coldState.retries,
      retryStarted: coldState.retryStarted,
    })
    check('A5c:no-offload', coldState.offloads === 0, { offloads: coldState.offloads })
    check('A5c:new-runtime-failure', newFailures.length === 1, {
      count: newFailures.length,
      requestIds: newFailures.map(failure => failure.request_id),
    })
    check('A5c:exact-runtime-code', newFailures.length === 1 && isExpectedCapacityFailure(newFailures[0]), {
      fields: newFailures.length === 1 ? {
        rejection_code: newFailures[0].rejection_code,
        covered_images: newFailures[0].capacity?.covered_images ?? null,
        fresh_patches: newFailures[0].capacity?.fresh_patches ?? null,
        patch_budget: newFailures[0].capacity?.patch_budget ?? null,
        cache_outcome: newFailures[0].cache_outcome ?? null,
      } : null,
    })
    await cold.dispose()
    await cross.dispose()
    await warmSeven.dispose()

    // A5(d): a different cwd changes the generated system prompt; the request
    // must be accepted. Structural change recording is checked separately in
    // A5(a)'s second call and must not be used as system-content proof.
    const altId = `session-a5-alt-${randomUUID()}`
    const alt = await createAgent(altId, config.altCwd)
    const altReason = await withSystemSection(
      'A5 ALTERNATE SYSTEM PROMPT: this prompt intentionally differs from the warm session.',
      () => follow(alt, altId, 'A5 alternate system prompt: reply with OK.', [refs[0]], 1),
    )
    const altCalls = await waitCalls(altId, 1)
    scenario.systemAlt = {
      sessionId: altId,
      cwd: config.altCwd,
      reason: altReason,
      calls: altCalls.map(summarizeCall),
    }
    const warmSystemChars = sessions.get(warmId)?.systemChars ?? 0
    const altSystemChars = sessions.get(altId)?.systemChars ?? 0
    check('A5d:changed-system-accepted', altReason.kind === 'completed', altReason)
    check('A5d:system-shape-differs', altSystemChars !== warmSystemChars, {
      warmSystemChars,
      altSystemChars,
    })
    check('A5d:first-call-no-shape-claim', altCalls[0]?.requestShapeChanged === false, {
      requestShapeChanged: altCalls[0]?.requestShapeChanged ?? null,
    })
    await alt.dispose()

    const result = {
      generatedAt: nowIso(),
      startedAt,
      env: {
        node: process.versions.node ?? null,
        electron: process.versions.electron ?? null,
        profile: ctx.profileContext === undefined ? null : {
          name: ctx.profileContext.name,
          dir: ctx.profileContext.dir,
          home: ctx.profileContext.home,
        },
      },
      route: config.route,
      model,
      imageManifest: manifest.images,
      scenarios: scenario,
      checks,
      failures,
      acceptance: {
        A5a: checks.filter(entry => entry.name.startsWith('A5a:')).every(entry => entry.pass),
        A5b: checks.filter(entry => entry.name.startsWith('A5b:')).every(entry => entry.pass),
        A5c: checks.filter(entry => entry.name.startsWith('A5c:')).every(entry => entry.pass),
        A5d: checks.filter(entry => entry.name.startsWith('A5d:')).every(entry => entry.pass),
      },
      pluginLog: { dir: config.pluginLogDir, files: listLogFiles(config.pluginLogDir) },
    }
    writeFileSync(join(config.evidenceDir, 'result.json'), JSON.stringify(result, null, 2))
    writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({
      doneAt: nowIso(), failures: failures.length, acceptance: result.acceptance,
    }, null, 2))
    rec({ kind: 'done', failures: failures.length, acceptance: result.acceptance })
  } finally {
    for (const handle of handles) {
      try { await handle.dispose() } catch { /* disposal best effort */ }
    }
  }
}

function summarizeCall(record) {
  return {
    seq: record.seq,
    turn: record.turn,
    step: record.step,
    outcome: record.outcome,
    failure: record.failure,
    usage: record.usage,
    requestShapeChanged: record.requestShapeChanged ?? null,
    estimator: record.estimator === undefined ? null : {
      imageCount: record.estimator.imageCount,
      attachmentBytes: record.estimator.attachmentBytes,
      totalPatches: record.estimator.totalPatches,
      budgetPatches: record.estimator.budgetPatches,
      overBudget: record.estimator.overBudget,
      unresolvedImageCount: record.estimator.unresolvedImageCount,
      incomplete: record.estimator.incomplete,
      images: Math.min(record.estimator.images?.length ?? 0, 8),
      imagesTruncated: record.estimator.imagesTruncated ?? false,
    },
    retry: record.retry,
  }
}

function listLogFiles(logDir) {
  try { return readdirSync(logDir).filter(name => /^attempts-.*\.jsonl$/u.test(name)).sort() } catch { return [] }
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
      } catch { /* partial line */ }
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

async function runtimeStatus() {
  try {
    const response = await fetch('http://127.0.0.1:18441/ds41f/status', { signal: AbortSignal.timeout(5_000) })
    if (!response.ok) return { http: response.status, body: null }
    return { http: response.status, body: await response.json() }
  } catch (error) {
    return { http: null, body: null, error: String(error?.message ?? error).slice(0, 200) }
  }
}

async function loadAnchor(ctx) {
  const anchorPath = ctx.profileContext?.installAnchor
  if (typeof anchorPath !== 'string') throw new Error('installAnchor unavailable')
  const requireFromAnchor = createRequire(anchorPath)
  const resolveEntry = (name) => {
    const packageJsonPath = requireFromAnchor.resolve(`${name}/package.json`)
    return join(dirname(packageJsonPath), 'lib', 'index.js')
  }
  const llm = await import(pathToFileURL(resolveEntry('@deepseek-ai/dsh-llm')).href)
  return { llm }
}
