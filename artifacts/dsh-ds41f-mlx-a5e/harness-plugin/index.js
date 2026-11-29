/** A5(e): add a tool and change the system prompt mid-session on the real route. */
import { appendFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID } from 'node:crypto'

const WORKSPACE = '/Volumes/SDXC-512/ds41f-mlx'
export const inject = ['llm', 'agents', 'systemPrompt', 'tools']

function nowIso() { return new Date().toISOString() }
function safe(error, max = 1000) { return String(error?.stack ?? error?.message ?? error).slice(0, max) }

export function apply(ctx, config) {
  void run(ctx, config).catch((error) => {
    try {
      mkdirSync(config.evidenceDir, { recursive: true })
      writeFileSync(join(config.evidenceDir, 'fatal.json'), JSON.stringify({ at: nowIso(), error: safe(error, 5000) }, null, 2))
      writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({ doneAt: nowIso(), fatal: true }, null, 2))
    } catch { /* best effort */ }
  })
}

async function run(ctx, config) {
  const startedAt = nowIso()
  mkdirSync(config.evidenceDir, { recursive: true })
  const eventsPath = join(config.evidenceDir, `events-${Date.now()}.jsonl`)
  const rec = (entry) => appendFileSync(eventsPath, `${JSON.stringify({ ts: nowIso(), ...entry })}\n`)
  const anchor = await loadAnchor(ctx)
  const sessionId = `session-a5e-${randomUUID()}`
  const state = { turns: 0, reasons: [], systemChars: [], toolCalls: 0, toolResults: 0, eventTypes: [], retries: 0, offloads: 0 }
  const checks = []
  const failures = []
  const check = (name, pass, detail) => {
    checks.push({ name, pass: pass === true, ...detail === undefined ? {} : { detail } })
    if (pass !== true) failures.push({ name, ...detail === undefined ? {} : { detail } })
  }

  ctx.on('session/event', (session, event) => {
    try {
      if (String(session?.id) !== sessionId) return
      const data = event?.data ?? {}
      if (event.type === 'turn/end') {
        state.turns += 1
        state.reasons.push({
          kind: data.reason?.kind ?? null,
          code: data.reason?.error?.code ?? null,
          status: data.reason?.error?.status ?? null,
        })
      }
      if (event.type === 'system/message') {
        const content = data.message?.content ?? data.content ?? []
        const chars = Array.isArray(content)
          ? content.reduce((sum, block) => sum + (typeof block?.text === 'string' ? block.text.length : 0), 0)
          : 0
        state.systemChars.push(chars)
      }
      if (event.type === 'tool/result') state.toolResults += 1
      if (event.type === 'llm/retry') state.retries += 1
      if (event.type === 'image/offload') state.offloads += 1
      if (state.eventTypes.length < 40) state.eventTypes.push(event.type)
    } catch { /* observation only */ }
  })

  rec({ kind: 'start', startedAt })
  await waitFor('route', () => ctx.llm.listProviders().some(provider => provider.id === config.route), 30_000)
  const models = await ctx.llm.listModels(config.route)
  const model = config.modelId || models[0]?.id
  rec({ kind: 'route', model, modelIds: models.map(entry => entry.id) })

  const agent = await ctx.agents.create({
    sessionId,
    meta: { cwd: WORKSPACE },
    agentOptions: { provider: config.route, model, maxTokens: 128, reasoningEffort: 'off' },
    signal: AbortSignal.timeout(180_000),
  })
  const user = (text) => anchor.llm.createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
  let disposeSection = null
  let disposeTool = null
  try {
    agent.agent.followup(user('A5(e) first turn: reply with OK.'))
    await waitFor('turn 1', () => state.turns >= 1, 120_000)
    try { await agent.agent.whenIdle() } catch { /* idle */ }
    const before = state.systemChars.at(-1) ?? null

    const tool = anchor.tools.defineTool({
      name: 'a5e_probe',
      description: 'Echo a short value. Call this when the user asks for the A5(e) probe.',
      parameters: { value: { type: 'string', required: true, description: 'Value to echo.' } },
      output: {
        schema: { type: 'string' },
        render: (_args, value) => [{ type: 'text', text: value }],
      },
      execute: (args) => Promise.resolve(`probe:${args.value}`),
    })
    disposeTool = ctx.tools.register(tool)
    disposeSection = ctx.systemPrompt.section({
      name: 'a5e:mid-history',
      order: 9_999,
      text: 'A5(e) mid-history system update: this text was added after the first turn.',
    })
    state.eventTypes.push('tool-registered', 'system-section-registered')

    agent.agent.followup(user('Call the a5e_probe tool with value hello, then reply DONE.'))
    await waitFor('turn 2', () => state.turns >= 2, 180_000)
    try { await agent.agent.whenIdle() } catch { /* idle */ }
    const after = state.systemChars.at(-1) ?? null
    const calls = readPluginCalls(config.pluginLogDir, startedAt)
    const result = {
      generatedAt: nowIso(),
      startedAt,
      sessionId,
      turns: state.turns,
      reasons: state.reasons,
      systemChars: state.systemChars,
      toolResults: state.toolResults,
      retries: state.retries,
      offloads: state.offloads,
      eventTypes: [...new Set(state.eventTypes)],
      calls: calls.map(call => ({
        turn: call.turn,
        step: call.step,
        msgCount: call.msgCount,
        outcome: call.outcome,
        requestShapeChanged: call.requestShapeChanged,
        failure: call.failure,
      })),
      checks,
      failures,
    }
    rec({ kind: 'result', result })
    check('A5e:two-turns', state.turns === 2, { turns: state.turns })
    check('A5e:turn2-completed', state.reasons[1]?.kind === 'completed', { reasons: state.reasons })
    check('A5e:system-chars-differ', before !== null && after !== null && before !== after, { before, after })
    check('A5e:tool-result', state.toolResults >= 1, { toolResults: state.toolResults })
    check('A5e:no-retry', state.retries === 0, { retries: state.retries })
    check('A5e:no-offload', state.offloads === 0, { offloads: state.offloads })
    check('A5e:request-count', calls.length >= 2 && calls.some(call => call.turn === 1)
      && calls.filter(call => call.turn === 2).length >= 2, {
      calls: calls.length,
      turns: calls.map(call => call.turn),
    })
    writeFileSync(join(config.evidenceDir, 'result.json'), JSON.stringify(result, null, 2))
    writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({ doneAt: nowIso(), failures: failures.length }, null, 2))
    rec({ kind: 'done', failures: failures.length })
  } finally {
    if (disposeSection !== null) disposeSection()
    if (disposeTool !== null) disposeTool()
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
      } catch { /* skip */ }
    }
  }
  return records
}

async function loadAnchor(ctx) {
  const anchorPath = ctx.profileContext?.installAnchor
  if (typeof anchorPath !== 'string') throw new Error('installAnchor unavailable')
  const requireFromAnchor = createRequire(anchorPath)
  const resolveEntry = (name) => {
    const packageJsonPath = requireFromAnchor.resolve(`${name}/package.json`)
    return pathToFileURL(join(dirname(packageJsonPath), 'lib', 'index.js')).href
  }
  return {
    llm: await import(resolveEntry('@deepseek-ai/dsh-llm')),
    tools: await import(resolveEntry('@deepseek-ai/dsh-tools')),
  }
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
