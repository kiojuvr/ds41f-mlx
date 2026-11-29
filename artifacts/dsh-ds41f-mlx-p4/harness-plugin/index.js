/**
 * Disposable P4 harness for dsh-ds41f-mlx.
 *
 * Verifies two things in an isolated profile:
 *   1. `/ds41f-mlx` is registered and renders probe/catalog/log status;
 *   2. the bundle exports the locale, detail document and icon resources the
 *      Plugin Manager reads, with the declared paths present.
 *
 * It starts a fake /health and /v1/models server on port 8000, creates an agent
 * without a model turn, executes the command, and writes content-free evidence.
 */
import { mkdirSync, readFileSync, readdirSync, writeFileSync, appendFileSync } from 'node:fs'
import http from 'node:http'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'

const WORKSPACE = '/Volumes/SDXC-512/ds41f-mlx'

export const inject = ['llm', 'agents', 'commands']

function nowIso() { return new Date().toISOString() }
function safe(error, max = 600) { return String(error?.stack ?? error?.message ?? error).slice(0, max) }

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
  const rec = (entry) => {
    const row = { ts: nowIso(), ...entry }
    try { appendFileSync(eventsPath, `${JSON.stringify(row)}\n`) } catch { /* evidence only */ }
    return row
  }
  const checks = []
  const failures = []
  const check = (name, pass, detail) => {
    checks.push({ name, pass: pass === true, ...detail === undefined ? {} : { detail } })
    if (pass !== true) failures.push({ name, ...detail === undefined ? {} : { detail } })
  }

  rec({ kind: 'start', startedAt })
  const serverState = { listening: false }
  const server = http.createServer((req, res) => {
    try {
      if (req.method === 'GET' && req.url === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: 'p4-model',
            context_length: 1_048_576,
            max_output_tokens: 393_216,
            vision_admission: { fresh_workload_budget: { patches: 36_864, pixels: null } },
          }],
        }))
        return
      }
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ status: 'ready', model_ready: true, fatal_error: null }))
        return
      }
      res.writeHead(404, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: 'not found' }))
    } catch (error) {
      rec({ kind: 'fake-error', error: safe(error, 200) })
      try { res.destroy() } catch { /* closed */ }
    }
  })
  const startServer = () => new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(config.fakePort, '127.0.0.1', () => { serverState.listening = true; resolve() })
  })
  const closeServer = () => new Promise((resolve) => {
    if (!serverState.listening) return resolve()
    server.close(() => resolve())
  })

  try {
    await startServer()
    await waitFor('route', () => ctx.llm.listProviders().some(provider => provider.id === config.route), 20_000)
    const models = await ctx.llm.listModels(config.route)
    rec({ kind: 'route', modelIds: models.map(model => model.id) })

    const agent = await ctx.agents.create({
      sessionId: `session-p4-status-${randomUUID()}`,
      meta: { cwd: WORKSPACE },
      agentOptions: { provider: config.route, model: 'p4-model', maxTokens: 8 },
      signal: AbortSignal.timeout(30_000),
    })
    try {
      const listed = ctx.commands.list(agent.agent)
      check('P4:command-registered', listed.some(command => command.name === 'ds41f-mlx'), {
        commands: listed.map(command => command.name),
      })
      const execution = await ctx.commands.execute(agent.agent, '/ds41f-mlx', [], AbortSignal.timeout(10_000))
      const text = execution?.result?.text ?? ''
      rec({ kind: 'command', kindResult: execution?.result?.kind ?? null, text })
      check('P4:command-success', execution?.result?.kind === 'success', { kind: execution?.result?.kind ?? null })
      check('P4:status-endpoint', text.includes('endpoint: http://127.0.0.1:8000'))
      check('P4:status-ready', text.includes('readiness: ready'))
      check('P4:status-model', text.includes('model: p4-model') && text.includes('context: 1,048,576 tokens'))
      check('P4:status-budget', text.includes('fresh Vision patch budget: 36,864'))
      check('P4:status-log', text.includes('attempt log:'))
      check('P4:status-since-activation', text.includes('observations (since activation)'))
      check('P4:status-refusal', text.includes('last refusal: none (since activation; this is not a check of the retained log)'))
      check('P4:status-vision-off', text.includes('patch estimator: off (no estimate recorded); never requests offload'))
      check('P4:status-no-route-offload-claim', text.includes('automatic image offload: disabled') === false)
      check('P4:status-no-missing-request-id', text.includes('missing') === false)
    } finally {
      await agent.dispose().catch(() => {})
    }

    const pkg = JSON.parse(readFileSync(join(config.pluginDir, 'package.json'), 'utf8'))
    const en = JSON.parse(readFileSync(join(config.pluginDir, 'locale', 'en.json'), 'utf8'))
    const ja = JSON.parse(readFileSync(join(config.pluginDir, 'locale', 'ja.json'), 'utf8'))
    const detailEn = readFileSync(join(config.pluginDir, en.meta.detail), 'utf8')
    const detailJa = readFileSync(join(config.pluginDir, ja.meta.detail), 'utf8')
    const icon = readFileSync(join(config.pluginDir, 'icon.svg'), 'utf8')
    const iconBytes = Buffer.byteLength(icon)
    rec({
      kind: 'metadata',
      package: { name: pkg.name, version: pkg.version, exports: pkg.exports, files: pkg.files },
      en: { title: en.meta.title, descriptionLength: en.meta.description.length, detail: en.meta.detail },
      ja: { title: ja.meta.title, descriptionLength: ja.meta.description.length, detail: ja.meta.detail },
      iconBytes,
    })
    check('P4:metadata-exports', pkg.exports['./icon'] === './icon.svg' && pkg.exports['./locale/*.json'] !== undefined)
    check('P4:metadata-files', ['locale/*.json', 'docs', 'icon.svg'].every(entry => pkg.files.includes(entry)))
    check('P4:locale-en', typeof en.meta.title === 'string' && en.meta.title.length > 0 && en.meta.description.length > 80)
    check('P4:locale-ja', typeof ja.meta.title === 'string' && ja.meta.title.length > 0 && ja.meta.description.length > 80)
    check('P4:detail-paths', en.meta.detail === 'docs/DETAIL.md' && ja.meta.detail === 'docs/DETAIL.ja.md')
    check('P4:detail-documents', detailEn.includes('![', 0) && detailEn.includes('preview.svg')
      && detailJa.includes('preview.svg'))
    check('P4:icon-shape', icon.includes('<svg') && icon.includes('viewBox="0 0 36 36"')
      && !/<text|<script|<style|<image|foreignObject/u.test(icon) && iconBytes <= 256 * 1024, { iconBytes })

    const result = {
      generatedAt: nowIso(),
      startedAt,
      env: ctx.profileContext === undefined ? null : { name: ctx.profileContext.name, dir: ctx.profileContext.dir },
      checks,
      failures,
      metadata: {
        package: { name: pkg.name, version: pkg.version },
        locales: ['en', 'ja'],
        iconBytes,
        detailDocuments: ['docs/DETAIL.md', 'docs/DETAIL.ja.md'],
      },
      renderedDisplay: 'not verified: no browser control in this run',
    }
    writeFileSync(join(config.evidenceDir, 'result.json'), JSON.stringify(result, null, 2))
    writeFileSync(join(config.evidenceDir, 'done.json'), JSON.stringify({
      doneAt: nowIso(), failures: failures.length,
    }, null, 2))
    rec({ kind: 'done', failures: failures.length })
  } finally {
    await closeServer()
  }
}

function waitFor(label, predicate, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  return new Promise((resolve, reject) => {
    const tick = () => {
      let value
      try { value = predicate() } catch (error) { reject(error); return }
      if (value) { resolve(true); return }
      if (Date.now() >= deadline) { reject(new Error(`timeout waiting for ${label}`)); return }
      setTimeout(tick, 200)
    }
    tick()
  })
}
