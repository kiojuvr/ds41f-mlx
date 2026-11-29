import { test } from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { normalizeConfig } from '../src/config.js'
import { loadHostModules } from '../src/anchor.js'
import { createProvider } from '../src/provider.js'
import { ROUTE } from '../src/constants.js'

const INSTALL_ANCHOR = process.env.DSH_INSTALL_DIR === undefined
  ? null
  : join(process.env.DSH_INSTALL_DIR, 'package.json')

function fakeContext() {
  return {
    get: () => undefined,
    logger: { warn: () => {}, info: () => {} },
    emit: () => {},
  }
}

function fakeProbe(snapshot, catalogOverride) {
  const fallbackCatalog = snapshot === null
    ? null
    : {
      modelId: snapshot.modelId,
      contextLength: snapshot.contextLength,
      maxOutputTokens: snapshot.maxOutputTokens,
      patchBudget: snapshot.patchBudget,
    }
  return {
    snapshot,
    catalogValue: catalogOverride === undefined ? fallbackCatalog : catalogOverride,
    ensureFreshCalls: 0,
    ensureFreshSources: [],
    notReady: false,
    current() { return this.snapshot },
    catalog() { return this.catalogValue },
    isNotReadyFresh() { return this.notReady },
    async ensureFresh(source) {
      this.ensureFreshCalls += 1
      this.ensureFreshSources.push(source)
      return this.snapshot
    },
  }
}

const READY_SNAPSHOT = Object.freeze({
  ok: true,
  status: 'ready',
  modelReady: true,
  contextLength: 1_048_576,
  patchBudget: 36_864,
  modelId: 'ds41f-p2-model',
})

async function setup({ snapshot = READY_SNAPSHOT, provider = {} } = {}) {
  const host = await loadHostModules(INSTALL_ANCHOR)
  const config = normalizeConfig({
    runtime: { baseURL: 'http://127.0.0.1:1' },
    provider: { maxTokens: 256, ...provider },
  }, { home: '/tmp/dsh-ds41f-mlx-provider-test' })
  const probe = fakeProbe(snapshot)
  const warnings = []
  const warned = new Set()
  const created = createProvider({
    ctx: fakeContext(),
    config,
    host,
    probe,
    // Mirrors index.js: the diagnostic sink deduplicates by key.
    warnOnce: (key, message) => {
      if (warned.has(key)) return
      warned.add(key)
      warnings.push({ key, message })
    },
  })
  return { host, config, probe, warnings, ...created }
}

test('the route reuses the host transport instance', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { host, adapter } = await setup()
  assert.equal(host.identity.adapterExtendsHostLlmAdapter, true)
  assert.ok(adapter instanceof host.llm.LlmAdapter)
  assert.match(host.versions['@deepseek-ai/dsh-llm-deepseek'], /^0\.2\.2-rc\./u)
})

test('catalog, provider metadata and retry policy come from config + probe', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter, probe } = await setup()
  assert.deepEqual(adapter.providerInfo(ROUTE), { id: ROUTE, name: 'ds41f-mlx (local)' })
  const policy = adapter.providerRetryPolicy(ROUTE)
  assert.equal(policy.mode, 'normal')
  assert.equal(policy.maxRetries, 2)
  assert.deepEqual([...policy.retryableCodes].sort(), ['SERVER', 'TRANSPORT'])
  const models = await adapter.listModels(ROUTE)
  assert.ok(probe.ensureFreshSources.includes('catalog'))
  assert.ok(probe.ensureFreshSources.filter(source => source === 'dispatch').length >= 1)
  assert.equal(models.length, 1)
  assert.equal(models[0].provider, ROUTE)
  assert.equal(models[0].id, 'ds41f-p2-model')
  assert.deepEqual([...models[0].inputModalities], ['text', 'image'])
  assert.equal(models[0].badge.tone, 'neutral')
  assert.equal(models[0].badge.text.en, 'local')
})

test('admit rejects an unknown model and resolves a known one', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter } = await setup()
  await assert.rejects(
    () => adapter.prepareCall(ROUTE, 'not-advertised'),
    error => error.code === 'UNKNOWN_MODEL',
  )
  const prepared = await adapter.prepareCall(ROUTE, 'ds41f-p2-model')
  assert.equal(prepared.model.id, 'ds41f-p2-model')
  assert.equal(prepared.model.context.contextWindow, 1_048_576)
  assert.deepEqual([...prepared.model.inputModalities], ['text', 'image'])
  assert.equal(prepared.model.defaultMaxTokens, 256)
  assert.equal(prepared.model.systemPromptUpdate, 'in-history')
  assert.equal(prepared.model.toolUpdate, 'addition-only')
})

test('a fresh alive snapshot fails admission before any network I/O', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter, probe } = await setup()
  probe.notReady = true
  await assert.rejects(
    () => adapter.prepareCall(ROUTE, 'ds41f-p2-model'),
    error => error.code === 'SERVER' && /not ready/u.test(error.message),
  )
})

test('without a successful probe the cold-start catalog keeps image capability', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter, config } = await setup({ snapshot: null })
  const models = await adapter.listModels(ROUTE)
  assert.equal(models[0].id, config.provider.fallbackModelId)
  const prepared = await adapter.prepareCall(ROUTE, config.provider.fallbackModelId)
  assert.deepEqual([...prepared.model.inputModalities], ['text', 'image'])
  assert.equal(prepared.model.context.contextWindow, 1_048_576)
})

test('provider.modelId overrides the advertised id and warns once', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter, warnings } = await setup({ provider: { modelId: 'configured-model' } })
  await adapter.listModels(ROUTE)
  await adapter.listModels(ROUTE)
  assert.equal(warnings.filter(entry => entry.key === 'model-override').length, 1)
  const prepared = await adapter.prepareCall(ROUTE, 'configured-model')
  assert.equal(prepared.model.id, 'configured-model')
})


test('a transient probe failure keeps the last catalog and admits the advertised id', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const failed = {
    ok: false,
    status: 'ready',
    modelReady: true,
    contextLength: null,
    patchBudget: null,
    modelId: null,
  }
  const catalog = {
    modelId: 'custom-model',
    contextLength: 1_048_576,
    maxOutputTokens: 393_216,
    patchBudget: 36_864,
  }
  const host = await loadHostModules(INSTALL_ANCHOR)
  const config = normalizeConfig({
    runtime: { baseURL: 'http://127.0.0.1:1' },
    provider: { maxTokens: 256 },
  }, { home: '/tmp/dsh-ds41f-mlx-provider-test' })
  const probe = fakeProbe(failed, catalog)
  const created = createProvider({ ctx: fakeContext(), config, host, probe, warnOnce: () => {} })
  const models = await created.adapter.listModels(ROUTE)
  assert.equal(models[0].id, 'custom-model')
  const prepared = await created.adapter.prepareCall(ROUTE, 'custom-model')
  assert.equal(prepared.model.id, 'custom-model')
  assert.equal(prepared.model.context.contextWindow, 1_048_576)
})

test('dispatch asks for a background probe refresh without waiting for it', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const { adapter, probe } = await setup()
  const before = probe.ensureFreshSources.filter(source => source === 'dispatch').length
  await adapter.prepareCall(ROUTE, 'ds41f-p2-model')
  await new Promise(resolve => setImmediate(resolve))
  const after = probe.ensureFreshSources.filter(source => source === 'dispatch').length
  assert.ok(after > before, `dispatch should trigger a probe refresh: ${before} -> ${after}`)
})
