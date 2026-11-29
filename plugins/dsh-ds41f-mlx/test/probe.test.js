import { test } from 'node:test'
import assert from 'node:assert/strict'
import http from 'node:http'
import { ProbeCache } from '../src/probe.js'

const MODEL = {
  id: 'ds41f-p2-model',
  context_length: 1_048_576,
  max_output_tokens: 393_216,
  vision_admission: { fresh_workload_budget: { patches: 36_864 } },
}

async function listen(handler) {
  const requests = []
  const server = http.createServer((req, res) => {
    requests.push(req.url)
    handler(req, res)
  })
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  return {
    baseURL: `http://127.0.0.1:${server.address().port}`,
    requests,
    close: () => new Promise(resolve => server.close(resolve)),
  }
}

function json(res, status, body) {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}

test('probe reads the catalog, context, patch budget and readiness', async () => {
  const server = await listen((req, res) => {
    if (req.url === '/v1/models') return json(res, 200, { object: 'list', data: [MODEL] })
    if (req.url === '/health') {
      return json(res, 200, { status: 'ready', model_ready: true, fatal_error: null })
    }
    json(res, 404, { error: 'not found' })
  })
  try {
    const records = []
    let changes = 0
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 2_000,
      onRecord: record => records.push(record),
      onCatalogChange: () => { changes += 1 },
    })
    const snapshot = await probe.refresh('activation')
    assert.equal(snapshot.ok, true)
    assert.equal(snapshot.ready, true)
    assert.equal(snapshot.healthKnown, true)
    assert.equal(snapshot.modelId, 'ds41f-p2-model')
    assert.equal(snapshot.contextLength, 1_048_576)
    assert.equal(snapshot.maxOutputTokens, 393_216)
    assert.equal(snapshot.patchBudget, 36_864)
    assert.deepEqual(server.requests.sort(), ['/health', '/v1/models'])
    assert.equal(records.length, 1)
    assert.equal(records[0].kind, 'probe')
    assert.match(records[0].ts, /^\d{4}-\d{2}-\d{2}T/u)
    assert.equal(records[0].probeSource, 'activation')
    assert.equal(records[0].ready, true)
    assert.equal(changes, 0)
  } finally {
    await server.close()
  }
})

test('the TTL suppresses duplicate probes, and catalog changes notify once', async () => {
  let clock = 1_000
  let modelId = 'ds41f-p2-model'
  const server = await listen((req, res) => {
    if (req.url === '/v1/models') return json(res, 200, { object: 'list', data: [{ ...MODEL, id: modelId }] })
    json(res, 200, { status: 'ready', model_ready: true })
  })
  try {
    let changes = 0
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 2_000,
      now: () => clock,
      onCatalogChange: () => { changes += 1 },
    })
    await probe.refresh('activation')
    assert.equal(server.requests.length, 2)
    await probe.ensureFresh('catalog')
    assert.equal(server.requests.length, 2)
    clock += 15_001
    await probe.ensureFresh('catalog')
    assert.equal(server.requests.length, 4)
    modelId = 'ds41f-p2-model-next'
    clock += 15_001
    await probe.ensureFresh('catalog')
    assert.equal(changes, 1)
  } finally {
    await server.close()
  }
})

test('a merely alive Runtime is not ready, and freshness bounds the fail-fast claim', async () => {
  let clock = 5_000
  const server = await listen((req, res) => {
    if (req.url === '/v1/models') return json(res, 200, { object: 'list', data: [MODEL] })
    json(res, 200, { status: 'alive', model_ready: false, fatal_error: null })
  })
  try {
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 2_000,
      now: () => clock,
    })
    const snapshot = await probe.refresh('activation')
    assert.equal(snapshot.ok, true)
    assert.equal(snapshot.ready, false)
    assert.equal(snapshot.status, 'alive')
    assert.equal(probe.isNotReadyFresh(), true)
    clock += 15_001
    assert.equal(probe.isNotReadyFresh(), false)
    assert.equal(probe.isReadyFresh(), false)
  } finally {
    await server.close()
  }
})

test('an unreachable Runtime yields a failed snapshot without throwing', async () => {
  const server = await listen((_req, res) => res.end())
  const baseURL = server.baseURL
  await server.close()
  const records = []
  const probe = new ProbeCache({
    baseURL,
    intervalMs: 15_000,
    timeoutMs: 500,
    onRecord: record => records.push(record),
  })
  const snapshot = await probe.refresh('activation')
  assert.equal(snapshot.ok, false)
  assert.equal(snapshot.reachable, false)
  assert.equal(snapshot.ready, false)
  assert.equal(snapshot.modelId, null)
  assert.equal(records[0].ok, false)
  assert.ok(records[0].modelsError !== null)
  assert.equal(probe.isNotReadyFresh(), false)
})

test('a probe deadline is reported as TIMEOUT', async () => {
  const server = await listen((req, res) => {
    setTimeout(() => json(res, 200, { status: 'ready', model_ready: true }), 300)
  })
  try {
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 50,
    })
    const snapshot = await probe.refresh('activation')
    assert.equal(snapshot.ok, false)
    assert.equal(snapshot.modelsError, 'TIMEOUT')
    assert.equal(snapshot.healthError, 'TIMEOUT')
  } finally {
    await server.close()
  }
})

test('a non-2xx models response keeps the HTTP status and no catalog', async () => {
  const server = await listen((req, res) => {
    if (req.url === '/v1/models') return json(res, 503, { error: 'booting' })
    json(res, 200, { status: 'alive', model_ready: false })
  })
  try {
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 2_000,
    })
    const snapshot = await probe.refresh('activation')
    assert.equal(snapshot.ok, false)
    assert.equal(snapshot.modelsHttp, 503)
    assert.equal(snapshot.modelsError, 'HTTP')
    assert.equal(snapshot.healthKnown, true)
  } finally {
    await server.close()
  }
})

test('a failed probe is retried at a bounded floor, not once per catalog call', async () => {
  let clock = 1_000
  let calls = 0
  const probe = new ProbeCache({
    baseURL: 'http://127.0.0.1:1',
    intervalMs: 15_000,
    timeoutMs: 100,
    now: () => clock,
    fetchImpl: async () => {
      calls += 1
      throw Object.assign(new Error('refused'), { code: 'ECONNREFUSED' })
    },
  })
  const first = await probe.refresh('activation')
  assert.equal(first.ok, false)
  assert.equal(calls, 2)
  await probe.ensureFresh('catalog')
  await probe.ensureFresh('catalog')
  assert.equal(calls, 2, 'a failed snapshot is reused inside the retry floor')
  clock += 1_001
  await probe.ensureFresh('catalog')
  assert.equal(calls, 4, 'the failed snapshot is retried after the floor')
})

test('a failed models refresh keeps the last successful catalog', async () => {
  let modelsStatus = 200
  let modelId = 'custom-model'
  const server = await listen((req, res) => {
    if (req.url === '/v1/models') {
      if (modelsStatus !== 200) return json(res, modelsStatus, { error: 'temporary' })
      return json(res, 200, { object: 'list', data: [{ ...MODEL, id: modelId }] })
    }
    json(res, 200, { status: 'ready', model_ready: true })
  })
  try {
    const probe = new ProbeCache({
      baseURL: server.baseURL,
      intervalMs: 15_000,
      timeoutMs: 2_000,
    })
    await probe.refresh('activation')
    assert.equal(probe.catalog()?.modelId, 'custom-model')
    modelsStatus = 503
    const failure = await probe.refresh('catalog')
    assert.equal(failure.ok, false)
    assert.equal(failure.modelId, null)
    assert.equal(probe.catalog()?.modelId, 'custom-model', 'the last successful catalog survives a transient failure')
    modelsStatus = 200
    modelId = 'custom-model-next'
    await probe.refresh('catalog')
    assert.equal(probe.catalog()?.modelId, 'custom-model-next')
  } finally {
    await server.close()
  }
})
