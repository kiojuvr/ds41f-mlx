import { test } from 'node:test'
import assert from 'node:assert/strict'
import { formatStatus } from '../src/status.js'

const LOG = {
  enabled: true,
  dir: '/tmp/ds41f-logs',
  calls: 4,
  failures: 1,
  refusals: 1,
  probes: 3,
  lastCall: {
    at: '2026-11-29T01:00:00.000Z',
    outcome: 'error',
    turn: 1,
    step: 1,
    model: 'deepseek-v4.1-flash',
    estimator: { totalPatches: 38_272, budgetPatches: 36_864, overBudget: true },
  },
  lastFailure: {
    at: '2026-11-29T01:00:00.000Z',
    code: 'INVALID_REQUEST',
    status: null,
    requestId: null,
    class: 'refusal-suspect',
  },
  lastRefusal: {
    at: '2026-11-29T01:00:00.000Z',
    code: 'INVALID_REQUEST',
    status: null,
    requestId: null,
    class: 'refusal-suspect',
  },
}

test('a streaming refusal without a request id is shown as not available, not missing', () => {
  const text = formatStatus({
    endpoint: 'http://127.0.0.1:8000', probe: null, catalog: null, log: LOG, visionMode: 'record',
    now: Date.parse('2026-11-29T01:01:00.000Z'),
  })
  assert.match(text, /not available \(streaming SSE refusal/u)
  assert.equal(text.includes('missing'), false)
  assert.match(text, /38,272 patches \/ budget 36,864 \(over budget\)/u)
  assert.match(text, /observations \(since activation\)/u)
  assert.match(text, /last refusal: INVALID_REQUEST .* \(1m ago\)/u)
  assert.match(text, /refusal handoff: start a new conversation/u)
  assert.match(text, /patch estimator: record-only; never requests offload/u)
})

test('unknown budget and estimator are rendered as unknown, not within budget', () => {
  const text = formatStatus({
    endpoint: 'http://127.0.0.1:8000',
    probe: { at: 1_000, ready: true, status: 'ready', modelId: 'm', contextLength: 1_048_576, patchBudget: 36_864 },
    catalog: { modelId: 'm', contextLength: 1_048_576, patchBudget: 36_864 },
    log: {
      ...LOG,
      lastCall: { ...LOG.lastCall, estimator: { totalPatches: 4_784, budgetPatches: null, overBudget: null } },
      lastFailure: null,
      lastRefusal: null,
    },
    now: 61_000,
  })
  assert.match(text, /readiness: ready \(probe 1m ago\)/u)
  assert.match(text, /4,784 patches \/ budget unknown \(unknown\)/u)
  assert.match(text, /last refusal: none \(since activation; this is not a check of the retained log\)/u)
  assert.match(text, /patch estimator: off \(no estimate recorded\); never requests offload/u)
})

test('a later transport failure does not overwrite the last refusal', () => {
  const refusal = LOG.lastRefusal
  const text = formatStatus({
    endpoint: 'http://127.0.0.1:8000',
    probe: null,
    catalog: null,
    log: {
      ...LOG,
      lastRefusal: refusal,
      lastFailure: {
        at: '2026-11-29T01:00:03.000Z',
        code: 'TRANSPORT',
        status: null,
        requestId: null,
        class: 'other',
      },
    },
  })
  assert.match(text, /last refusal: INVALID_REQUEST .*streaming SSE refusal/u)
  assert.match(text, /last failure: TRANSPORT/u)
  assert.equal(text.includes('last refusal: TRANSPORT'), false)
})

test('an HTTP 400 without a request id is not described as an SSE refusal', () => {
  const text = formatStatus({
    endpoint: 'http://127.0.0.1:8000',
    probe: null,
    catalog: null,
    log: {
      ...LOG,
      lastRefusal: {
        at: '2026-11-29T01:00:04.000Z',
        code: 'INVALID_REQUEST',
        status: 400,
        requestId: null,
        class: 'refusal-suspect',
      },
      lastFailure: null,
    },
  })
  assert.match(text, /no request id on this HTTP response/u)
  assert.equal(text.includes('streaming SSE refusal'), false)
})
