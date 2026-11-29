import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { AttemptLog } from '../../../plugins/dsh-ds41f-mlx/src/attempt-log.js'
import { formatStatus } from '../../../plugins/dsh-ds41f-mlx/src/status.js'

const REPO = fileURLToPath(new URL('../../..', import.meta.url))
const A5_LOG = join(REPO, 'artifacts/dsh-ds41f-mlx-p3/a5/evidence/logs/attempts-20261128.jsonl')
const RECORDS = readFileSync(A5_LOG, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line))

function newLog(dir) {
  return new AttemptLog({ dir, maxBytes: 8 * 1024 * 1024, maxFiles: 5, enabled: true })
}

function textOf(log, now = Date.now()) {
  return formatStatus({
    endpoint: 'http://127.0.0.1:8000',
    probe: null,
    catalog: null,
    log: { enabled: true, dir: log.dir, ...log.stats() },
    visionMode: 'record',
    now,
  })
}

test('saved A5 records keep the known budget and do not turn into budget unknown', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ds41f-p4-regression-'))
  const log = newLog(dir)
  try {
    const overCall = RECORDS.find(record => record.kind === 'call'
      && record.estimator?.totalPatches === 38_272
      && record.estimator?.budgetPatches === 36_864)
    const refusal = RECORDS.find(record => record.kind === 'call'
      && record.failure?.class === 'refusal-suspect')
    assert.ok(overCall, 'saved A5 over-budget call exists')
    assert.ok(refusal, 'saved A5 refusal exists')
    log.append(overCall)
    log.append(refusal)
    const text = textOf(log, Date.parse(refusal.ts) + 60_000)
    assert.match(text, /38,272 patches \/ budget 36,864 \(over budget\)/u)
    assert.equal(text.includes('budget unknown'), false)
    assert.match(text, /last refusal: INVALID_REQUEST .*streaming SSE refusal.* \(1m ago\)/u)
    assert.match(text, /observations \(since activation\)/u)
    assert.match(text, /refusal handoff: start a new conversation/u)
    assert.match(text, /patch estimator: record-only; never requests offload/u)
  } finally {
    log.close()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('a later transport failure is a failure, not the last refusal', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ds41f-p4-regression-'))
  const log = newLog(dir)
  try {
    const refusal = RECORDS.find(record => record.kind === 'call'
      && record.failure?.class === 'refusal-suspect')
    log.append(refusal)
    log.append({
      ts: '2026-11-29T03:00:00.000Z',
      kind: 'failure',
      failure: { code: 'TRANSPORT', status: null, requestId: null, class: 'other' },
    })
    const text = textOf(log)
    assert.match(text, /last refusal: INVALID_REQUEST .*streaming SSE refusal/u)
    assert.match(text, /last failure: TRANSPORT/u)
    assert.equal(text.includes('last refusal: TRANSPORT'), false)
  } finally {
    log.close()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('a non-streaming HTTP 400 without an id is not called an SSE refusal', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ds41f-p4-regression-'))
  const log = newLog(dir)
  try {
    log.append({
      ts: '2026-11-29T03:00:00.000Z',
      kind: 'failure',
      failure: { code: 'INVALID_REQUEST', status: 400, requestId: null, class: 'refusal-suspect' },
    })
    const text = textOf(log)
    assert.match(text, /no request id on this HTTP response/u)
    assert.equal(text.includes('streaming SSE refusal'), false)
  } finally {
    log.close()
    rmSync(dir, { recursive: true, force: true })
  }
})
