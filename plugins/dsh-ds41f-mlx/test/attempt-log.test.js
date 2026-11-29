import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, readdirSync, statSync, writeFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { AttemptLog } from '../src/attempt-log.js'

function tempDir() {
  return mkdtempSync(join(tmpdir(), 'dsh-ds41f-mlx-log-'))
}

test('appends JSONL records with directory 0700 and file 0600', () => {
  const dir = tempDir()
  try {
    const log = new AttemptLog({ dir, maxBytes: 1_000_000, maxFiles: 5, enabled: true })
    assert.equal(log.append({ kind: 'call', n: 1 }), true)
    assert.equal(log.append({ kind: 'probe', n: 2 }), true)
    const path = log.currentPath()
    assert.ok(path.startsWith(dir))
    const lines = readFileSync(path, 'utf8').trim().split('\n')
    assert.equal(lines.length, 2)
    assert.deepEqual(JSON.parse(lines[0]), { kind: 'call', n: 1 })
    assert.equal(statSync(path).mode & 0o777, 0o600)
    assert.equal(statSync(dir).mode & 0o777, 0o700)
    log.close()
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('rotates by bytes and keeps records in bounded shards', () => {
  const dir = tempDir()
  try {
    const log = new AttemptLog({ dir, maxBytes: 120, maxFiles: 5, enabled: true })
    for (let n = 0; n < 9; n += 1) {
      assert.equal(log.append({ n, pad: 'x'.repeat(20) }), true)
    }
    log.close()
    const files = readdirSync(dir).sort()
    assert.ok(files.length <= 5, `expected at most 5 files, saw ${files.length}`)
    assert.ok(files.length > 1, 'expected byte rotation to create a shard')
    let records = 0
    for (const file of files) {
      const size = statSync(join(dir, file)).size
      assert.ok(size <= 120, `${file} exceeds maxBytes: ${size}`)
      const lines = readFileSync(join(dir, file), 'utf8').trim().split('\n').filter(Boolean)
      records += lines.length
      for (const line of lines) JSON.parse(line)
    }
    assert.equal(records, 9)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('old day files are pruned to the file bound', () => {
  const dir = tempDir()
  try {
    writeFileSync(join(dir, 'attempts-20200101.jsonl'), '{"old":1}\n')
    writeFileSync(join(dir, 'attempts-20200102.jsonl'), '{"old":2}\n')
    const log = new AttemptLog({ dir, maxBytes: 1_000, maxFiles: 2, enabled: true })
    log.append({ n: 1 })
    log.close()
    const files = readdirSync(dir).sort()
    assert.equal(files.length, 2)
    assert.equal(files.includes('attempts-20200101.jsonl'), false)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('a disabled log creates nothing', () => {
  const dir = tempDir()
  try {
    const log = new AttemptLog({ dir: join(dir, 'logs'), maxBytes: 1_000, maxFiles: 2, enabled: false })
    assert.equal(log.append({ n: 1 }), false)
    log.close()
    assert.equal(readdirSync(dir).length, 0)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('a write failure is warned once and never thrown', () => {
  const dir = tempDir()
  try {
    const notADirectory = join(dir, 'file')
    writeFileSync(notADirectory, 'x')
    const warnings = []
    const log = new AttemptLog({
      dir: notADirectory,
      maxBytes: 1_000,
      maxFiles: 2,
      enabled: true,
      logger: { warn: message => warnings.push(message) },
    })
    assert.equal(log.append({ n: 1 }), false)
    assert.equal(log.append({ n: 2 }), false)
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /attempt log write failed/u)
    log.close()
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('the UTC day selects the daily file', () => {
  const dir = tempDir()
  try {
    let date = new Date('2026-11-28T23:00:00Z')
    const log = new AttemptLog({
      dir,
      maxBytes: 1_000,
      maxFiles: 5,
      enabled: true,
      now: () => date,
    })
    log.append({ n: 1 })
    assert.match(log.currentPath(), /attempts-20261128\.jsonl$/u)
    date = new Date('2026-11-29T01:00:00Z')
    log.append({ n: 2 })
    assert.match(log.currentPath(), /attempts-20261129\.jsonl$/u)
    log.close()
    assert.deepEqual(readdirSync(dir).sort(), ['attempts-20261128.jsonl', 'attempts-20261129.jsonl'])
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('the daily base file is oldest and the newest shard survives pruning', () => {
  const dir = tempDir()
  try {
    for (const name of [
      'attempts-20261128.jsonl',
      'attempts-20261128-1.jsonl',
      'attempts-20261128-2.jsonl',
    ]) {
      writeFileSync(join(dir, name), 'x'.repeat(100))
    }
    const log = new AttemptLog({
      dir,
      maxBytes: 100,
      maxFiles: 2,
      enabled: true,
      now: () => new Date('2026-11-28T12:00:00Z'),
    })
    assert.equal(log.append({ newest: true }), true)
    log.close()
    assert.deepEqual(readdirSync(dir).sort(), [
      'attempts-20261128-2.jsonl',
      'attempts-20261128-3.jsonl',
    ])
    assert.match(readFileSync(join(dir, 'attempts-20261128-3.jsonl'), 'utf8'), /"newest":true/u)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('reopening a nearly full file rotates instead of exceeding maxBytes', () => {
  const dir = tempDir()
  try {
    writeFileSync(join(dir, 'attempts-20261128.jsonl'), 'x'.repeat(95))
    const log = new AttemptLog({
      dir,
      maxBytes: 100,
      maxFiles: 5,
      enabled: true,
      now: () => new Date('2026-11-28T12:00:00Z'),
    })
    assert.equal(log.append({ reopened: true }), true)
    log.close()
    const files = readdirSync(dir).sort()
    assert.deepEqual(files, ['attempts-20261128-1.jsonl', 'attempts-20261128.jsonl'])
    assert.equal(statSync(join(dir, 'attempts-20261128.jsonl')).size, 95)
    const shardSize = statSync(join(dir, 'attempts-20261128-1.jsonl')).size
    assert.ok(shardSize <= 100)
    assert.match(readFileSync(join(dir, 'attempts-20261128-1.jsonl'), 'utf8'), /"reopened":true/u)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('an oversized estimator record drops image detail and stays within maxBytes', () => {
  const dir = tempDir()
  try {
    const estimator = {
      images: Array.from({ length: 8 }, (_, index) => ({
        index,
        sent: { width: 1280, height: 720 },
        planned: { width: 1288, height: 728 },
        patches: 4_784,
        attachmentBytes: 1_000,
      })),
      imageCount: 8,
      attachmentBytes: 8_000,
      totalPatches: 38_272,
      budgetPatches: 36_864,
      overBudget: true,
      unresolvedImageCount: 0,
      incomplete: false,
    }
    const warnings = []
    const log = new AttemptLog({
      dir,
      maxBytes: 1_024,
      maxFiles: 5,
      enabled: true,
      logger: { warn: message => warnings.push(message) },
    })
    assert.equal(log.append({
      kind: 'call',
      sessionId: 'session-p2-oversized',
      provider: 'ds41f-mlx',
      model: 'ds41f-p2-model',
      digest: 'd'.repeat(64),
      estimator,
    }), true)
    log.close()
    const [name] = readdirSync(dir)
    const path = join(dir, name)
    assert.ok(statSync(path).size <= 1_024, `record exceeded maxBytes: ${statSync(path).size}`)
    const record = JSON.parse(readFileSync(path, 'utf8').trim())
    assert.deepEqual(record.estimator.images, [])
    assert.equal(record.estimator.imagesTruncated, true)
    assert.equal(record.estimator.imageDetailsOmitted, 8)
    assert.equal(record.estimator.totalPatches, 38_272)
    assert.equal(record.estimator.overBudget, true)
    assert.equal(warnings.length, 0)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('a record that remains oversized after compression is dropped', () => {
  const dir = tempDir()
  try {
    const warnings = []
    const log = new AttemptLog({
      dir,
      maxBytes: 1_024,
      maxFiles: 5,
      enabled: true,
      logger: { warn: message => warnings.push(message) },
    })
    assert.equal(log.append({ kind: 'probe', blob: 'x'.repeat(2_000) }), false)
    log.close()
    assert.equal(readdirSync(dir).length, 0)
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /exceeded maxBytes/u)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('status statistics are content-free and distinguish refusals', () => {
  const dir = tempDir()
  try {
    const log = new AttemptLog({ dir, maxBytes: 1_000_000, maxFiles: 5, enabled: true })
    log.append({ ts: '2026-11-29T01:00:00.000Z', kind: 'probe', probeSource: 'activation' })
    log.append({
      ts: '2026-11-29T01:00:01.000Z',
      kind: 'call',
      outcome: 'ok',
      turn: 1,
      step: 1,
      model: 'm',
      estimator: { totalPatches: 4_784, budgetPatches: 36_864, overBudget: false },
    })
    const afterCall = log.stats()
    assert.equal(afterCall.lastCall.estimator.totalPatches, 4_784)
    assert.equal(afterCall.lastCall.estimator.budgetPatches, 36_864)
    log.append({
      ts: '2026-11-29T01:00:02.000Z',
      kind: 'call',
      outcome: 'error',
      turn: 1,
      step: 1,
      model: 'm',
      failure: { code: 'INVALID_REQUEST', status: null, requestId: null, class: 'refusal-suspect' },
    })
    const stats = log.stats()
    assert.equal(stats.calls, 2)
    assert.equal(stats.failures, 1)
    assert.equal(stats.refusals, 1)
    assert.equal(stats.probes, 1)
    assert.equal(stats.lastFailure.code, 'INVALID_REQUEST')
    assert.equal(stats.lastFailure.requestId, null)
    assert.equal(stats.lastRefusal.code, 'INVALID_REQUEST')
    assert.equal(stats.lastCall.estimator, null)
    assert.equal(JSON.stringify(stats).includes('prompt'), false)
    log.close()
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
