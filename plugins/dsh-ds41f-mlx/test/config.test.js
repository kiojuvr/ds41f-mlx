import { test } from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { DEFAULTS, normalizeConfig } from '../src/config.js'

const HOME = '/tmp/dsh-ds41f-mlx-test-home'

test('defaults are the documented P2 values', () => {
  const config = normalizeConfig(undefined, { home: HOME })
  assert.equal(config.runtime.baseURL, 'http://127.0.0.1:8000')
  assert.equal(config.runtime.probeIntervalMs, 15_000)
  assert.equal(config.runtime.probeTimeoutMs, 2_000)
  assert.equal(config.provider.displayName, 'ds41f-mlx (local)')
  assert.equal(config.provider.modelId, '')
  assert.equal(config.provider.fallbackModelId, 'deepseek-v4.1-flash')
  assert.equal(config.provider.maxTokens, 131_072)
  assert.equal(config.provider.maxInlineRequestImageBytes, 12 * 1024 * 1024)
  assert.deepEqual(config.retry.retryableCodes, ['TRANSPORT', 'SERVER'])
  assert.equal(config.retry.maxRetries, 2)
  assert.equal(config.vision.mode, 'off')
  assert.equal(config.log.dir, join(HOME, 'logs', 'ds41f-mlx'))
  assert.equal(config.log.enabled, true)
  assert.equal(config.log.maxBytes, 8 * 1024 * 1024)
  assert.equal(config.log.maxFiles, 5)
})

test('a nested override preserves the other defaults', () => {
  const config = normalizeConfig({ provider: { maxTokens: 4096 } }, { home: HOME })
  assert.equal(config.provider.maxTokens, 4096)
  assert.equal(config.provider.displayName, DEFAULTS.provider.displayName)
  assert.equal(config.runtime.baseURL, DEFAULTS.runtime.baseURL)
})

test('an explicit log directory is used and must be absolute', () => {
  assert.equal(normalizeConfig({ log: { dir: '/tmp/x' } }, { home: HOME }).log.dir, '/tmp/x')
  assert.throws(
    () => normalizeConfig({ log: { dir: 'relative/x' } }, { home: HOME }),
    /must be an absolute path/u,
  )
  assert.throws(() => normalizeConfig(undefined, {}), /log\.dir must be set/u)
})

test('unknown keys are rejected at every level', () => {
  assert.throws(() => normalizeConfig({ runtime: { baseURL: 'http://127.0.0.1:1', ttl: 1 } }, { home: HOME }), /unknown config key "runtime\.ttl"/u)
  assert.throws(() => normalizeConfig({ visionn: {} }, { home: HOME }), /unknown config key "visionn"/u)
  assert.throws(() => normalizeConfig({ retry: { backoff: { jitter: 0.1 } } }, { home: HOME }), /retry\.backoff\.jitter/u)
})

test('invalid endpoint and bounds are rejected', () => {
  assert.throws(() => normalizeConfig({ runtime: { baseURL: 'ftp://127.0.0.1' } }, { home: HOME }), /http or https/u)
  assert.throws(() => normalizeConfig({ runtime: { baseURL: 'http://user:pass@127.0.0.1:8000' } }, { home: HOME }), /credentials/u)
  assert.throws(() => normalizeConfig({ runtime: { baseURL: 'http://127.0.0.1:8000/?x=1' } }, { home: HOME }), /query or fragment/u)
  assert.throws(() => normalizeConfig({ provider: { maxTokens: 0 } }, { home: HOME }), /at least 1/u)
  assert.throws(
    () => normalizeConfig({ provider: { maxInlineRequestImageBytes: 16 * 1024 * 1024 } }, { home: HOME }),
    /at most 16777215/u,
  )
  assert.throws(() => normalizeConfig({ retry: { maxRetries: -1 } }, { home: HOME }), /at least 0/u)
  assert.throws(() => normalizeConfig({ retry: { retryableCodes: [] } }, { home: HOME }), /non-empty array/u)
})

test('vision.mode accepts off and record, and record needs its log sink', () => {
  assert.equal(normalizeConfig({ vision: { mode: 'record' } }, { home: HOME }).vision.mode, 'record')
  assert.throws(
    () => normalizeConfig({ vision: { mode: 'record' }, log: { enabled: false } }, { home: HOME }),
    /needs log\.enabled true/u,
  )
  assert.throws(
    () => normalizeConfig({ vision: { mode: 'estimate' } }, { home: HOME }),
    /must be "off" or "record"/u,
  )
})

test('imagePixelBudget accepts low or a positive integer only', () => {
  assert.equal(normalizeConfig({ provider: { imagePixelBudget: 'low' } }, { home: HOME }).provider.imagePixelBudget, 'low')
  assert.equal(normalizeConfig({ provider: { imagePixelBudget: 1_000_000 } }, { home: HOME }).provider.imagePixelBudget, 1_000_000)
  assert.throws(() => normalizeConfig({ provider: { imagePixelBudget: 0 } }, { home: HOME }), /imagePixelBudget/u)
})

test('configured maxTokens is a default, not a cap', () => {
  // The adapter materializes this value only when the request omits maxTokens;
  // the recorder evaluates the effective request value. This test pins the
  // vocabulary so a future "cap" change cannot pass silently.
  const config = normalizeConfig({ provider: { maxTokens: 256 } }, { home: HOME })
  assert.equal(config.provider.maxTokens, 256)
  assert.equal(Object.hasOwn(config.provider, 'maxTokensCap'), false)
})

test('the retry contract refuses unbounded or deterministic-refusal retries', () => {
  assert.throws(
    () => normalizeConfig({ retry: { mode: 'always' } }, { home: HOME }),
    /must be "normal" in P2/u,
  )
  assert.throws(
    () => normalizeConfig({ retry: { retryableCodes: ['TRANSPORT', 'INVALID_REQUEST'] } }, { home: HOME }),
    /must not include INVALID_REQUEST/u,
  )
  const accepted = normalizeConfig({ retry: { retryableCodes: ['TRANSPORT', 'SERVER'] } }, { home: HOME })
  assert.deepEqual(accepted.retry.retryableCodes, ['TRANSPORT', 'SERVER'])
})

test('status.command is a boolean switch for /ds41f-mlx', () => {
  assert.equal(normalizeConfig({}, { home: HOME }).status.command, true)
  assert.equal(normalizeConfig({ status: { command: false } }, { home: HOME }).status.command, false)
  assert.throws(() => normalizeConfig({ status: { command: 'yes' } }, { home: HOME }), /status\.command/u)
})
