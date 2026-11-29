import { test } from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { DEFAULTS, normalizeConfig } from '../src/config.js'

const HOME = '/tmp/dsh-ds41f-mlx-test-home'
/** Endpoint the official DeepSeek connection would contribute. */
const INHERITED = 'http://192.168.68.55:8000'
/** The context every case needs: a home for the log dir and a reusable endpoint. */
const CONTEXT = { home: HOME, fallbackBaseURL: INHERITED }
const cfg = (raw, extra = {}) => normalizeConfig(raw, { ...CONTEXT, ...extra })

test('defaults are the documented P2 values', () => {
  const config = cfg(undefined)
  assert.equal(config.runtime.baseURL, INHERITED)
  assert.equal(config.runtime.source, 'official')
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

test('an explicit endpoint wins over the inherited one', () => {
  const config = cfg({ runtime: { baseURL: 'http://10.0.0.2:8000' } })
  assert.equal(config.runtime.baseURL, 'http://10.0.0.2:8000')
  assert.equal(config.runtime.source, 'config')
})

test('no endpoint anywhere is an actionable activation error', () => {
  // The bundle drives a Runtime that owns another host, so there is no loopback
  // fallback to fall back to: the row or the official connection must name one.
  assert.throws(
    () => normalizeConfig(undefined, { home: HOME }),
    /no Runtime endpoint is configured/u,
  )
  assert.throws(
    () => normalizeConfig({ runtime: {} }, { home: HOME, fallbackBaseURL: '' }),
    /no Runtime endpoint is configured/u,
  )
})

test('a nested override preserves the other defaults', () => {
  const config = cfg({ provider: { maxTokens: 4096 } })
  assert.equal(config.provider.maxTokens, 4096)
  assert.equal(config.provider.displayName, DEFAULTS.provider.displayName)
  assert.equal(config.runtime.baseURL, INHERITED)
})

test('an explicit log directory is used and must be absolute', () => {
  assert.equal(cfg({ log: { dir: '/tmp/x' } }).log.dir, '/tmp/x')
  assert.throws(
    () => cfg({ log: { dir: 'relative/x' } }),
    /must be an absolute path/u,
  )
  // A reusable endpoint is present here, so the log requirement is what fails.
  assert.throws(() => normalizeConfig(undefined, { fallbackBaseURL: INHERITED }), /log\.dir must be set/u)
})

test('unknown keys are rejected at every level', () => {
  assert.throws(() => cfg({ runtime: { baseURL: 'http://127.0.0.1:1', ttl: 1 } }), /unknown config key "runtime\.ttl"/u)
  assert.throws(() => cfg({ visionn: {} }), /unknown config key "visionn"/u)
  assert.throws(() => cfg({ retry: { backoff: { jitter: 0.1 } } }), /retry\.backoff\.jitter/u)
})

test('invalid endpoint and bounds are rejected', () => {
  assert.throws(() => cfg({ runtime: { baseURL: 'ftp://127.0.0.1' } }), /http or https/u)
  assert.throws(() => cfg({ runtime: { baseURL: 'http://user:pass@127.0.0.1:8000' } }), /credentials/u)
  assert.throws(() => cfg({ runtime: { baseURL: 'http://127.0.0.1:8000/?x=1' } }), /query or fragment/u)
  assert.throws(() => cfg({ provider: { maxTokens: 0 } }), /at least 1/u)
  assert.throws(
    () => cfg({ provider: { maxInlineRequestImageBytes: 16 * 1024 * 1024 } }),
    /at most 16777215/u,
  )
  assert.throws(() => cfg({ retry: { maxRetries: -1 } }), /at least 0/u)
  assert.throws(() => cfg({ retry: { retryableCodes: [] } }), /non-empty array/u)
})

test('vision.mode accepts off and record, and record needs its log sink', () => {
  assert.equal(cfg({ vision: { mode: 'record' } }).vision.mode, 'record')
  assert.throws(
    () => cfg({ vision: { mode: 'record' }, log: { enabled: false } }),
    /needs log\.enabled true/u,
  )
  assert.throws(
    () => cfg({ vision: { mode: 'estimate' } }),
    /must be "off" or "record"/u,
  )
})

test('imagePixelBudget accepts low or a positive integer only', () => {
  assert.equal(cfg({ provider: { imagePixelBudget: 'low' } }).provider.imagePixelBudget, 'low')
  assert.equal(cfg({ provider: { imagePixelBudget: 1_000_000 } }).provider.imagePixelBudget, 1_000_000)
  assert.throws(() => cfg({ provider: { imagePixelBudget: 0 } }), /imagePixelBudget/u)
})

test('configured maxTokens is a default, not a cap', () => {
  // The adapter materializes this value only when the request omits maxTokens;
  // the recorder evaluates the effective request value. This test pins the
  // vocabulary so a future "cap" change cannot pass silently.
  const config = cfg({ provider: { maxTokens: 256 } })
  assert.equal(config.provider.maxTokens, 256)
  assert.equal(Object.hasOwn(config.provider, 'maxTokensCap'), false)
})

test('the retry contract refuses unbounded or deterministic-refusal retries', () => {
  assert.throws(
    () => cfg({ retry: { mode: 'always' } }),
    /must be "normal" in P2/u,
  )
  assert.throws(
    () => cfg({ retry: { retryableCodes: ['TRANSPORT', 'INVALID_REQUEST'] } }),
    /must not include INVALID_REQUEST/u,
  )
  const accepted = cfg({ retry: { retryableCodes: ['TRANSPORT', 'SERVER'] } })
  assert.deepEqual(accepted.retry.retryableCodes, ['TRANSPORT', 'SERVER'])
})

test('status.command is a boolean switch for /ds41f-mlx', () => {
  assert.equal(cfg({}).status.command, true)
  assert.equal(cfg({ status: { command: false } }).status.command, false)
  assert.throws(() => cfg({ status: { command: 'yes' } }), /status\.command/u)
})
