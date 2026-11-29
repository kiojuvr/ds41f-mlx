/**
 * Configuration for the dsh-ds41f-mlx bundle.
 *
 * P2 validates a plain Cordis `config` object by hand. A Schemastery `Config`
 * export (and the settings surface that reads it) belongs to P4, where the
 * Plugin Manager page and the `/ds41f-mlx` command are in scope. Keeping the
 * validation here means the loader receives no half-validated values and the
 * defaults are one readable table.
 */
import { isAbsolute, join } from 'node:path'

/** Runtime body limit advertised by the ds41f-mlx server (16 MiB JSON). */
const RUNTIME_BODY_LIMIT_BYTES = 16 * 1024 * 1024

/** Default log directory under the harness home. */
const DEFAULT_LOG_SUBDIR = join('logs', 'ds41f-mlx')

/**
 * DeepSeek Messages defaults that are not part of this plugin's public knobs.
 *
 * `runtime.baseURL` deliberately has no default: the bundle drives a Runtime
 * that owns another machine, so a loopback literal would address nothing. The
 * endpoint comes from the official DeepSeek connection or from an explicit
 * `runtime.baseURL`; see `endpoint.js`.
 */
export const DEFAULTS = Object.freeze({
  runtime: Object.freeze({
    probeIntervalMs: 15_000,
    probeTimeoutMs: 2_000,
  }),
  provider: Object.freeze({
    displayName: 'ds41f-mlx (local)',
    modelId: '',
    // Cold-start catalog id used only before a probe has ever succeeded. It
    // keeps the model image-capable so a request is never silently projected
    // to text-only; a successful probe replaces it with the advertised id.
    fallbackModelId: 'deepseek-v4.1-flash',
    maxTokens: 131_072,
    imagePixelBudget: undefined,
    maxImagesPerRequest: 600,
    maxInlineRequestImageBytes: 12 * 1024 * 1024,
  }),
  retry: Object.freeze({
    mode: 'normal',
    maxRetries: 2,
    retryableCodes: Object.freeze(['TRANSPORT', 'SERVER']),
  }),
  vision: Object.freeze({ mode: 'off' }),
  log: Object.freeze({
    enabled: true,
    dir: '',
    maxBytes: 8 * 1024 * 1024,
    maxFiles: 5,
  }),
  status: Object.freeze({ command: true }),
})

const TOP_KEYS = new Set(['runtime', 'provider', 'retry', 'vision', 'log', 'status'])
const KEYS = Object.freeze({
  runtime: new Set(['baseURL', 'probeIntervalMs', 'probeTimeoutMs']),
  provider: new Set([
    'displayName',
    'modelId',
    'fallbackModelId',
    'maxTokens',
    'imagePixelBudget',
    'maxImagesPerRequest',
    'maxInlineRequestImageBytes',
  ]),
  retry: new Set(['mode', 'maxRetries', 'retryableCodes', 'backoff']),
  vision: new Set(['mode']),
  log: new Set(['enabled', 'dir', 'maxBytes', 'maxFiles']),
  status: new Set(['command']),
})

/** Read a plain object, or fail with the config path that is wrong. */
function objectAt(value, path) {
  if (value === undefined) return {}
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`ds41f-mlx: config "${path}" must be an object`)
  }
  return value
}

/** Reject keys this phase does not know, so a typo cannot silently keep a default. */
function checkKeys(value, allowed, path) {
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) {
      throw new Error(`ds41f-mlx: unknown config key "${path === '' ? key : `${path}.${key}`}"`)
    }
  }
}

/** Merge a nested object over its defaults without mutating either side. */
function merged(defaults, value) {
  return { ...defaults, ...value }
}

function numberAt(value, path, { min, max, integer = false, fallback }) {
  if (value === undefined) return fallback
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`ds41f-mlx: config "${path}" must be a finite number`)
  }
  if (integer && !Number.isSafeInteger(value)) {
    throw new Error(`ds41f-mlx: config "${path}" must be a safe integer`)
  }
  if (min !== undefined && value < min) {
    throw new Error(`ds41f-mlx: config "${path}" must be at least ${min}`)
  }
  if (max !== undefined && value > max) {
    throw new Error(`ds41f-mlx: config "${path}" must be at most ${max}`)
  }
  return value
}

function positiveNumberAt(value, path, fallback) {
  return numberAt(value, path, { min: Number.MIN_VALUE, fallback })
}

function textAt(value, path, { fallback, allowEmpty = false }) {
  if (value === undefined) return fallback
  if (typeof value !== 'string') throw new Error(`ds41f-mlx: config "${path}" must be a string`)
  if (!allowEmpty && value.length === 0) throw new Error(`ds41f-mlx: config "${path}" must not be empty`)
  return value
}

function booleanAt(value, path, fallback) {
  if (value === undefined) return fallback
  if (typeof value !== 'boolean') throw new Error(`ds41f-mlx: config "${path}" must be a boolean`)
  return value
}

/** Validate the Messages root the shipped transport will extend. */
function validateBaseURL(value, path) {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`ds41f-mlx: config "${path}" must be a non-empty URL`)
  }
  if (/[?#]/u.test(value)) {
    throw new Error(`ds41f-mlx: config "${path}" must not carry a query or fragment`)
  }
  let parsed
  try {
    parsed = new URL(value)
  } catch {
    throw new Error(`ds41f-mlx: config "${path}" must be an absolute http(s) URL`)
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`ds41f-mlx: config "${path}" must use http or https`)
  }
  if (parsed.username !== '' || parsed.password !== '') {
    throw new Error(`ds41f-mlx: config "${path}" must not embed credentials`)
  }
  return value.replace(/\/+$/u, '')
}

function validateRetry(value) {
  const retry = merged(DEFAULTS.retry, value)
  const mode = textAt(retry.mode, 'retry.mode', { fallback: DEFAULTS.retry.mode })
  // The P2 contract is a bounded normal policy that never retries a
  // deterministic capacity refusal. The shipped llm-retry 'always' mode ignores
  // both the code allowlist and the retry count, which would reproduce the
  // incident's unattended failure chain.
  if (mode !== 'normal') {
    throw new Error('ds41f-mlx: config "retry.mode" must be "normal" in P2; "always" ignores retryableCodes and the retry bound')
  }
  const maxRetries = numberAt(retry.maxRetries, 'retry.maxRetries', { min: 0, integer: true })
  const codes = retry.retryableCodes
  if (!Array.isArray(codes) || codes.length === 0) {
    throw new Error('ds41f-mlx: config "retry.retryableCodes" must be a non-empty array of codes')
  }
  for (const code of codes) {
    if (typeof code !== 'string' || code.length === 0) {
      throw new Error('ds41f-mlx: config "retry.retryableCodes" entries must be non-empty strings')
    }
  }
  if (codes.some(code => code.toUpperCase() === 'INVALID_REQUEST')) {
    throw new Error('ds41f-mlx: config "retry.retryableCodes" must not include INVALID_REQUEST; capacity refusals are deterministic and are never resubmitted')
  }
  let backoff
  if (retry.backoff !== undefined) {
    const raw = objectAt(retry.backoff, 'retry.backoff')
    checkKeys(raw, new Set(['initialDelayMs', 'maxDelayMs', 'jitterRatio']), 'retry.backoff')
    backoff = {
      ...raw.initialDelayMs === undefined
        ? {}
        : { initialDelayMs: positiveNumberAt(raw.initialDelayMs, 'retry.backoff.initialDelayMs') },
      ...raw.maxDelayMs === undefined
        ? {}
        : { maxDelayMs: positiveNumberAt(raw.maxDelayMs, 'retry.backoff.maxDelayMs') },
      ...raw.jitterRatio === undefined
        ? {}
        : { jitterRatio: numberAt(raw.jitterRatio, 'retry.backoff.jitterRatio', { min: 0, max: 1 }) },
    }
  }
  return Object.freeze({
    mode,
    maxRetries,
    retryableCodes: Object.freeze([...codes]),
    ...backoff === undefined ? {} : { backoff: Object.freeze(backoff) },
  })
}

/**
 * Normalize raw plugin config.
 * @param {unknown} raw - the row's `config` value from the bundle patch.
 * @param {{home?: string, profileName?: string, fallbackBaseURL?: string}} context -
 *   launcher facts used for defaults, plus the endpoint reused from the
 *   official DeepSeek connection when the row names none.
 * @returns {Readonly<object>} detached, validated config.
 */
export function normalizeConfig(raw, context = {}) {
  const root = objectAt(raw, '')
  checkKeys(root, TOP_KEYS, '')

  const runtimeRaw = objectAt(root.runtime, 'runtime')
  checkKeys(runtimeRaw, KEYS.runtime, 'runtime')
  const explicitBaseURL = runtimeRaw.baseURL
  const inheritedBaseURL = explicitBaseURL === undefined ? context.fallbackBaseURL : undefined
  if (explicitBaseURL === undefined && (typeof inheritedBaseURL !== 'string' || inheritedBaseURL.length === 0)) {
    throw new Error(
      'ds41f-mlx: no Runtime endpoint is configured; set "runtime.baseURL", because the official DeepSeek connection names no custom baseURL this route can reuse',
    )
  }
  const runtime = Object.freeze({
    baseURL: validateBaseURL(explicitBaseURL ?? inheritedBaseURL, 'runtime.baseURL'),
    // Which layer supplied the endpoint: an explicit row wins over the
    // official connection. Activation uses this to decide whether the endpoint
    // still needs to prove that it is a ds41f-mlx Runtime.
    source: explicitBaseURL === undefined ? 'official' : 'config',
    probeIntervalMs: positiveNumberAt(
      runtimeRaw.probeIntervalMs, 'runtime.probeIntervalMs', DEFAULTS.runtime.probeIntervalMs,
    ),
    probeTimeoutMs: positiveNumberAt(
      runtimeRaw.probeTimeoutMs, 'runtime.probeTimeoutMs', DEFAULTS.runtime.probeTimeoutMs,
    ),
  })

  const providerRaw = objectAt(root.provider, 'provider')
  checkKeys(providerRaw, KEYS.provider, 'provider')
  const maxInlineRequestImageBytes = numberAt(
    providerRaw.maxInlineRequestImageBytes,
    'provider.maxInlineRequestImageBytes',
    { min: 1, max: RUNTIME_BODY_LIMIT_BYTES - 1, integer: true, fallback: DEFAULTS.provider.maxInlineRequestImageBytes },
  )
  const imagePixelBudget = providerRaw.imagePixelBudget
  if (imagePixelBudget !== undefined
    && imagePixelBudget !== 'low'
    && !(Number.isSafeInteger(imagePixelBudget) && imagePixelBudget > 0)) {
    throw new Error('ds41f-mlx: config "provider.imagePixelBudget" must be "low" or a positive safe integer')
  }
  const provider = Object.freeze({
    displayName: textAt(providerRaw.displayName, 'provider.displayName', { fallback: DEFAULTS.provider.displayName }),
    modelId: textAt(providerRaw.modelId, 'provider.modelId', {
      fallback: DEFAULTS.provider.modelId, allowEmpty: true,
    }),
    fallbackModelId: textAt(providerRaw.fallbackModelId, 'provider.fallbackModelId', {
      fallback: DEFAULTS.provider.fallbackModelId,
    }),
    maxTokens: numberAt(providerRaw.maxTokens, 'provider.maxTokens', {
      min: 1, integer: true, fallback: DEFAULTS.provider.maxTokens,
    }),
    imagePixelBudget,
    maxImagesPerRequest: numberAt(providerRaw.maxImagesPerRequest, 'provider.maxImagesPerRequest', {
      min: 1, integer: true, fallback: DEFAULTS.provider.maxImagesPerRequest,
    }),
    maxInlineRequestImageBytes,
  })

  const retry = validateRetry(root.retry)

  const visionRaw = objectAt(root.vision, 'vision')
  checkKeys(visionRaw, KEYS.vision, 'vision')
  const visionMode = textAt(visionRaw.mode, 'vision.mode', { fallback: DEFAULTS.vision.mode })
  if (visionMode !== 'off' && visionMode !== 'record') {
    throw new Error('ds41f-mlx: config "vision.mode" must be "off" or "record"')
  }
  const vision = Object.freeze({ mode: visionMode })

  const logRaw = objectAt(root.log, 'log')
  checkKeys(logRaw, KEYS.log, 'log')
  const rawDir = textAt(logRaw.dir, 'log.dir', { fallback: '', allowEmpty: true })
  const home = context.home
  if (rawDir === '' && (typeof home !== 'string' || home.length === 0)) {
    throw new Error('ds41f-mlx: log.dir must be set when the harness home is unavailable')
  }
  const dir = rawDir === '' ? join(home, DEFAULT_LOG_SUBDIR) : rawDir
  if (!isAbsolute(dir)) throw new Error('ds41f-mlx: config "log.dir" must be an absolute path')
  const log = Object.freeze({
    enabled: booleanAt(logRaw.enabled, 'log.enabled', DEFAULTS.log.enabled),
    dir,
    maxBytes: numberAt(logRaw.maxBytes, 'log.maxBytes', {
      min: 1024, integer: true, fallback: DEFAULTS.log.maxBytes,
    }),
    maxFiles: numberAt(logRaw.maxFiles, 'log.maxFiles', {
      min: 1, integer: true, fallback: DEFAULTS.log.maxFiles,
    }),
  })

  if (vision.mode === 'record' && log.enabled !== true) {
    throw new Error(
      'ds41f-mlx: vision.mode "record" needs log.enabled true; the estimator writes into the attempt log and performs no other action',
    )
  }

  const statusRaw = objectAt(root.status, 'status')
  checkKeys(statusRaw, KEYS.status, 'status')
  const status = Object.freeze({
    command: booleanAt(statusRaw.command, 'status.command', DEFAULTS.status.command),
  })

  return Object.freeze({ runtime, provider, retry, vision, log, status })
}
