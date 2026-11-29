/**
 * Capability and readiness probe for the local ds41f-mlx Runtime.
 *
 * `/health` answers HTTP 200 while the process is merely `alive`, so readiness
 * is decided from `status` + `model_ready`, never from the status code alone.
 * `/v1/models` supplies the catalog, the advertised context and the fresh
 * Vision patch budget. Probing is lazy: activation, then demand after the TTL.
 * It never blocks a request that only needs the last snapshot.
 */
import { healthURL, modelsURL } from './runtime-api.js'

const PROBE_ERROR_FALLBACK = 'ERROR'

/**
 * Minimum spacing between retries of an unusable snapshot. A failed probe is
 * not cached for the full TTL, but a catalog consumer polling the route (the
 * model selector) must not turn a stopped Runtime into a probe storm.
 */
const FAILED_PROBE_RETRY_MS = 1_000

/** Read a fetch failure as one bounded token, never as message text. */
function errorTag(error) {
  if (error?.name === 'TimeoutError' || error?.name === 'AbortError') return 'TIMEOUT'
  if (typeof error?.code === 'string' && error.code.length > 0) return error.code
  if (typeof error?.cause?.code === 'string' && error.cause.code.length > 0) return error.cause.code
  if (typeof error?.name === 'string' && error.name.length > 0) return error.name
  return PROBE_ERROR_FALLBACK
}

/** GET one JSON endpoint with a deadline; never throws. */
async function requestJson(url, timeoutMs, fetchImpl) {
  const started = Date.now()
  try {
    const response = await fetchImpl(url, {
      method: 'GET',
      redirect: 'error',
      headers: { accept: 'application/json' },
      signal: AbortSignal.timeout(timeoutMs),
    })
    const text = await response.text()
    let body = null
    try {
      body = JSON.parse(text)
    } catch {
      body = null
    }
    return Object.freeze({
      http: response.status,
      body,
      error: response.ok ? null : 'HTTP',
      durationMs: Date.now() - started,
    })
  } catch (error) {
    return Object.freeze({
      http: null,
      body: null,
      error: errorTag(error),
      durationMs: Date.now() - started,
    })
  }
}

/** Extract the single model entry this Runtime advertises. */
function firstModel(listing) {
  const entry = Array.isArray(listing?.body?.data) ? listing.body.data[0] : undefined
  if (entry === undefined || typeof entry !== 'object' || entry === null) return null
  if (typeof entry.id !== 'string' || entry.id.length === 0) return null
  const contextLength = Number.isSafeInteger(entry.context_length) && entry.context_length > 0
    ? entry.context_length
    : null
  const maxOutputTokens = Number.isSafeInteger(entry.max_output_tokens) && entry.max_output_tokens > 0
    ? entry.max_output_tokens
    : null
  const patches = entry.vision_admission?.fresh_workload_budget?.patches
  const patchBudget = Number.isSafeInteger(patches) && patches >= 0 ? patches : null
  return Object.freeze({ id: entry.id, contextLength, maxOutputTokens, patchBudget })
}

/** Read readiness facts from `/health`. */
function healthFacts(health) {
  const body = health?.body
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    return Object.freeze({ known: false, ready: false, status: null, modelReady: null, fatal: null })
  }
  const status = typeof body.status === 'string' ? body.status : null
  const modelReady = typeof body.model_ready === 'boolean' ? body.model_ready : null
  const httpOk = health.http !== null && health.http >= 200 && health.http < 300
  return Object.freeze({
    known: true,
    ready: httpOk && status === 'ready' && modelReady === true,
    status,
    modelReady,
    fatal: body.fatal_error === undefined ? null : body.fatal_error !== null && body.fatal_error !== false,
  })
}

/**
 * One cached probe result. `ok` means the catalog was read; readiness is a
 * separate fact because a merely `alive` process still serves `/v1/models`.
 */
export class ProbeCache {
  /**
   * @param {object} options
   * @param {string} options.baseURL - Messages root.
   * @param {number} options.intervalMs - snapshot TTL.
   * @param {number} options.timeoutMs - one request deadline.
   * @param {(record: object) => void} [options.onRecord] - probe log sink.
   * @param {() => void} [options.onCatalogChange] - catalog-change notification.
   * @param {() => number} [options.now] - clock seam.
   * @param {typeof fetch} [options.fetchImpl] - transport seam.
   */
  constructor({ baseURL, intervalMs, timeoutMs, onRecord, onCatalogChange, now = () => Date.now(), fetchImpl = fetch }) {
    this.baseURL = baseURL
    this.intervalMs = intervalMs
    this.timeoutMs = timeoutMs
    this.onRecord = onRecord ?? (() => {})
    this.onCatalogChange = onCatalogChange ?? (() => {})
    this.now = now
    this.fetchImpl = fetchImpl
    this.snapshot = null
    this.lastCatalog = null
    this.inflight = null
    this.closed = false
  }

  /** Current (latest) probe snapshot, or null before the first completed probe. */
  current() {
    return this.snapshot
  }

  /**
   * Last successfully advertised catalog. Kept separately from the latest
   * probe snapshot so one failed `/v1/models` request cannot erase a model id
   * that the Runtime already published and that is still usable.
   */
  catalog() {
    return this.lastCatalog
  }

  /** Whether a fresh snapshot positively says the Runtime is not ready. */
  isNotReadyFresh() {
    const snapshot = this.snapshot
    return snapshot !== null
      && snapshot.healthKnown === true
      && snapshot.ready === false
      && this.now() - snapshot.at <= this.intervalMs
  }

  /** Whether a snapshot says the Runtime is ready; used by the status surface in P4. */
  isReadyFresh() {
    const snapshot = this.snapshot
    return snapshot !== null && snapshot.ready === true && this.now() - snapshot.at <= this.intervalMs
  }

  /**
   * Refresh unless a usable snapshot is still inside the TTL.
   * @param {string} source - activation | ttl | catalog | manual.
   */
  async ensureFresh(source) {
    const snapshot = this.snapshot
    if (snapshot !== null) {
      const ttl = snapshot.ok === true ? this.intervalMs : FAILED_PROBE_RETRY_MS
      if (this.now() - snapshot.at < ttl) return snapshot
    }
    return this.refresh(source)
  }

  /**
   * Run one probe, sharing a concurrent refresh.
   * @param {string} source - why this probe ran, recorded in the probe record.
   */
  async refresh(source) {
    if (this.closed) return this.snapshot
    if (this.inflight !== null) return this.inflight
    this.inflight = this.run(source).finally(() => { this.inflight = null })
    return this.inflight
  }

  async run(source) {
    const started = this.now()
    const [models, health] = await Promise.all([
      requestJson(modelsURL(this.baseURL), this.timeoutMs, this.fetchImpl),
      requestJson(healthURL(this.baseURL), this.timeoutMs, this.fetchImpl),
    ])
    const model = firstModel(models)
    const readiness = healthFacts(health)
    const previousCatalog = this.lastCatalog
    const catalogChanged = previousCatalog !== null
      && model !== null
      && (previousCatalog.modelId !== model.id
        || previousCatalog.contextLength !== model.contextLength
        || previousCatalog.maxOutputTokens !== model.maxOutputTokens
        || previousCatalog.patchBudget !== model.patchBudget)
    const snapshot = Object.freeze({
      at: this.now(),
      source,
      ok: model !== null,
      reachable: models.http !== null || health.http !== null,
      healthKnown: readiness.known,
      ready: readiness.ready,
      status: readiness.status,
      modelReady: readiness.modelReady,
      fatal: readiness.fatal,
      modelId: model?.id ?? null,
      contextLength: model?.contextLength ?? null,
      maxOutputTokens: model?.maxOutputTokens ?? null,
      patchBudget: model?.patchBudget ?? null,
      modelsHttp: models.http,
      healthHttp: health.http,
      modelsError: models.error,
      healthError: health.error,
      durationMs: this.now() - started,
    })
    this.snapshot = snapshot
    if (model !== null) {
      this.lastCatalog = Object.freeze({
        at: this.now(),
        modelId: model.id,
        contextLength: model.contextLength,
        maxOutputTokens: model.maxOutputTokens,
        patchBudget: model.patchBudget,
      })
    }
    this.onRecord({
      ts: new Date().toISOString(),
      kind: 'probe',
      probeSource: source,
      ok: snapshot.ok,
      reachable: snapshot.reachable,
      ready: snapshot.ready,
      healthStatus: snapshot.status,
      modelReady: snapshot.modelReady,
      modelId: snapshot.modelId,
      contextLength: snapshot.contextLength,
      maxOutputTokens: snapshot.maxOutputTokens,
      patchBudget: snapshot.patchBudget,
      modelsHttp: snapshot.modelsHttp,
      healthHttp: snapshot.healthHttp,
      modelsError: snapshot.modelsError,
      healthError: snapshot.healthError,
      catalogChanged,
      durationMs: snapshot.durationMs,
    })
    if (catalogChanged) {
      try {
        this.onCatalogChange()
      } catch {
        // A notification listener must not break the probe or a request.
      }
    }
    return snapshot
  }

  /** Stop accepting refreshes (plugin disposal). */
  close() {
    this.closed = true
  }
}
