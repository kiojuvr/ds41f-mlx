/**
 * Resolve the ds41f-mlx Runtime endpoint from the profile's official DeepSeek
 * connection.
 *
 * The bundle runs on the client side of a ds41f-mlx deployment: the Runtime
 * owns the machine it runs on, so the Harness driving it is normally a
 * different host and a loopback default would address nothing. The official
 * DeepSeek connection is the profile's one place that already names the
 * endpoint the operator runs, so it is the default; `runtime.baseURL` still
 * wins when a profile needs a different endpoint for the two routes.
 *
 * Inheriting an endpoint is only safe when the endpoint really is a ds41f-mlx
 * Runtime. The stock official origin (api.deepseek.com) would receive prompts
 * under a route that promises no credential and a local Runtime, so resolution
 * skips it, and activation keeps the route unmounted unless the probe
 * recognizes the Runtime contract.
 */

/** Official connection plugin names that carry a Messages root. */
const OFFICIAL_ENTRY_NAMES = Object.freeze([
  '@deepseek-ai/dsh-llm-deepseek-api-key',
  '@deepseek-ai/dsh-llm-deepseek',
])

/** Public DeepSeek API origin, used when the shipped module exports no constant. */
const FALLBACK_PUBLIC_ORIGIN = 'https://api.deepseek.com'

/**
 * Public API origin of the shipped transport.
 * @param {object} deepseekModule - `@deepseek-ai/dsh-llm-deepseek` exports.
 * @returns {string} origin compared against a candidate endpoint.
 */
export function publicOrigin(deepseekModule) {
  const raw = deepseekModule?.PUBLIC_BASE_URL
  if (typeof raw === 'string' && raw.length > 0) {
    try {
      return new URL(raw).origin
    } catch {
      // Fall through to the literal origin below.
    }
  }
  return FALLBACK_PUBLIC_ORIGIN
}

/**
 * Find the endpoint configured for the official DeepSeek connection.
 *
 * The loader entry is the composed configuration, so a value written by the
 * Models settings page and a value written in the profile patch are both
 * visible here. A stock official origin is skipped: it is not a Runtime, and
 * inheriting it would point the local route at the public API.
 *
 * @param {object} loader - the loader service (`ctx.loader`).
 * @param {string} stockOrigin - origin of the public DeepSeek API.
 * @returns {{baseURL: string, entryId: string|null}|null} reusable endpoint.
 */
export function officialConnectionBaseURL(loader, stockOrigin) {
  if (loader === null || typeof loader !== 'object' || typeof loader.entries !== 'function') return null
  let entries
  try {
    entries = [...loader.entries()]
  } catch {
    // A loader that cannot enumerate its tree offers nothing to reuse.
    return null
  }
  for (const entry of entries) {
    const options = entry?.options
    if (options === null || typeof options !== 'object') continue
    if (typeof options.name !== 'string' || !OFFICIAL_ENTRY_NAMES.includes(options.name)) continue
    const config = options.config
    if (config === null || typeof config !== 'object') continue
    const baseURL = config.baseURL
    if (typeof baseURL !== 'string' || baseURL.length === 0) continue
    let parsed
    try {
      parsed = new URL(baseURL)
    } catch {
      continue
    }
    if (parsed.origin === stockOrigin) continue
    return Object.freeze({ baseURL, entryId: typeof options.id === 'string' ? options.id : null })
  }
  return null
}

/**
 * Decide whether one probe snapshot came from a ds41f-mlx Runtime.
 *
 * `match` needs the Runtime's own contract: a `/health` body that carries the
 * `model_ready` boolean, or the `vision_admission.fresh_workload_budget`
 * block on `/v1/models`. `unknown` keeps the route mounted, because a Runtime
 * that is merely not started yet must still be reachable once it comes up;
 * only a reached endpoint that answers without that contract is `mismatch`.
 *
 * @param {object|null} snapshot - first probe result.
 * @returns {'match'|'mismatch'|'unknown'} verdict.
 */
export function endpointVerdict(snapshot) {
  if (snapshot === null || typeof snapshot !== 'object') return 'unknown'
  if (snapshot.reachable !== true) return 'unknown'
  const healthContract = snapshot.healthKnown === true && snapshot.modelReady !== null
  const visionContract = Number.isSafeInteger(snapshot.patchBudget)
  return healthContract || visionContract ? 'match' : 'mismatch'
}
