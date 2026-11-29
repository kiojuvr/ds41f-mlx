/** Messages and Runtime endpoint arithmetic shared with the shipped transport. */

/**
 * Resolve the Messages API root without duplicating an explicit version path.
 * Mirrors `@deepseek-ai/dsh-llm-deepseek`'s `messagesApiRoot`.
 * @param {string} baseURL - validated configured endpoint root.
 * @returns {string} root beneath which `/models` and `/messages` live.
 */
export function messagesApiRoot(baseURL) {
  const base = baseURL.replace(/\/+$/u, '')
  return new URL(base).pathname.endsWith('/v1') ? base : `${base}/v1`
}

/** Runtime capability listing (`GET {root}/v1/models`). */
export function modelsURL(baseURL) {
  return `${messagesApiRoot(baseURL)}/models`
}

/** Runtime readiness endpoint, served at the application origin. */
export function healthURL(baseURL) {
  return new URL('/health', baseURL).href
}
