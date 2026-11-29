/**
 * Human status text for `/ds41f-mlx`.
 *
 * It reads the probe snapshot, last successful catalog and content-free log
 * counters. A missing request id is rendered honestly: a streaming SSE refusal
 * has no HTTP status or id, and R1 covers non-2xx responses only.
 */

function age(ms, now) {
  if (!Number.isFinite(ms)) return 'unknown'
  const seconds = Math.max(0, Math.round((now - ms) / 1000))
  if (seconds < 60) return `${seconds}s ago`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ago`
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m ago`
}

function isoAge(value, now) {
  const at = Date.parse(value)
  return Number.isFinite(at) ? age(at, now) : 'age unknown'
}

function probeLine(probe) {
  if (probe === null || probe === undefined) return 'unreachable (no completed probe)'
  if (probe.ready === true) return 'ready'
  if (typeof probe.status === 'string') {
    return `${probe.status}${probe.modelReady === false ? ' (model not ready)' : ''}`
  }
  const errors = [probe.modelsError, probe.healthError].filter(value => typeof value === 'string' && value.length > 0)
  return errors.length > 0 ? `unreachable (${[...new Set(errors)].join(', ')})` : 'unknown'
}

function failureLine(failure, refusal = false) {
  if (failure === null || failure === undefined) return null
  const code = failure.code ?? 'unknown'
  const hasStatus = Number.isInteger(failure.status)
  const status = hasStatus ? failure.status : 'none'
  let requestId = 'not available'
  if (typeof failure.requestId === 'string' && failure.requestId.length > 0) {
    requestId = failure.requestId
  } else if (failure.class === 'refusal-suspect') {
    // A streaming refusal has no HTTP status at all; a non-streaming non-2xx
    // response can also omit the id, but that is not an SSE refusal.
    requestId = refusal && !hasStatus
      ? 'not available (streaming SSE refusal; R1 covers non-2xx responses only)'
      : 'not available (no request id on this HTTP response)'
  }
  return `${code} (status ${status}, class ${failure.class ?? 'unknown'}, requestId ${requestId})`
}

function budgetText(estimator) {
  if (estimator === null || estimator === undefined) return 'n/a'
  const total = Number.isSafeInteger(estimator.totalPatches)
    ? estimator.totalPatches.toLocaleString('en-US')
    : 'unknown'
  const budget = Number.isSafeInteger(estimator.budgetPatches)
    ? estimator.budgetPatches.toLocaleString('en-US')
    : 'unknown'
  const verdict = estimator.overBudget === true
    ? 'over budget'
    : estimator.overBudget === false ? 'within budget' : 'unknown'
  return `${total} patches / budget ${budget} (${verdict})`
}

/**
 * Format the operator status view.
 * @param {object} input
 * @param {string} input.endpoint - configured Runtime base URL.
 * @param {string|null} [input.endpointSource] - official connection entry the
 *   endpoint was reused from; null when the row set it explicitly.
 * @param {object|null} input.probe - latest probe snapshot.
 * @param {object|null} input.catalog - last successful advertised catalog.
 * @param {object} input.log - log enabled/dir plus stats() counters.
 * @param {'off'|'record'} [input.visionMode] - active estimator mode.
 * @param {number} [input.now] - clock seam.
 * @returns {string} plain, content-free status text.
 */
export function formatStatus({
  endpoint,
  endpointSource = null,
  probe = null,
  catalog = null,
  log,
  visionMode = 'off',
  now = Date.now(),
}) {
  const model = catalog?.modelId ?? probe?.modelId ?? '(not probed)'
  const context = catalog?.contextLength ?? probe?.contextLength
  const budget = catalog?.patchBudget ?? probe?.patchBudget
  const lastCall = log.lastCall
  const lastFailure = log.lastFailure
  const lastRefusal = log.lastRefusal ?? null
  const lines = [
    'ds41f-mlx local route',
    `  endpoint: ${endpoint}`,
    ...typeof endpointSource === 'string' && endpointSource.length > 0
      ? [`  endpoint source: official DeepSeek connection "${endpointSource}"`]
      : [],
    `  readiness: ${probeLine(probe)}${probe === null ? '' : ` (probe ${age(probe.at, now)})`}`,
    `  model: ${model}`,
    `  context: ${Number.isSafeInteger(context) ? context.toLocaleString('en-US') : 'unknown'} tokens`,
    `  fresh Vision patch budget: ${Number.isSafeInteger(budget) ? budget.toLocaleString('en-US') : 'unknown'}`,
    `  attempt log: ${log.enabled ? log.dir : 'disabled'}`,
    `  observations (since activation): ${log.calls} calls, ${log.failures} failures, ${log.refusals} refusal-suspect, ${log.probes} probes`,
  ]
  if (lastCall !== null) {
    const call = `${lastCall.outcome ?? 'unknown'} at ${lastCall.at} (turn ${lastCall.turn ?? 'unknown'}, step ${lastCall.step ?? 'unknown'}, model ${lastCall.model ?? 'unknown'})`
    lines.push(`  last call: ${call}`)
    lines.push(`  last estimate: ${budgetText(lastCall.estimator)}`)
  }
  if (lastRefusal === null) {
    lines.push('  last refusal: none (since activation; this is not a check of the retained log)')
  } else {
    lines.push(`  last refusal: ${failureLine(lastRefusal, true)} (${isoAge(lastRefusal.at, now)})`)
    lines.push('  refusal handoff: start a new conversation with a text summary; this command does not create or seed one')
  }
  if (lastFailure !== null && (lastRefusal === null
    || lastFailure.at !== lastRefusal.at
    || lastFailure.code !== lastRefusal.code
    || lastFailure.status !== lastRefusal.status
    || lastFailure.requestId !== lastRefusal.requestId)) {
    lines.push(`  last failure: ${failureLine(lastFailure)}`)
  }
  lines.push(visionMode === 'record'
    ? '  patch estimator: record-only; never requests offload'
    : '  patch estimator: off (no estimate recorded); never requests offload')
  return lines.join('\n')
}
