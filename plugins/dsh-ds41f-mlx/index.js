/**
 * dsh-ds41f-mlx — a dedicated DeepSeek Harness route for a ds41f-mlx
 * Runtime, with a capability probe, a content-free attempt log and a
 * record-only vision estimator.
 *
 * The Runtime owns the machine it runs on, so the Harness that drives it is
 * normally a different host. The endpoint therefore comes from the official
 * DeepSeek connection (see `src/endpoint.js`) unless the row names one, and an
 * inherited endpoint must answer as a ds41f-mlx Runtime before the route
 * mounts.
 */
import { loadHostModules } from './src/anchor.js'
import { AttemptLog } from './src/attempt-log.js'
import { normalizeConfig } from './src/config.js'
import { ROUTE } from './src/constants.js'
import { endpointVerdict, officialConnectionBaseURL, publicOrigin } from './src/endpoint.js'
import { estimateImages } from './src/estimate.js'
import { ProbeCache } from './src/probe.js'
import { createProvider } from './src/provider.js'
import { CallRecorder } from './src/recorder.js'
import { formatStatus } from './src/status.js'

export const name = 'ds41f-mlx'
export const inject = ['llm', 'loader']

/**
 * Activate the bundle.
 * @param {object} ctx - plugin context.
 * @param {unknown} rawConfig - the bundle patch's config value.
 */
export async function apply(ctx, rawConfig) {
  const profile = ctx.profileContext
  if (profile === undefined || profile === null) {
    throw new Error('ds41f-mlx: ctx.profileContext is unavailable; this bundle must be launched by dsh inside a profile')
  }
  const host = await loadHostModules(profile.installAnchor)

  // The official connection is the profile's existing endpoint setting; reuse
  // it unless this row names its own.
  const official = officialConnectionBaseURL(ctx.loader, publicOrigin(host.deepseek))
  const config = normalizeConfig(rawConfig, {
    home: profile.home,
    profileName: profile.name,
    fallbackBaseURL: official?.baseURL,
  })

  const warned = new Set()
  const warnOnce = (key, message) => {
    if (warned.has(key)) return
    warned.add(key)
    try {
      ctx.logger.warn(message)
    } catch {
      // Diagnostics must not fail activation.
    }
  }

  const log = new AttemptLog({
    dir: config.log.dir,
    maxBytes: config.log.maxBytes,
    maxFiles: config.log.maxFiles,
    enabled: config.log.enabled,
    logger: ctx.logger,
  })
  const probe = new ProbeCache({
    baseURL: config.runtime.baseURL,
    intervalMs: config.runtime.probeIntervalMs,
    timeoutMs: config.runtime.probeTimeoutMs,
    onRecord: record => log.append(record),
    onCatalogChange: () => {
      try {
        const result = ctx.emit('llm/models-updated', ROUTE)
        if (result !== undefined && typeof result.then === 'function') {
          result.catch(error => warnOnce('models-updated', `ds41f-mlx: llm/models-updated listener failed (${error?.message ?? error})`))
        }
      } catch (error) {
        warnOnce('models-updated', `ds41f-mlx: llm/models-updated listener failed (${error?.message ?? error})`)
      }
    },
  })

  // The status surface is registered before the route so an endpoint that
  // fails the Runtime check still has a way to explain itself.
  if (config.status.command) {
    ctx.inject(['commands'], (child) => {
      child.effect(() => child.commands.register({
        name: 'ds41f-mlx',
        description: 'Show the ds41f-mlx local route, probe and attempt-log status',
        handler: () => ({
          kind: 'success',
          text: formatStatus({
            endpoint: config.runtime.baseURL,
            endpointSource: config.runtime.source === 'official' ? official?.entryId ?? 'llm-deepseek' : null,
            probe: probe.current(),
            catalog: probe.catalog(),
            log: { enabled: config.log.enabled, dir: config.log.dir, ...log.stats() },
            visionMode: config.vision.mode,
          }),
        }),
      }))
    })
  }

  // An inherited endpoint has to prove it is a ds41f-mlx Runtime before any
  // prompt can reach it: the official connection is also allowed to point at
  // the public API, which must never receive traffic under this route. An
  // endpoint that does not answer at all keeps the route, so a Runtime that is
  // simply not started yet is still reachable once it comes up.
  let probed = false
  if (config.runtime.source === 'official') {
    const snapshot = await probe.refresh('activation')
    probed = true
    if (endpointVerdict(snapshot) === 'mismatch') {
      const message = `ds41f-mlx: the local route is not mounted; ${config.runtime.baseURL} (baseURL of the official DeepSeek connection "${official?.entryId ?? 'llm-deepseek'}") does not answer as a ds41f-mlx Runtime. Point that connection at the Runtime, or set runtime.baseURL on this row`
      warnOnce('endpoint-mismatch', message)
      // Product profiles mount no console exporter for ctx.logger, so the one
      // explanation an operator needs also goes to the process console.
      try {
        console.warn(message)
      } catch {
        // Diagnostics must not fail activation.
      }
      probe.close()
      log.close()
      return
    }
  }

  const provider = createProvider({ ctx, config, host, probe, warnOnce })
  ctx.llm.registerAdapter([ROUTE], provider.adapter)

  // With the log disabled there is nothing to record and nothing to match:
  // do not register the observation listeners at all, so a long session pays
  // neither the per-step scan nor the retained-attempt cost.
  const estimate = config.vision.mode === 'record'
    ? options => estimateImages(options.messages, {
      catalog: provider.catalogEntry(probe.catalog()),
      resolveTarget: host.deepseek.resolveRequestImageTarget,
      patchBudget: probe.current()?.patchBudget ?? null,
    })
    : null

  let recorder = null
  const disposers = []
  if (config.log.enabled) {
    recorder = new CallRecorder({
      route: ROUTE,
      probe,
      log,
      defaultMaxTokens: config.provider.maxTokens,
      isAgentLoopRequest: host.llm.isAgentLoopRequest,
      estimate,
      visionRecord: config.vision.mode === 'record',
      onError: (error, where) => {
        warnOnce(`recorder:${where}`, `ds41f-mlx: attempt recorder ignored an internal failure in ${where} (${error?.code ?? error?.message ?? error})`)
      },
    })
    disposers.push(
      ctx.on('llm/stream', (options, next) => recorder.stream(options, next)),
      ctx.on('agent/request', (payload, next) => {
        recorder.agentRequest(payload)
        next()
      }),
      ctx.on('session/event', (session, event) => recorder.sessionEvent(session, event)),
    )
  }
  ctx.effect(() => () => {
    for (const dispose of disposers) {
      try {
        dispose()
      } catch {
        // A disposer that already ran is not a plugin failure.
      }
    }
    recorder?.dispose()
    probe.close()
    log.close()
  }, 'ds41f-mlx: flush the content-free attempt log')

  // A non-loopback endpoint is expected here, because the Runtime owns its
  // host. Warn only when the row chose it, so an inherited setting the operator
  // already made does not warn on every boot.
  if (config.runtime.source === 'config' && !provider.isLoopback()) {
    warnOnce(
      'non-loopback',
      `ds41f-mlx: runtime.baseURL targets a non-loopback endpoint (${config.runtime.baseURL}); no credential is sent, but prompts and images leave this machine`,
    )
  }
  try {
    const origin = config.runtime.source === 'official'
      ? ` from the official DeepSeek connection "${official?.entryId ?? 'llm-deepseek'}"`
      : ''
    ctx.logger.info?.(
      `ds41f-mlx: route "${ROUTE}" registered for ${config.runtime.baseURL}${origin}; attempt log ${config.log.enabled ? config.log.dir : 'disabled'}`,
    )
  } catch {
    // Informational only.
  }
  if (!probed) {
    void probe.refresh('activation').catch(error => {
      warnOnce('probe-activation', `ds41f-mlx: activation probe failed (${error?.code ?? error?.message ?? error})`)
    })
  }
}
