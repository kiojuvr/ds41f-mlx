/**
 * dsh-ds41f-mlx — a dedicated DeepSeek Harness route for a local ds41f-mlx
 * Runtime, with a capability probe and a content-free attempt log.
 *
 * P2 scope: provider route, probe, attempt log. The vision estimator (P3),
 * display metadata and the `/ds41f-mlx` status command (P4) are not here.
 */
import { loadHostModules } from './src/anchor.js'
import { AttemptLog } from './src/attempt-log.js'
import { normalizeConfig } from './src/config.js'
import { ROUTE } from './src/constants.js'
import { estimateImages } from './src/estimate.js'
import { ProbeCache } from './src/probe.js'
import { createProvider } from './src/provider.js'
import { CallRecorder } from './src/recorder.js'
import { formatStatus } from './src/status.js'

export const name = 'ds41f-mlx'
export const inject = ['llm']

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
  const config = normalizeConfig(rawConfig, { home: profile.home, profileName: profile.name })
  const host = await loadHostModules(profile.installAnchor)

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
        return next()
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

  if (!provider.isLoopback()) {
    warnOnce(
      'non-loopback',
      `ds41f-mlx: runtime.baseURL targets a non-loopback endpoint (${config.runtime.baseURL}); no credential is sent, but prompts and images leave this machine`,
    )
  }
  if (config.status.command) {
    ctx.inject(['commands'], (child) => {
      child.effect(() => child.commands.register({
        name: 'ds41f-mlx',
        description: 'Show the ds41f-mlx local route, probe and attempt-log status',
        handler: () => ({
          kind: 'success',
          text: formatStatus({
            endpoint: config.runtime.baseURL,
            probe: probe.current(),
            catalog: probe.catalog(),
            log: { enabled: config.log.enabled, dir: config.log.dir, ...log.stats() },
            visionMode: config.vision.mode,
          }),
        }),
      }))
    })
  }
  try {
    ctx.logger.info?.(
      `ds41f-mlx: route "${ROUTE}" registered for ${config.runtime.baseURL}; attempt log ${config.log.enabled ? config.log.dir : 'disabled'}`,
    )
  } catch {
    // Informational only.
  }
  void probe.refresh('activation').catch(error => {
    warnOnce('probe-activation', `ds41f-mlx: activation probe failed (${error?.code ?? error?.message ?? error})`)
  })
}
