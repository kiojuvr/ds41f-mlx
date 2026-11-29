/**
 * [P] Provider route for the local ds41f-mlx Runtime.
 *
 * The route reuses the shipped DeepSeek Messages transport. It differs from
 * the official route only in endpoint, catalog, budgets and retry policy, and
 * it attaches no official API extension: `prepareExtensions` resolves to
 * empty fields. No credential is sent.
 */
import { FALLBACK_CONTEXT_WINDOW, ROUTE } from './constants.js'

const CATALOG_NAME = 'DeepSeek-V4.1-Flash (ds41f-mlx)'
const BADGE = Object.freeze({
  text: Object.freeze({ en: 'local', ja: 'ローカル' }),
  tone: 'neutral',
})

/** One Runtime model id: explicit override, last successfully advertised id, or cold-start fallback. */
function catalogId(config, catalog) {
  if (config.provider.modelId.length > 0) return config.provider.modelId
  if (catalog?.modelId !== null && catalog?.modelId !== undefined) return catalog.modelId
  return config.provider.fallbackModelId
}

/** Advertised context, or the Runtime contract value before the first successful probe. */
function contextWindow(config, catalog) {
  if (Number.isSafeInteger(catalog?.contextLength) && catalog.contextLength > 0) return catalog.contextLength
  return FALLBACK_CONTEXT_WINDOW
}

/** The single advisory catalog entry used for both dispatch and discovery. */
function catalogEntry(config, catalog) {
  const entry = {
    id: catalogId(config, catalog),
    name: CATALOG_NAME,
    description: 'Local ds41f-mlx Runtime',
    contextWindow: contextWindow(config, catalog),
    maxTokens: config.provider.maxTokens,
    inputModalities: ['text', 'image'],
    systemPromptUpdate: 'in-history',
    toolUpdate: 'addition-only',
  }
  if (config.provider.imagePixelBudget !== undefined) {
    entry.imagePixelBudget = config.provider.imagePixelBudget
  }
  return entry
}

/** Selector metadata; the local badge separates this route from the official one. */
function catalogModel(provider, config, catalog) {
  const entry = catalogEntry(config, catalog)
  return {
    provider,
    id: entry.id,
    name: entry.name,
    description: entry.description,
    inputModalities: [...entry.inputModalities],
    badge: BADGE,
  }
}

/** Build validated transport connection facts for one catalog generation. */
function buildConnection(host, config, catalog) {
  const entry = catalogEntry(config, catalog)
  return host.deepseek.resolveAdapterOptions({
    baseURL: config.runtime.baseURL,
    maxTokens: config.provider.maxTokens,
    defaultContextWindow: entry.contextWindow,
    models: [entry],
    maxImagesPerRequest: config.provider.maxImagesPerRequest,
    maxInlineRequestImageBytes: config.provider.maxInlineRequestImageBytes,
    retryPolicy: config.retry,
  })
}

/** Whether the configured endpoint is loopback (the only default this phase treats as private). */
function isLoopbackEndpoint(baseURL) {
  const host = new URL(baseURL).hostname
  return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]'
}

/**
 * Construct the adapter and its per-request wiring.
 * @param {object} options
 * @param {object} options.ctx - plugin context (logger, optional services).
 * @param {object} options.config - normalized config.
 * @param {object} options.host - anchor modules.
 * @param {object} options.probe - ProbeCache.
 * @param {(key: string, message: string) => void} [options.warnOnce] - diagnostic sink.
 */
export function createProvider({ ctx, config, host, probe, warnOnce = () => {} }) {
  let cachedCatalog
  let cachedConnection
  const warn = warnOnce

  function connection() {
    const catalog = probe.catalog()
    // Dispatch must not wait for the probe, but an expired snapshot should
    // refresh in the background so a successful catalog survives a later
    // transient `/v1/models` failure and the next request sees the new facts.
    void probe.ensureFresh('dispatch').catch(() => {})
    if (cachedConnection !== undefined && catalog === cachedCatalog) return cachedConnection
    try {
      const next = buildConnection(host, config, catalog)
      cachedCatalog = catalog
      cachedConnection = next
      return next
    } catch (error) {
      if (cachedConnection === undefined) throw error
      // A transiently unusable probe value must not stop every later request:
      // keep the last validated connection and warn once.
      warn('connection-rejected', `ds41f-mlx: keeping the last validated connection; the current probe value was rejected (${error?.message ?? error})`)
      return cachedConnection
    }
  }

  // Fail activation loudly on invalid static config instead of at the first call.
  connection()

  function admit(nextConnection, model) {
    const ids = nextConnection.models.map(entry => entry.id)
    if (!ids.includes(model)) {
      throw new host.llm.LlmError(
        `ds41f-mlx: model "${model}" is not in the local Runtime catalog${ids.length > 0 ? ` (${ids.join(', ')})` : '; the Runtime has not advertised a catalog yet'}`,
        'UNKNOWN_MODEL',
      )
    }
    if (probe.isNotReadyFresh()) {
      const status = probe.current()?.status ?? 'unknown'
      throw new host.llm.LlmError(
        `ds41f-mlx: the local Runtime is not ready (health status "${status}"); start or resume it, then retry`,
        'SERVER',
      )
    }
  }

  const adapter = new host.deepseek.DeepSeekAdapter({
    providerName: config.provider.displayName,
    options: connection,
    resolveAuth: async () => ({ headers: {} }),
    resolveUserId: () => 'dsh-ds41f-mlx',
    resolveAttachments: () => ctx.get('attachments'),
    resolveImageAccess: (attachments, ref) => host.llm.resolveImageAttachmentAccess(
      attachments,
      hostPath => ctx.get('fs')?.processPathFromHostPath(hostPath),
      ref,
    ),
    // Deliberate no-op: official session-log and package-inventory fields must
    // not be attached to a local Runtime request.
    prepareExtensions: async () => ({ fields: {}, accept: async () => {} }),
    admit,
    discoverModels: async (provider) => {
      try {
        await probe.ensureFresh('catalog')
      } catch {
        // Keep the last successful catalog; discovery is advisory.
      }
      const catalog = probe.catalog()
      if (config.provider.modelId.length > 0
        && catalog?.modelId !== null
        && catalog?.modelId !== undefined
        && catalog.modelId !== config.provider.modelId) {
        warn(
          'model-override',
          `ds41f-mlx: provider.modelId "${config.provider.modelId}" overrides the Runtime-advertised id "${catalog.modelId}"`,
        )
      }
      return [catalogModel(provider, config, catalog)]
    },
    onReplayDegrade: ({ provider, model, reason }) => {
      warn(
        `replay:${provider}/${model}:${reason}`,
        `ds41f-mlx: unusable Messages replay state for "${provider}/${model}"; sending provider-neutral content (${reason})`,
      )
    },
    onExtensionsOmitted: ({ provider, model, fields }) => {
      warn(
        `extensions-omitted:${provider}/${model}`,
        `ds41f-mlx: request extension fields ${fields.join(', ')} were omitted for "${provider}/${model}"`,
      )
    },
    onExtensionsUnaccepted: ({ provider, model }) => {
      warn(
        `extensions-unaccepted:${provider}/${model}`,
        `ds41f-mlx: request extension acceptance failed for "${provider}/${model}"`,
      )
    },
  })

  return {
    adapter,
    route: ROUTE,
    catalogEntry: catalog => catalogEntry(config, catalog),
    isLoopback: () => isLoopbackEndpoint(config.runtime.baseURL),
  }
}
