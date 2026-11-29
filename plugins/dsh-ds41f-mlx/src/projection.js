/**
 * Content-free projection of one Harness model call.
 *
 * The attempt log records counts, dimensions, identifiers and fixed classes.
 * It must never store prompt text, message text, tool arguments or output,
 * image bytes or attachment ids, header values or filesystem paths. The prefix
 * digest is structural: roles, block types, lengths, media types, tool names
 * and image dimensions. It is a correlation key, not a cache prediction and
 * not a reversible encoding of content.
 */
import { createHash } from 'node:crypto'

const TRANSIENT_CODES = new Set(['TRANSPORT', 'SERVER', 'TIMEOUT', 'RATE_LIMIT', 'EMPTY_RESPONSE'])
const AUTH_CODES = new Set(['AUTH', 'INVALID_CREDENTIAL', 'MISSING_CREDENTIAL'])
// The Runtime commits a streaming status before admission, so a capacity
// refusal can arrive as a 200 SSE error event with no HTTP status on the mapped
// failure. The frozen remedy text distinguishes it from an unrelated 400.
const REFUSAL_MESSAGE_HINT = /patch budget|reduce the images|new conversation|fresh vision|historical image/iu

/** Read a string length without retaining the string. */
function lengthOf(value) {
  return typeof value === 'string' ? value.length : 0
}

/** Normalize one content block to non-content facts. */
function blockShape(block) {
  if (block === null || typeof block !== 'object') return ['unknown']
  switch (block.type) {
    case 'text':
      return ['text', lengthOf(block.text)]
    case 'reasoning':
      return ['reasoning', lengthOf(block.text)]
    case 'image':
      return block.offloaded === true
        ? ['image', 'offloaded']
        : ['image', block.attachment?.width ?? 0, block.attachment?.height ?? 0, String(block.attachment?.mediaType ?? '')]
    case 'file':
      return ['file', Number.isSafeInteger(block.attachment?.bytes) ? block.attachment.bytes : 0]
    case 'tool-call':
      return ['tool-call', String(block.name ?? ''), lengthOf(block.arguments)]
    case 'tool-addition':
      return ['tool-addition', String(block.toolName ?? '')]
    case 'tool-removal':
      return ['tool-removal', String(block.toolName ?? '')]
    default:
      return [String(block.type ?? 'unknown')]
  }
}

/** Image count and encoded bytes for retained (non-offloaded) occurrences. */
function imageFacts(messages) {
  let count = 0
  let bytes = 0
  for (const message of messages) {
    if (!Array.isArray(message?.content)) continue
    for (const block of message.content) {
      if (block?.type !== 'image' || block.offloaded === true) continue
      count += 1
      if (Number.isSafeInteger(block.attachment?.bytes) && block.attachment.bytes >= 0) {
        bytes += block.attachment.bytes
      }
    }
  }
  return { count, bytes }
}

/**
 * Build the call projection recorded as `kind: 'call'`.
 * @param {object} options - `GenerateOptions` observed on the waterfall.
 * @param {object} context - plugin facts.
 * @param {number} context.defaultMaxTokens - configured output default.
 * @param {object|null} context.probe - probe snapshot at call start.
 * @param {boolean} context.loop - whether the request is agent-loop built.
 */
export function projectCall(options, { defaultMaxTokens, probe, loop }) {
  const messages = Array.isArray(options.messages) ? options.messages : []
  const tools = Array.isArray(options.tools) ? options.tools : []
  const images = imageFacts(messages)
  const structural = {
    provider: options.provider ?? null,
    model: options.model ?? null,
    systemChars: lengthOf(options.system),
    messages: messages.map(message => ({
      role: message?.role ?? null,
      blocks: Array.isArray(message?.content) ? message.content.map(blockShape) : [],
    })),
    tools: tools.map(tool => ({
      name: typeof tool?.name === 'string' ? tool.name : '',
      deferred: tool?.deferLoading === true,
    })),
  }
  const digest = createHash('sha256').update(JSON.stringify(structural), 'utf8').digest('hex')
  const requested = Number.isSafeInteger(options.maxTokens) && options.maxTokens > 0 ? options.maxTokens : null
  return Object.freeze({
    sessionId: options.sessionId === undefined ? null : String(options.sessionId),
    loop,
    purpose: typeof options.purpose === 'string' ? options.purpose : null,
    provider: String(options.provider),
    model: String(options.model),
    effort: typeof options.reasoningEffort === 'string' ? options.reasoningEffort : null,
    maxTokens: requested,
    effectiveMaxTokens: requested ?? defaultMaxTokens,
    msgCount: messages.length,
    imageCount: images.count,
    imageBytes: images.bytes,
    digest,
    probe: probe === null
      ? null
      : Object.freeze({
        status: probe.status ?? null,
        modelReady: probe.modelReady ?? null,
        contextLength: probe.contextLength ?? null,
        patchBudget: probe.patchBudget ?? null,
      }),
  })
}

/** Fixed, content-free classification of one mapped provider failure. */
export function failureClass(failure) {
  if (failure === null || failure === undefined) return null
  const code = typeof failure.code === 'string' ? failure.code : 'UNKNOWN'
  if (code === 'INVALID_REQUEST') {
    if (failure.status === 400) return 'refusal-suspect'
    if (REFUSAL_MESSAGE_HINT.test(typeof failure.message === 'string' ? failure.message : '')) {
      return 'refusal-suspect'
    }
  }
  if (TRANSIENT_CODES.has(code)) return 'transient'
  if (AUTH_CODES.has(code)) return 'auth'
  if (code === 'ABORTED') return 'aborted'
  return 'other'
}

/** The bounded failure fields the log keeps; never the message text. */
export function projectFailure(failure) {
  if (failure === null || failure === undefined) return null
  return Object.freeze({
    code: typeof failure.code === 'string' ? failure.code : 'UNKNOWN',
    status: Number.isInteger(failure.status) ? failure.status : null,
    requestId: typeof failure.requestId === 'string' && failure.requestId.length > 0
      ? failure.requestId
      : null,
    class: failureClass(failure),
  })
}

/** Map one usage chunk to the log vocabulary; omit when the provider sent none. */
export function projectUsage(usage) {
  if (usage === null || usage === undefined) return null
  const value = key => (Number.isFinite(usage[key]) ? usage[key] : null)
  return Object.freeze({
    input: value('inputTokens'),
    output: value('outputTokens'),
    cacheRead: value('cacheReadTokens'),
    cacheWrite: value('cacheWriteTokens'),
    reasoning: value('reasoningTokens'),
  })
}
