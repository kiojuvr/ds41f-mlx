/**
 * [G] Vision estimate recorder.
 *
 * Pure arithmetic over one request: no offload, no short-circuit, no request
 * mutation. It separates the dimensions the transport sends from the
 * dimensions the Runtime planner derives, then records patches per retained
 * image occurrence. The total is an upper bound on fresh work, not a proof
 * that the Runtime will refuse: its cache is content-addressed across
 * sessions (specification §5.5).
 */
import { planImageGrid } from './grid.js'

/** Walk every image block in message content, including tool-result messages. */
function imageBlocks(messages) {
  const occurrences = []
  for (const message of messages) {
    if (!Array.isArray(message?.content)) continue
    for (const block of message.content) {
      if (block?.type === 'image' && block.offloaded !== true) occurrences.push(block)
    }
  }
  return occurrences
}

/**
 * Build the content-free estimator record for one call.
 * @param {object} options - `GenerateOptions`.
 * @param {object} context
 * @param {object|null} context.catalog - catalog entry used for sent dimensions (may carry `imagePixelBudget`).
 * @param {(catalog: object, attachment: object) => {width: number, height: number}} context.resolveTarget - transport target resolver.
 * @param {number|null} [context.patchBudget] - probe-advertised fresh patch budget.
 * @returns {object} per-occurrence sent/planned dimensions, patches, totals and budget facts.
 */
export function estimateImages(messages, { catalog, resolveTarget, patchBudget = null }) {
  const records = []
  const blocks = imageBlocks(Array.isArray(messages) ? messages : [])
  let totalPatches = 0
  let attachmentBytes = 0
  let unresolvedImageCount = 0
  let incomplete = false
  for (const [index, block] of blocks.entries()) {
    const attachment = block.attachment ?? {}
    let sent
    try {
      sent = resolveTarget(catalog, attachment)
    } catch {
      incomplete = true
      unresolvedImageCount += 1
      records.push(Object.freeze({ index, error: 'unresolved' }))
      continue
    }
    const planned = planImageGrid(sent.width, sent.height)
    const bytes = Number.isSafeInteger(attachment.bytes) && attachment.bytes >= 0 ? attachment.bytes : 0
    totalPatches += planned.patches
    attachmentBytes += bytes
    records.push(Object.freeze({
      index,
      sent: Object.freeze({ width: sent.width, height: sent.height }),
      planned: Object.freeze({ width: planned.plannedWidth, height: planned.plannedHeight }),
      patches: planned.patches,
      attachmentBytes: bytes,
    }))
  }
  const budget = Number.isSafeInteger(patchBudget) && patchBudget >= 0 ? patchBudget : null
  // overBudget is deliberately tri-state: a known subtotal above the budget is
  // already conclusive (true), a complete total within it is false, and
  // anything else (no budget, or unresolved images under the budget) is null.
  const overBudget = budget === null
    ? null
    : totalPatches > budget
      ? true
      : incomplete ? null : false
  return Object.freeze({
    images: Object.freeze(records),
    imageCount: blocks.length,
    attachmentBytes,
    totalPatches,
    budgetPatches: budget,
    overBudget,
    unresolvedImageCount,
    incomplete,
  })
}
