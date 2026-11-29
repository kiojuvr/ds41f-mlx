import { test } from 'node:test'
import assert from 'node:assert/strict'
import { estimateImages } from '../src/estimate.js'

const IMAGE = Object.freeze({
  attachmentId: `sha256:${'c'.repeat(64)}`,
  mediaType: 'image/png',
  bytes: 1_000,
  width: 1_280,
  height: 720,
  name: 'canary.png',
})

function messages(count) {
  return [{
    role: 'user',
    content: Array.from({ length: count }, () => ({ type: 'image', attachment: IMAGE })),
  }]
}

const sourceTarget = (_catalog, image) => ({ width: image.width, height: image.height })

test('eight 1280x720 images are 38,272 patches and over the 36,864 budget (A4)', () => {
  const estimate = estimateImages(messages(8), {
    catalog: null,
    resolveTarget: sourceTarget,
    patchBudget: 36_864,
  })
  assert.equal(estimate.imageCount, 8)
  assert.equal(estimate.attachmentBytes, 8_000)
  assert.equal(estimate.totalPatches, 38_272)
  assert.equal(estimate.budgetPatches, 36_864)
  assert.equal(estimate.overBudget, true)
  assert.equal(estimate.images.length, 8)
  assert.deepEqual(estimate.images[0].sent, { width: 1_280, height: 720 })
  assert.deepEqual(estimate.images[0].planned, { width: 1_288, height: 728 })
  assert.equal(estimate.images[0].patches, 4_784)
})

test('the sent dimensions are whatever the transport target returns', () => {
  const budgetTarget = (_catalog, image) => ({
    width: image.width === 1_280 ? 682 : image.width,
    height: image.height === 720 ? 384 : image.height,
  })
  const estimate = estimateImages(messages(1), {
    catalog: { id: 'p2-model', inputModalities: ['text', 'image'], imagePixelBudget: 512 * 512 },
    resolveTarget: budgetTarget,
    patchBudget: 36_864,
  })
  assert.deepEqual(estimate.images[0].sent, { width: 682, height: 384 })
  assert.deepEqual(estimate.images[0].planned, { width: 728, height: 420 })
  assert.equal(estimate.images[0].patches, 1_560)
  assert.equal(estimate.overBudget, false)
  assert.equal(estimate.unresolvedImageCount, 0)
  assert.equal(estimate.incomplete, false)
})

test('offloaded images are excluded and tool-result images are included', () => {
  const estimate = estimateImages([
    {
      role: 'user',
      content: [
        { type: 'image', attachment: IMAGE },
        { type: 'image', attachment: IMAGE, offloaded: true },
      ],
    },
    {
      role: 'tool',
      source: { kind: 'tool', callId: 'call-1' },
      toolCallId: 'call-1',
      isError: false,
      content: [{ type: 'image', attachment: { ...IMAGE, bytes: 99 } }],
    },
  ], { catalog: null, resolveTarget: sourceTarget, patchBudget: null })
  assert.equal(estimate.imageCount, 2)
  assert.equal(estimate.attachmentBytes, 1_099)
  assert.equal(estimate.images.length, 2)
  assert.equal(estimate.budgetPatches, null)
  assert.equal(estimate.overBudget, null)
})

test('an unresolvable attachment marks the estimate incomplete instead of throwing', () => {
  const estimate = estimateImages(messages(1), {
    catalog: null,
    resolveTarget: () => { throw new Error('unresolved attachment') },
    patchBudget: 36_864,
  })
  assert.equal(estimate.incomplete, true)
  assert.equal(estimate.unresolvedImageCount, 1)
  assert.equal(estimate.totalPatches, 0)
  assert.equal(estimate.overBudget, null)
  assert.deepEqual(estimate.images[0], { index: 0, error: 'unresolved' })
})

test('the estimate never stores attachment ids, names or content', () => {
  const serialized = JSON.stringify(estimateImages(messages(2), {
    catalog: null,
    resolveTarget: sourceTarget,
    patchBudget: 36_864,
  }))
  assert.equal(serialized.includes(IMAGE.attachmentId), false)
  assert.equal(serialized.includes('canary.png'), false)
  assert.equal(serialized.includes('image/png'), false)
})

test('the transport helper sends source dimensions for 1280x720, not patches', async (t) => {
  if (process.env.DSH_INSTALL_DIR === undefined) return t.skip('DSH_INSTALL_DIR is not set')
  const { loadHostModules } = await import('../src/anchor.js')
  const host = await loadHostModules(`${process.env.DSH_INSTALL_DIR}/package.json`)
  assert.deepEqual(host.deepseek.deepSeekRequestImageDimensions(1_280, 720), { width: 1_280, height: 720 })
  const budgeted = host.deepseek.resolveRequestImageTarget(
    { id: 'p2-model', imagePixelBudget: 512 * 512 },
    { width: 1_280, height: 720 },
  )
  assert.deepEqual({ width: budgeted.width, height: budgeted.height }, { width: 682, height: 384 })
})


test('overBudget is null when the budget is unknown or a subtotal is inconclusive', () => {
  const eight = messages(8)
  const knownTarget = (_catalog, image) => ({ width: image.width, height: image.height })
  assert.equal(estimateImages(eight, { catalog: null, resolveTarget: knownTarget, patchBudget: null }).overBudget, null)
  assert.equal(estimateImages([], { catalog: null, resolveTarget: knownTarget, patchBudget: 36_864 }).overBudget, false)
  assert.equal(estimateImages([], { catalog: null, resolveTarget: knownTarget, patchBudget: null }).overBudget, null)
  const second = { ...IMAGE, bytes: 1_001 }
  const unresolved = estimateImages([
    { role: 'user', content: [{ type: 'image', attachment: IMAGE }, { type: 'image', attachment: second }] },
  ], {
    catalog: null,
    resolveTarget: (_catalog, image) => {
      if (image === IMAGE) return { width: image.width, height: image.height }
      throw new Error('unresolved')
    },
    patchBudget: 36_864,
  })
  assert.equal(unresolved.overBudget, null)
  assert.equal(unresolved.totalPatches, 4_784)
  assert.equal(unresolved.incomplete, true)
  // A known subtotal already above the budget is conclusive even when another
  // attachment is unresolved.
  const above = estimateImages([
    { role: 'user', content: [{ type: 'image', attachment: IMAGE }, { type: 'image', attachment: second }] },
  ], {
    catalog: null,
    resolveTarget: (_catalog, image) => {
      if (image === IMAGE) return { width: image.width, height: image.height }
      throw new Error('unresolved')
    },
    patchBudget: 1_000,
  })
  assert.equal(above.overBudget, true)
})
