import { test } from 'node:test'
import assert from 'node:assert/strict'
import { isExpectedCapacityFailure, selectNewFailures } from '../index.js'

const OLD = {
  request_id: 'old-request',
  rejection_code: 'historical_image_coverage',
  stage: 'fresh_vision_workload',
  category: 'capacity_rejection',
  cache_outcome: 'no_candidate',
  capacity: { covered_images: 0, fresh_patches: 38272, patch_budget: 36864 },
}

const COLD = {
  request_id: 'cold-request',
  rejection_code: 'fresh_vision_patch_budget',
  stage: 'fresh_vision_workload',
  category: 'capacity_rejection',
  cache_outcome: 'no_candidate',
  capacity: { covered_images: 0, fresh_patches: 38272, patch_budget: 36864 },
}

test('the A5(c) check selects only the failure added by the cold request', () => {
  const selected = selectNewFailures({ failures: [OLD] }, { failures: [OLD, COLD] })
  assert.deepEqual(selected, [COLD])
  assert.equal(selected.some(failure => failure.rejection_code === 'historical_image_coverage'), false)
})

test('the exact capacity failure requires the cold fields, not any historical refusal', () => {
  assert.equal(isExpectedCapacityFailure(COLD), true)
  assert.equal(isExpectedCapacityFailure(OLD), false)
  assert.equal(isExpectedCapacityFailure({ ...COLD, capacity: { ...COLD.capacity, covered_images: 1 } }), false)
  assert.equal(isExpectedCapacityFailure({ ...COLD, capacity: { ...COLD.capacity, fresh_patches: 33488 } }), false)
  assert.equal(isExpectedCapacityFailure({ ...COLD, capacity: { ...COLD.capacity, patch_budget: 99999 } }), false)
  assert.equal(isExpectedCapacityFailure({ ...COLD, cache_outcome: 'partial' }), false)
})
