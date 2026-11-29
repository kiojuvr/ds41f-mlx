import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { PLANNER_DEFAULTS, imageTokenCount, planImageGrid } from '../src/grid.js'

const HERE = fileURLToPath(new URL('.', import.meta.url))
const FIXTURE = JSON.parse(readFileSync(join(HERE, 'fixtures', 'plan-image-grid.json'), 'utf8'))

test('the JS planner matches the installed Runtime planner fixture (A1)', () => {
  assert.equal(FIXTURE.cases.length, 10)
  for (const entry of FIXTURE.cases) {
    const planned = planImageGrid(entry.sent.width, entry.sent.height)
    assert.equal(planned.plannedWidth, entry.planned.width, `${entry.label}: planned width`)
    assert.equal(planned.plannedHeight, entry.planned.height, `${entry.label}: planned height`)
    assert.equal(planned.patches, entry.patches, `${entry.label}: patches`)
    assert.equal(planned.tokenWidth, entry.tokens.width, `${entry.label}: token width`)
    assert.equal(planned.tokenHeight, entry.tokens.height, `${entry.label}: token height`)
    assert.equal(imageTokenCount(planned.tokenHeight, planned.tokenWidth) <= PLANNER_DEFAULTS.maxImageTokens, true)
  }
})

test('the documented worked values are fixed', () => {
  assert.equal(planImageGrid(1280, 720).patches, 4_784)
  assert.equal(planImageGrid(1000, 1000).patches, 5_184)
  assert.equal(planImageGrid(300, 300).patches, 1_521)
  const eight = Array.from({ length: 8 }, () => planImageGrid(1280, 720).patches)
  assert.equal(eight.reduce((sum, value) => sum + value, 0), 38_272)
})

test('invalid dimensions are refused rather than silently planned', () => {
  assert.throws(() => planImageGrid(0, 720), /positive integers/u)
  assert.throws(() => planImageGrid(1280.5, 720), /positive integers/u)
  assert.throws(() => planImageGrid(-1, 720), /positive integers/u)
})
