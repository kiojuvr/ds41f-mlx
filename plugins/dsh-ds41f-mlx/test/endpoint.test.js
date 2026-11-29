import { test } from 'node:test'
import assert from 'node:assert/strict'
import { endpointVerdict, officialConnectionBaseURL, publicOrigin } from '../src/endpoint.js'

const STOCK = 'https://api.deepseek.com'
const OFFICIAL_NAME = '@deepseek-ai/dsh-llm-deepseek-api-key'

/** A loader stand-in exposing only the entry iterator the resolver uses. */
function loaderOf(...entries) {
  return {
    *entries() {
      yield* entries
    },
  }
}

function entry(name, config, id = 'llm-deepseek') {
  return { options: { id, name, config } }
}

test('the public origin comes from the shipped constant, with a literal fallback', () => {
  assert.equal(publicOrigin({ PUBLIC_BASE_URL: 'https://api.deepseek.com/anthropic' }), STOCK)
  assert.equal(publicOrigin({}), STOCK)
  assert.equal(publicOrigin({ PUBLIC_BASE_URL: 'not a url' }), STOCK)
  assert.equal(publicOrigin(null), STOCK)
})

test('the official connection endpoint is reused, with the entry id', () => {
  const loader = loaderOf(entry(OFFICIAL_NAME, { baseURL: 'http://mac-studio:8000' }))
  assert.deepEqual(officialConnectionBaseURL(loader, STOCK), {
    baseURL: 'http://mac-studio:8000',
    entryId: 'llm-deepseek',
  })
})

test('the stock official origin is never reused', () => {
  // Inheriting api.deepseek.com would send prompts to the public API under a
  // route that promises a local Runtime and no credential.
  const loader = loaderOf(entry(OFFICIAL_NAME, { baseURL: `${STOCK}/anthropic` }))
  assert.equal(officialConnectionBaseURL(loader, STOCK), null)
})

test('only an official connection entry contributes an endpoint', () => {
  const loader = loaderOf(
    entry('@deepseek-ai/dsh-llm-other', { baseURL: 'http://elsewhere:8000' }),
    entry(OFFICIAL_NAME, { baseURL: 'http://mac-studio:8000' }),
  )
  assert.equal(officialConnectionBaseURL(loader, STOCK).baseURL, 'http://mac-studio:8000')
})

test('an unusable loader or config contributes nothing', () => {
  assert.equal(officialConnectionBaseURL(undefined, STOCK), null)
  assert.equal(officialConnectionBaseURL({}, STOCK), null)
  assert.equal(officialConnectionBaseURL({ entries() { throw new Error('closed') } }, STOCK), null)
  assert.equal(officialConnectionBaseURL(loaderOf(entry(OFFICIAL_NAME, undefined)), STOCK), null)
  assert.equal(officialConnectionBaseURL(loaderOf(entry(OFFICIAL_NAME, { baseURL: '' })), STOCK), null)
  assert.equal(officialConnectionBaseURL(loaderOf(entry(OFFICIAL_NAME, { baseURL: 'not a url' })), STOCK), null)
  assert.equal(officialConnectionBaseURL(loaderOf(entry(OFFICIAL_NAME, { baseURL: 8000 })), STOCK), null)
})

test('a reached endpoint needs the Runtime contract to count as a match', () => {
  assert.equal(endpointVerdict({ reachable: true, healthKnown: true, modelReady: true, patchBudget: null }), 'match')
  assert.equal(endpointVerdict({ reachable: true, healthKnown: false, modelReady: null, patchBudget: 36_864 }), 'match')
  // A public API answers, but with neither contract: never mount the route.
  assert.equal(endpointVerdict({ reachable: true, healthKnown: false, modelReady: null, patchBudget: null }), 'mismatch')
  assert.equal(endpointVerdict({ reachable: true, healthKnown: true, modelReady: null, patchBudget: null }), 'mismatch')
})

test('an endpoint that did not answer stays undetermined so a late Runtime still mounts', () => {
  assert.equal(endpointVerdict(null), 'unknown')
  assert.equal(endpointVerdict(undefined), 'unknown')
  assert.equal(endpointVerdict({ reachable: false, healthKnown: false, modelReady: null, patchBudget: null }), 'unknown')
})
