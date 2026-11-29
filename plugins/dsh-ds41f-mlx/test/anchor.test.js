import { test } from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { loadHostModules } from '../src/anchor.js'

const INSTALL_ANCHOR = process.env.DSH_INSTALL_DIR === undefined
  ? null
  : join(process.env.DSH_INSTALL_DIR, 'package.json')

test('a bare import of the shipped package fails from the plugin tree', async () => {
  await assert.rejects(
    () => import('@deepseek-ai/dsh-llm-deepseek'),
    error => error.code === 'ERR_MODULE_NOT_FOUND',
  )
})

test('a missing install anchor fails with a clear diagnostic', async () => {
  await assert.rejects(
    () => loadHostModules(undefined),
    /installAnchor is unavailable/u,
  )
})

test('the installation anchor loads the host transport copy', async (t) => {
  if (INSTALL_ANCHOR === null) return t.skip('DSH_INSTALL_DIR is not set')
  const host = await loadHostModules(INSTALL_ANCHOR)
  assert.equal(host.identity.adapterExtendsHostLlmAdapter, true)
  assert.equal(typeof host.deepseek.DeepSeekAdapter, 'function')
  assert.equal(typeof host.deepseek.resolveAdapterOptions, 'function')
  assert.equal(typeof host.deepseek.resolveRequestImageTarget, 'function')
  assert.equal(typeof host.llm.LlmAdapter, 'function')
  assert.equal(typeof host.llm.isAgentLoopRequest, 'function')
  assert.equal(typeof host.llm.resolveImageAttachmentAccess, 'function')
  assert.match(host.paths.deepseekEntry, /app\.asar\/dsh\/node_modules\/@deepseek-ai\/dsh-llm-deepseek\/lib\/index\.js$/u)
  assert.match(host.versions['@deepseek-ai/dsh-llm-deepseek'], /^0\.2\.2-rc\./u)
})
