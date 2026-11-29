import { test } from 'node:test'
import assert from 'node:assert/strict'
import { failureClass, projectCall, projectFailure, projectUsage } from '../src/projection.js'

const CANARY = 'DS41F-P2-CANARY-PROMPT'
const ATTACHMENT_ID = `sha256:${'a'.repeat(64)}`
const IMAGE = Object.freeze({
  attachmentId: ATTACHMENT_ID,
  mediaType: 'image/png',
  bytes: 1_234,
  width: 1_280,
  height: 720,
  name: 'canary-image-name.png',
})

function options(overrides = {}) {
  return {
    provider: 'ds41f-mlx',
    model: 'ds41f-p2-model',
    sessionId: 'session-p2-projection',
    maxTokens: 128,
    reasoningEffort: 'high',
    system: `system ${CANARY}`,
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: CANARY },
          { type: 'image', attachment: IMAGE },
          { type: 'image', attachment: IMAGE, offloaded: true },
        ],
      },
      {
        id: 'message-tool',
        role: 'tool',
        source: { kind: 'tool', callId: 'call-1' },
        toolCallId: 'call-1',
        isError: false,
        content: [{ type: 'text', text: `tool output ${CANARY}` }],
      },
    ],
    tools: [
      { name: 'bash', description: 'run a command', parameters: {} },
      { name: 'read', description: 'read a file', parameters: {} },
    ],
    purpose: undefined,
    ...overrides,
  }
}

test('counts retained images and bytes and never stores content', () => {
  const projection = projectCall(options(), { defaultMaxTokens: 131_072, probe: null, loop: true })
  assert.equal(projection.sessionId, 'session-p2-projection')
  assert.equal(projection.loop, true)
  assert.equal(projection.msgCount, 2)
  assert.equal(projection.imageCount, 1, 'offloaded images are not counted as retained')
  assert.equal(projection.imageBytes, 1_234)
  assert.equal(projection.maxTokens, 128)
  assert.equal(projection.effectiveMaxTokens, 128)
  assert.equal(projection.effort, 'high')
  assert.equal(projection.purpose, null)
  const serialized = JSON.stringify(projection)
  assert.equal(serialized.includes(CANARY), false)
  assert.equal(serialized.includes(ATTACHMENT_ID), false)
  assert.equal(serialized.includes('canary-image-name'), false)
  assert.equal(serialized.includes('tool output'), false)
  assert.equal(serialized.includes('bash'), false, 'tool names stay inside the digest, not the record')
  assert.match(projection.digest, /^[0-9a-f]{64}$/u)
})

test('the prefix digest is structural and changes with structure', () => {
  const base = projectCall(options(), { defaultMaxTokens: 131_072, probe: null, loop: true })
  const sameShape = projectCall(options({ messages: options().messages }), { defaultMaxTokens: 131_072, probe: null, loop: true })
  assert.equal(base.digest, sameShape.digest)
  const textChanged = projectCall(options({
    messages: [{ role: 'user', content: [{ type: 'text', text: `${CANARY}!` }] }],
  }), { defaultMaxTokens: 131_072, probe: null, loop: true })
  assert.notEqual(base.digest, textChanged.digest)
  const imageChanged = projectCall(options({
    messages: [{
      role: 'user',
      content: [{ type: 'image', attachment: { ...IMAGE, width: 640 } }],
    }],
  }), { defaultMaxTokens: 131_072, probe: null, loop: true })
  assert.notEqual(base.digest, imageChanged.digest)
  const toolChanged = projectCall(options({
    tools: [{ name: 'grep', description: '', parameters: {} }],
  }), { defaultMaxTokens: 131_072, probe: null, loop: true })
  assert.notEqual(base.digest, toolChanged.digest)
})

test('the effective output value falls back to the configured default', () => {
  const projection = projectCall(options({ maxTokens: undefined }), {
    defaultMaxTokens: 131_072,
    probe: null,
    loop: true,
  })
  assert.equal(projection.maxTokens, null)
  assert.equal(projection.effectiveMaxTokens, 131_072)
})

test('the probe snapshot is reduced to content-free facts', () => {
  const projection = projectCall(options(), {
    defaultMaxTokens: 131_072,
    loop: true,
    probe: {
      status: 'ready',
      modelReady: true,
      contextLength: 1_048_576,
      patchBudget: 36_864,
      modelsError: 'ignored',
    },
  })
  assert.deepEqual(projection.probe, {
    status: 'ready',
    modelReady: true,
    contextLength: 1_048_576,
    patchBudget: 36_864,
  })
})

test('failure classification is fixed and content-free', () => {
  assert.equal(failureClass(null), null)
  assert.equal(failureClass({ code: 'INVALID_REQUEST', status: 400 }), 'refusal-suspect')
  assert.equal(failureClass({ code: 'INVALID_REQUEST', message: 'aggregate image patch budget exceeded (fresh Vision workload)' }), 'refusal-suspect')
  assert.equal(failureClass({ code: 'INVALID_REQUEST', message: 'malformed request' }), 'other')
  assert.equal(failureClass({ code: 'TRANSPORT' }), 'transient')
  assert.equal(failureClass({ code: 'SERVER', status: 500 }), 'transient')
  assert.equal(failureClass({ code: 'TIMEOUT' }), 'transient')
  assert.equal(failureClass({ code: 'AUTH' }), 'auth')
  assert.equal(failureClass({ code: 'ABORTED' }), 'aborted')
  assert.equal(failureClass({ code: 'UNKNOWN' }), 'other')
  const failure = projectFailure({
    code: 'INVALID_REQUEST',
    status: 400,
    requestId: 'req-1',
    message: `leak ${CANARY}`,
  })
  assert.deepEqual(failure, {
    code: 'INVALID_REQUEST',
    status: 400,
    requestId: 'req-1',
    class: 'refusal-suspect',
  })
  const serialized = JSON.stringify(failure)
  assert.equal(serialized.includes(CANARY), false)
})

test('usage maps to the log vocabulary', () => {
  assert.equal(projectUsage(undefined), null)
  assert.deepEqual(projectUsage({
    inputTokens: 10,
    outputTokens: 2,
    cacheReadTokens: 7,
    cacheWriteTokens: 0,
    reasoningTokens: 1,
  }), {
    input: 10,
    output: 2,
    cacheRead: 7,
    cacheWrite: 0,
    reasoning: 1,
  })
})
