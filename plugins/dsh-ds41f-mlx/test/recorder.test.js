import { test } from 'node:test'
import assert from 'node:assert/strict'
import { CallRecorder } from '../src/recorder.js'

const ROUTE = 'ds41f-mlx'
const SNAPSHOT = Object.freeze({
  status: 'ready',
  modelReady: true,
  contextLength: 1_048_576,
  patchBudget: 36_864,
})

function makeRecorder({ isLoop = () => true, estimate = null, visionRecord = false } = {}) {
  const records = []
  const log = { append: record => { records.push(record); return true } }
  const probe = { current: () => SNAPSHOT, isNotReadyFresh: () => false }
  const recorder = new CallRecorder({
    route: ROUTE,
    probe,
    log,
    defaultMaxTokens: 131_072,
    isAgentLoopRequest: isLoop,
    estimate,
    visionRecord,
    onError: (error, where) => { throw new Error(`${where}: ${error?.stack ?? error}`) },
  })
  return { recorder, records }
}

function request(sessionId, turn, step) {
  return {
    agent: {
      id: sessionId,
      session: { id: sessionId },
      model: { current: () => ({ provider: ROUTE, model: 'm' }) },
      options: { provider: ROUTE, model: 'm' },
    },
    turn,
    step,
  }
}

function options(sessionId, extra = {}) {
  return {
    provider: ROUTE,
    model: 'm',
    sessionId,
    maxTokens: 128,
    reasoningEffort: 'high',
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
    tools: [],
    ...extra,
  }
}

function event(sessionId, type, data) {
  return { session: { id: sessionId }, event: { type, data } }
}

function emit(recorder, sessionId, type, data) {
  const entry = event(sessionId, type, data)
  recorder.sessionEvent(entry.session, entry.event)
}

function chunks({ kind = 'stop', failure } = {}) {
  return (async function* generate() {
    yield { type: 'usage', usage: { inputTokens: 12, outputTokens: 2, cacheReadTokens: 0 } }
    yield { type: 'finish', reason: kind === 'error' ? { kind: 'error', failure } : { kind } }
  })()
}

async function consume(recorder, requestOptions, generator) {
  const stream = recorder.stream(requestOptions, () => generator)
  for await (const _chunk of stream) {
    // The recorder must pass every chunk through unchanged.
  }
}

function calls(records) {
  return records.filter(record => record.kind === 'call').sort((left, right) => left.seq - right.seq)
}

test('ordered single-use matching: 500, 500, 200 and a second normal turn', async () => {
  const { recorder, records } = makeRecorder()
  const sessionId = 'session-p2-retry'

  recorder.agentRequest(request(sessionId, 1, 1))
  await consume(recorder, options(sessionId), chunks({
    kind: 'error',
    failure: { code: 'SERVER', message: 'transient', status: 500, requestId: 'req-1' },
  }))
  emit(recorder, sessionId, 'assistant/attempt', { turn: 1, step: 1 })
  emit(recorder, sessionId, 'llm/retry', { provider: ROUTE, turn: 1, step: 1, retryId: 'retry-1' })

  emit(recorder, sessionId, 'llm/retry-started', { provider: ROUTE, turn: 1, step: 1, retryId: 'retry-1' })
  recorder.agentRequest(request(sessionId, 1, 1))
  await consume(recorder, options(sessionId), chunks({
    kind: 'error',
    failure: { code: 'SERVER', message: 'transient', status: 500, requestId: 'req-2' },
  }))
  emit(recorder, sessionId, 'assistant/attempt', { turn: 1, step: 1 })
  emit(recorder, sessionId, 'llm/retry', { provider: ROUTE, turn: 1, step: 1, retryId: 'retry-1' })

  emit(recorder, sessionId, 'llm/retry-started', { provider: ROUTE, turn: 1, step: 1, retryId: 'retry-1' })
  recorder.agentRequest(request(sessionId, 1, 1))
  await consume(recorder, options(sessionId), chunks({ kind: 'stop' }))
  emit(recorder, sessionId, 'assistant/message', { turn: 1, step: 1 })

  recorder.agentRequest(request(sessionId, 2, 1))
  await consume(recorder, options(sessionId), chunks({ kind: 'stop' }))
  emit(recorder, sessionId, 'assistant/message', { turn: 2, step: 1 })

  const callRecords = calls(records)
  assert.equal(callRecords.length, 4)
  assert.deepEqual(callRecords.map(record => [record.turn, record.step]), [[1, 1], [1, 1], [1, 1], [2, 1]])
  assert.deepEqual(callRecords.map(record => record.outcome), ['error', 'error', 'ok', 'ok'])
  assert.deepEqual(callRecords.map(record => record.failure?.code ?? null), ['SERVER', 'SERVER', null, null])
  assert.deepEqual(callRecords.map(record => record.failure?.requestId ?? null), ['req-1', 'req-2', null, null])
  assert.deepEqual(callRecords.map(record => record.retry), [
    { scheduled: true, started: false, retryId: 'retry-1' },
    { scheduled: true, started: true, retryId: 'retry-1' },
    { scheduled: false, started: true, retryId: 'retry-1' },
    { scheduled: false, started: false, retryId: null },
  ])
  assert.deepEqual(callRecords.map(record => record.finalizeReason), ['retry', 'retry', 'assistant', 'assistant'])
  assert.equal(recorder.sessions.get(sessionId).attempts.length, 0, 'confirmed attempts are released from state')
})

test('a session-title call is not an attempt and carries unknown coordinates', async () => {
  const { recorder, records } = makeRecorder({ isLoop: () => false })
  const sessionId = 'session-p2-title'
  await consume(recorder, options(sessionId, { purpose: 'session-title', messages: [{ role: 'user', content: [{ type: 'text', text: 'title' }] }] }), chunks())
  const callRecords = calls(records)
  assert.equal(callRecords.length, 1)
  assert.equal(callRecords[0].loop, false)
  assert.equal(callRecords[0].purpose, 'session-title')
  assert.equal(callRecords[0].turn, 'unknown')
  assert.equal(callRecords[0].step, 'unknown')
  assert.equal(callRecords[0].retry, 'unknown')
  assert.equal(callRecords[0].finalizeReason, 'non-loop')
})

test('a failure before the stream survives the step/end boundary', () => {
  const { recorder, records } = makeRecorder()
  const sessionId = 'session-p2-admit'
  recorder.agentRequest(request(sessionId, 1, 1))
  // The agent loop emits step/end before turn/end even when prepareCall threw.
  emit(recorder, sessionId, 'step/end', { turn: 1, step: 1 })
  emit(recorder, sessionId, 'turn/end', {
    turn: 1,
    reason: { kind: 'error', error: { message: 'not ready', code: 'SERVER' } },
  })
  assert.equal(records.length, 1)
  assert.equal(records[0].kind, 'failure')
  assert.equal(records[0].turn, 1)
  assert.equal(records[0].step, 1)
  assert.equal(records[0].failure.code, 'SERVER')
  assert.equal(records[0].failure.class, 'transient')
  assert.equal(records[0].retry, 'unknown')
  assert.equal(records[0].finalizeReason, 'boundary')
})

test('a loop stream with no durable assistant event expires as unknown coordinates', async () => {
  const { recorder, records } = makeRecorder()
  const sessionId = 'session-p2-unpaired'
  await consume(recorder, options(sessionId), chunks())
  emit(recorder, sessionId, 'turn/end', { turn: 1, reason: { kind: 'stop' } })
  const callRecords = calls(records)
  assert.equal(callRecords.length, 1)
  assert.equal(callRecords[0].turn, 'unknown')
  assert.equal(callRecords[0].step, 'unknown')
  assert.equal(callRecords[0].retry, 'unknown')
  assert.equal(callRecords[0].finalizeReason, 'boundary')
})

test('records leak no prompt, image identity or tool output', async () => {
  const canary = 'DS41F-P2-RECORDER-CANARY'
  const attachmentId = `sha256:${'b'.repeat(64)}`
  const { recorder, records } = makeRecorder()
  const sessionId = 'session-p2-privacy'
  recorder.agentRequest(request(sessionId, 1, 1))
  await consume(recorder, options(sessionId, {
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: canary },
          { type: 'image', attachment: { attachmentId, mediaType: 'image/png', bytes: 99, width: 64, height: 64, name: 'canary.png' } },
        ],
      },
      {
        id: 'tool-message',
        role: 'tool',
        source: { kind: 'tool', callId: 'call-1' },
        toolCallId: 'call-1',
        isError: false,
        content: [{ type: 'text', text: `tool output ${canary}` }],
      },
    ],
  }), chunks())
  emit(recorder, sessionId, 'assistant/message', { turn: 1, step: 1 })
  const serialized = JSON.stringify(records)
  assert.equal(callRecordsOf(records).length, 1)
  assert.equal(serialized.includes(canary), false)
  assert.equal(serialized.includes(attachmentId), false)
  assert.equal(serialized.includes('canary.png'), false)
  assert.equal(serialized.includes('tool output'), false)
  assert.equal(callRecordsOf(records)[0].imageCount, 1)
  assert.equal(callRecordsOf(records)[0].imageBytes, 99)
})

function callRecordsOf(records) {
  return records.filter(record => record.kind === 'call')
}


test('a long single session retains no confirmed attempts', async () => {
  const { recorder, records } = makeRecorder()
  const sessionId = 'session-p2-long-session'
  for (let turn = 1; turn <= 25; turn += 1) {
    recorder.agentRequest(request(sessionId, turn, 1))
    await consume(recorder, options(sessionId), chunks({ kind: 'stop' }))
    emit(recorder, sessionId, 'assistant/message', { turn, step: 1 })
  }
  const state = recorder.sessions.get(sessionId)
  assert.equal(state.attempts.length, 0)
  assert.equal(state.seq, 25)
  assert.equal(calls(records).length, 25)
})


test('the vision estimator records patches and prefix changes but never acts', async () => {
  const estimator = () => ({
    images: [{ index: 0, sent: { width: 1280, height: 720 }, planned: { width: 1288, height: 728 }, patches: 4784, attachmentBytes: 1000 }],
    imageCount: 1,
    attachmentBytes: 1000,
    totalPatches: 4784,
    budgetPatches: 36864,
    overBudget: false,
    incomplete: false,
  })
  const { recorder, records } = makeRecorder({
    estimate: estimator,
    visionRecord: true,
    isLoop: options => options.purpose === undefined,
  })
  const sessionId = 'session-p2-estimator'

  recorder.agentRequest(request(sessionId, 1, 1))
  await consume(recorder, options(sessionId), chunks({ kind: 'stop' }))
  emit(recorder, sessionId, 'assistant/message', { turn: 1, step: 1 })

  recorder.agentRequest(request(sessionId, 2, 1))
  await consume(recorder, options(sessionId, {
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'hello' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'answer' }], source: { kind: 'model', provider: ROUTE, model: 'm' } },
    ],
  }), chunks({ kind: 'stop' }))
  emit(recorder, sessionId, 'assistant/message', { turn: 2, step: 1 })

  await consume(recorder, options(sessionId, { purpose: 'session-title' }), chunks({ kind: 'stop' }))

  const callRecords = calls(records)
  assert.equal(callRecords[0].estimator.totalPatches, 4784)
  assert.equal(callRecords[0].requestShapeChanged, false)
  assert.equal(callRecords[1].requestShapeChanged, true)
  assert.equal(callRecords.length, 3)
  assert.equal(callRecords[2].estimator, null)
  assert.equal(Object.hasOwn(callRecords[2], 'requestShapeChanged'), false)
})

test('an over-budget estimate is recorded without offload or chunk rewriting (A4)', async () => {
  const overBudget = {
    images: [],
    imageCount: 8,
    attachmentBytes: 8000,
    totalPatches: 38272,
    budgetPatches: 36864,
    overBudget: true,
    incomplete: false,
  }
  const { recorder, records } = makeRecorder({ estimate: () => overBudget, visionRecord: true })
  const sessionId = 'session-p2-inert'
  const streamed = []
  const original = chunks({ kind: 'stop' })
  const stream = recorder.stream(options(sessionId), () => {
    return (async function* passthrough() {
      for await (const chunk of original) {
        streamed.push(chunk)
        yield chunk
      }
    })()
  })
  for await (const _chunk of stream) { /* consume */ }
  emit(recorder, sessionId, 'assistant/message', { turn: 1, step: 1 })
  const call = calls(records)[0]
  assert.equal(call.estimator.overBudget, true)
  assert.equal(call.estimator.totalPatches, 38272)
  assert.deepEqual(streamed.map(chunk => chunk.type), ['usage', 'finish'])
  assert.equal(JSON.stringify(streamed).includes('IMAGE_OFFLOAD_REQUIRED'), false)
})
