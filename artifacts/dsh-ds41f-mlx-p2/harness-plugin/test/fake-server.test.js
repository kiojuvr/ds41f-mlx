import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createFakeServer } from '../index.js'

async function start(scenario = 'wire') {
  const state = {
    health: 'ready',
    scenario,
    conversationAttempts: 0,
    listening: false,
    requestSeq: 0,
    titleSeq: 0,
  }
  const wire = []
  const events = []
  const server = createFakeServer({
    state,
    probeModelId: 'p2-model',
    wire,
    rec: event => events.push(event),
  })
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  return {
    baseURL: `http://127.0.0.1:${server.address().port}`,
    state,
    wire,
    events,
    close: () => new Promise(resolve => server.close(resolve)),
  }
}

async function post(baseURL, body) {
  const response = await fetch(`${baseURL}/v1/messages`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      accept: 'text/event-stream',
      'x-deepseek-harness-session-id': 'session-p2-fake-test',
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify(body),
  })
  return { status: response.status, text: await response.text(), headers: response.headers }
}

const CONVERSATION = {
  model: 'p2-model',
  max_tokens: 128,
  stream: true,
  thinking: { type: 'enabled' },
  output_config: { effort: 'high' },
  messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
  tools: [{ name: 'bash', description: 'run', input_schema: {} }],
}

test('the fake server uses the configured model id in SSE responses', async () => {
  const server = await start('wire')
  try {
    const response = await post(server.baseURL, CONVERSATION)
    assert.equal(response.status, 200)
    assert.match(response.text, /"model":"p2-model"/u)
    assert.match(response.text, /P2_OUTPUT_CANARY/u)
    assert.equal(server.events.filter(event => event.kind === 'fake-server-error').length, 0)
  } finally {
    await server.close()
  }
})

test('a title request (no tools) gets a 200 SSE response', async () => {
  const server = await start('wire')
  try {
    const response = await post(server.baseURL, {
      model: 'p2-model',
      max_tokens: 4096,
      stream: true,
      thinking: { type: 'disabled' },
      messages: [{ role: 'user', content: [{ type: 'text', text: 'title' }] }],
    })
    assert.equal(response.status, 200)
    assert.match(response.text, /p2 title ok/u)
    assert.equal(server.state.conversationAttempts, 0)
  } finally {
    await server.close()
  }
})

test('a refusal scenario answers 400 with a request id and no retry signal', async () => {
  const server = await start('refusal')
  try {
    const response = await post(server.baseURL, CONVERSATION)
    assert.equal(response.status, 400)
    assert.equal(response.headers.get('x-request-id'), 'p2-reqid-refusal-1')
    const body = JSON.parse(response.text)
    assert.equal(body.error.code, 'fresh_vision_patch_budget')
    assert.equal(body.error.capacity.patch_budget, 36_864)
  } finally {
    await server.close()
  }
})

test('the retry scenario answers 500, 500, 200 in order', async () => {
  const server = await start('retry')
  try {
    const first = await post(server.baseURL, CONVERSATION)
    const second = await post(server.baseURL, CONVERSATION)
    const third = await post(server.baseURL, CONVERSATION)
    assert.deepEqual([first.status, second.status, third.status], [500, 500, 200])
    assert.equal(server.state.conversationAttempts, 3)
    assert.equal(server.events.filter(event => event.kind === 'fake-server-error').length, 0)
  } finally {
    await server.close()
  }
})
