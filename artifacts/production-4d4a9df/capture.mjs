// Capture the shipped pi-ai Messages transport's actual HTTP request line, body
// and status for a tool-carrying transcript, without modifying the shipped
// client: wrap the global fetch it uses. Also drives the non-streaming
// messages.create path with the same tool declaration.
//
// Usage: node capture.mjs <port>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.join(HERE, '..', 'deployed-client-verification', 'harness', 'site');
const [port] = process.argv.slice(2);
const captureFile = path.join(HERE, 'fetch-capture.jsonl');
fs.writeFileSync(captureFile, '');

const realFetch = globalThis.fetch;
globalThis.fetch = async (input, init = {}) => {
  const record = {
    url: typeof input === 'string' ? input : input?.url,
    method: init.method ?? (typeof input === 'string' ? 'GET' : input?.method),
  };
  try {
    if (typeof init.body === 'string') record.body = JSON.parse(init.body);
  } catch {
    record.body = '<not JSON>';
  }
  const response = await realFetch(input, init);
  record.status = response.status;
  fs.appendFileSync(captureFile, JSON.stringify(record) + '\n');
  return response;
};

const pi = pathToFileURL(path.join(SITE, 'node_modules', '@earendil-works', 'pi-ai',
  'dist', 'api', 'anthropic-messages.js')).href;
const { default: Anthropic } = await import(pathToFileURL(path.join(SITE, 'node_modules',
  '@anthropic-ai', 'sdk', 'index.mjs')).href);
const context = JSON.parse(fs.readFileSync(path.join(HERE, 'context-tools.json'), 'utf8'));
const params = JSON.parse(fs.readFileSync(path.join(HERE, '..',
  'deployed-client-verification', 'harness', 'params.json'), 'utf8'));
const tool = {name: 'probe', description: 'A probe.', eager_input_streaming: true,
              input_schema: {type: 'object',
                             properties: {x: {type: 'string'}}, required: ['x']}};
params.tools = [tool];

function model(baseUrl) {
  return {
    id: 'deepseek-v4.1-flash', name: 'local ds41f', api: 'anthropic-messages',
    provider: 'local-ds41f', baseUrl, maxTokens: 16, contextWindow: 1048576,
    input: ['text', 'image'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
}

async function runStream(baseUrl) {
  const events = [];
  try {
    for await (const event of stream(model(baseUrl), context,
        { apiKey: 'local', maxRetries: 0, thinkingEnabled: false })) events.push(event);
  } catch (error) {
    events.push({ type: 'thrown', error: String(error) });
  }
  const terminal = events[events.length - 1];
  return {
    events: events.map(event => event.type),
    terminalError: terminal?.error?.errorMessage ?? terminal?.error ?? null,
    stopReason: terminal?.stopReason ?? null,
  };
}

async function runNonStream(baseUrl) {
  const client = new Anthropic({ apiKey: 'local', baseURL: baseUrl, maxRetries: 0 });
  try {
    await client.messages.create(params);
    return { ok: true };
  } catch (error) {
    return { ok: false, status: error?.status, message: String(error?.message ?? error) };
  }
}

const { stream } = await import(pi);
console.log(JSON.stringify({
  stream: await runStream(`http://127.0.0.1:${port}`),
  non_stream: await runNonStream(`http://127.0.0.1:${port}`),
}, null, 2));
