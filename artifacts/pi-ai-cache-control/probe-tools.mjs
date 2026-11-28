// Capture the request envelope pi-ai builds when the transcript declares tools.
// Uses a fetch stub that returns one 400, so no server or model is needed; the
// body is the evidence that tool declarations carry eager_input_streaming.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.join(HERE, '..', 'deployed-client-verification', 'harness', 'site');
const context = JSON.parse(fs.readFileSync(path.join(HERE, 'context-system.json'), 'utf8'));
const tool = {name: 'probe', description: 'A probe.',
              parameters: {type: 'object', properties: {x: {type: 'string'}}, required: ['x']}};
context.messages[0].toolsAdded = [tool];

let captured = null;
globalThis.fetch = async (input, init = {}) => {
  captured = {url: String(input), body: JSON.parse(init.body)};
  return new Response(JSON.stringify({type: 'error', error: {
    type: 'invalid_request_error', message: 'capture only'}}),
    {status: 400, headers: {'content-type': 'application/json'}});
};

const pi = pathToFileURL(path.join(SITE, 'node_modules', '@earendil-works', 'pi-ai',
  'dist', 'api', 'anthropic-messages.js')).href;
const { stream } = await import(pi);
const model = {
  id: 'deepseek-v4.1-flash', name: 'local ds41f', api: 'anthropic-messages',
  provider: 'local-ds41f', baseUrl: 'http://127.0.0.1:1', maxTokens: 16,
  contextWindow: 1048576, input: ['text', 'image'],
  cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0},
};
try {
  for await (const _ of stream(model, context,
      {apiKey: 'local', maxRetries: 0, thinkingEnabled: false})) { /* capture only */ }
} catch { /* the stub's 400 ends the stream */ }

const breakpoints = [];
const walk = (value, where) => {
  if (Array.isArray(value)) value.forEach((item, index) => walk(item, `${where}[${index}]`));
  else if (value && typeof value === 'object') {
    for (const [key, child] of Object.entries(value)) {
      if (key === 'cache_control') breakpoints.push([`${where}/${key}`, child]);
      else walk(child, `${where}/${key}`);
    }
  }
};
walk(captured.body, '');
fs.writeFileSync(path.join(HERE, 'tool-request-body.json'), JSON.stringify({
  url: captured.url,
  breakpoints,
  tools: captured.body.tools,
  body: captured.body,
}, null, 2) + '\n');
console.log(JSON.stringify({url: captured.url, breakpoints,
  tool_fields: (captured.body.tools ?? []).map(tool => Object.keys(tool))}, null, 2));
