import fs from 'node:fs';
import path from 'node:path';
import { stream as messagesStream } from './site/node_modules/@earendil-works/pi-ai/dist/api/anthropic-messages.js';
import Anthropic from './site/node_modules/@anthropic-ai/sdk/index.mjs';
import { retryProviderRequest } from './site/node_modules/@earendil-works/pi-ai/dist/utils/provider-retry.js';

const [site, newPort, oldPort, contextFile, paramsFile, newLog, oldLog, dshRoot] = process.argv.slice(2);
const context = JSON.parse(fs.readFileSync(contextFile, 'utf8'));
const params = JSON.parse(fs.readFileSync(paramsFile, 'utf8'));

function count(log) {
  if (!fs.existsSync(log)) return 0;
  return fs.readFileSync(log, 'utf8').trim().split('\n').filter(Boolean).length;
}
function model(baseUrl) {
  return {
    id: 'deepseek-v4.1-flash', name: 'local ds41f', api: 'anthropic-messages',
    provider: 'local-ds41f', baseUrl, maxTokens: 16, contextWindow: 1048576,
    input: ['text', 'image'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
}
async function runStream(baseUrl, log, maxRetries) {
  const before = count(log);
  const events = [];
  const stream = messagesStream(model(baseUrl), context, {
    apiKey: 'local', maxRetries, thinkingEnabled: false,
  });
  for await (const event of stream) events.push(event);
  const terminal = events[events.length - 1];
  const message = terminal?.type === 'error' ? terminal.error
    : terminal?.type === 'done' ? terminal.message : undefined;
  return {
    events: events.map(e => e.type),
    stopReason: message?.stopReason,
    errorMessage: message?.errorMessage,
    requests: count(log) - before,
  };
}
async function runNonStream(baseUrl, log, maxRetries) {
  const before = count(log);
  const client = new Anthropic({ apiKey: 'local', baseURL: baseUrl, maxRetries: 0 });
  let result = { attempts: 0 };
  try {
    await retryProviderRequest(() => client.messages.create(params), { maxRetries });
    result = { ...result, ok: true };
  } catch (error) {
    result = {
      ...result,
      status: error?.status, type: error?.type, name: error?.name,
      errorMessage: error instanceof Error ? error.message : String(error),
    };
  }
  return { ...result, requests: count(log) - before };
}

// Load the shipped DSH classifier and retry-policy defaults by executing the
// shipped function text verbatim; no reimplementation.
const piAi = fs.readFileSync(path.join(dshRoot, 'dsh-llm-pi-ai/lib/index.js'), 'utf8');
const llmError = fs.readFileSync(path.join(dshRoot, 'dsh-llm/lib/types/error.js'), 'utf8');
const retryPolicy = fs.readFileSync(path.join(dshRoot, 'dsh-llm/lib/types/retry-policy.js'), 'utf8');
const functionText = (source, name) => {
  const match = source.match(new RegExp(`(function ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n\\})`));
  if (!match) throw new Error(`missing ${name}`);
  return match[1];
};
const constText = (source, name) => {
  const match = source.match(new RegExp(`(const ${name} = [^;]+;)`));
  if (!match) throw new Error(`missing ${name}`);
  return match[1];
};
const classify = new Function(
  'isQuotaExceededError', 'QUOTA_EXCEEDED_CODE',
  [constText(piAi, 'LEADING_HTTP_STATUS'), functionText(piAi, 'classifyPiAiError'),
   'return classifyPiAiError;'].join('\n'),
)(new Function([functionText(llmError, 'isQuotaExceededError'),
                'return isQuotaExceededError;'].join('\n'))(),
  new Function([constText(llmError, 'QUOTA_EXCEEDED_CODE'),
                'return QUOTA_EXCEEDED_CODE;'].join('\n'))());
const emptyCode = new Function([constText(llmError, 'EMPTY_RESPONSE_CODE'),
                                'return EMPTY_RESPONSE_CODE;'].join('\n'))();
const defaults = new Function('EMPTY_RESPONSE_CODE',
  [constText(retryPolicy, 'DEFAULT_RETRYABLE_CODES'),
   'return DEFAULT_RETRYABLE_CODES;'].join('\n'))(emptyCode);

const results = {
  classifier: { source: piAi.length, defaultRetryableCodes: defaults },
  new_stream: await runStream(`http://127.0.0.1:${newPort}`, newLog, 5),
  old_stream: await runStream(`http://127.0.0.1:${oldPort}`, oldLog, 5),
  new_non_stream: await runNonStream(`http://127.0.0.1:${newPort}`, newLog, 2),
  old_non_stream: await runNonStream(`http://127.0.0.1:${oldPort}`, oldLog, 2),
};
for (const key of ['new_stream', 'old_stream', 'new_non_stream', 'old_non_stream']) {
  const message = results[key].errorMessage ?? '';
  results[key].dshFailureCode = classify(message);
  results[key].retriedByDefaultPolicy = defaults.includes(results[key].dshFailureCode);
}
console.log(JSON.stringify(results, null, 2));
