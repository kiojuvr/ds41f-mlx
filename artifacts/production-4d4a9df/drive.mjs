// Drive the shipped DSH 0.2.2-rc.5 deepseek adapter (dsh-llm-deepseek) against a
// local Messages endpoint with two images, without modifying the client. The
// durable upload index is a file path, so a second invocation reuses the file
// ids the first one uploaded -- the stale-id condition after a Runtime restart.
//
// Usage: drive.mjs <port> <upload-index.json> <out.json>
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const [port, indexPath, outFile] = process.argv.slice(2);
const LIB = '/Applications/DeepSeek Harness.app/Contents/Resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-llm-deepseek/lib/index.js';
const { DeepSeekAdapter, DeepSeekFileStore, DeepSeekUploadIndex } = await import(pathToFileURL(LIB).href);

const requests = [];
const realFetch = globalThis.fetch;
globalThis.fetch = async (input, init = {}) => {
  const url = typeof input === 'string' ? input : input.url;
  const method = init.method ?? (typeof input === 'string' ? 'GET' : (input.method ?? 'GET'));
  const response = await realFetch(input, init);
  const record = { method, path: new URL(url).pathname, status: response.status };
  if (!response.ok) record.body = await response.clone().text();
  requests.push(record);
  return response;
};

function loadImage(name) {
  const data = fs.readFileSync(path.join(HERE, 'images', name));
  const attachmentId = 'sha256:' + createHash('sha256').update(data).digest('hex');
  return {
    data,
    ref: { attachmentId, mediaType: 'image/png', bytes: data.byteLength, width: 640, height: 480, name },
  };
}

const images = new Map([['a.png', loadImage('a.png')], ['b.png', loadImage('b.png')]]);
const versions = new Map();
const attachments = {
  async readImageRequest(ref, target) {
    const data = images.get(ref.name).data;
    const variantId = 'sha256:' + createHash('sha256')
      .update(data).update('\0').update(JSON.stringify(target)).digest('hex');
    const version = {
      variantId, attachment: ref, data: new Uint8Array(data), mediaType: 'image/png',
      bytes: data.byteLength, width: ref.width, height: ref.height,
      depth: 'uchar', space: 'srgb', hasAlpha: false,
    };
    versions.set(variantId, version);
    return version;
  },
};

const connection = {
  baseURL: `http://127.0.0.1:${port}`,
  defaults: { thinking: 'disabled' },
  maxTokens: 64,
  defaultContextWindow: 1048576,
  models: [{ id: 'deepseek-flash', name: 'deepseek-flash', inputModalities: ['text', 'image'] }],
  streamIdleTimeoutMs: 120000,
  maxRequestFilesBytes: 128 * 1024 * 1024,
  maxInlineRequestImageBytes: 64 * 1024 * 1024,
  maxImagesPerRequest: 600,
  imageOffloadByteQuantum: 1,
  inlineImageOffloadByteQuantum: 1,
  imageOffloadCountQuantum: 1,
  filesApiTimeoutMs: 30000,
  filePolicy: { expiresAfterSeconds: 604800, refreshMarginSeconds: 60, quotaCleanupBatch: 1000 },
  retryPolicy: {},
};

const index = new DeepSeekUploadIndex(indexPath);
const store = new DeepSeekFileStore({ index });
const adapter = new DeepSeekAdapter({
  options: () => connection,
  resolveAuth: async () => ({ headers: { 'x-api-key': 'local' } }),
  resolveUserId: () => 'stale-file-id-e2e',
  resolveAttachments: () => attachments,
  resolveFiles: () => store,
  // No plugin-contributed top-level fields: the adapter merges `fields` into
  // the Messages body and commits `accept` after an accepted response.
  prepareExtensions: async () => ({ fields: {}, accept: async () => {} }),
});

const before = requests.length;
let terminal;
const text = [];
try {
  for await (const chunk of adapter.stream({
    model: 'deepseek-flash',
    system: 'stale Files-API id recovery probe',
    messages: [{
      role: 'user',
      content: [
        { type: 'image', attachment: images.get('a.png').ref },
        { type: 'image', attachment: images.get('b.png').ref },
        { type: 'text', text: 'Describe both images.' },
      ],
    }],
    maxTokens: 64,
  })) {
    if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') text.push(chunk.text);
  }
  terminal = { type: 'completed', text: text.join('') };
} catch (error) {
  terminal = {
    type: 'error', name: error?.name, code: error?.code, message: error?.message,
    cause: error?.cause?.message, text: text.join(''),
  };
}

const records = (() => {
  try { return JSON.parse(fs.readFileSync(indexPath, 'utf8')).records; } catch { return []; }
})();
const result = {
  port: Number(port),
  indexPath,
  terminal,
  requests: requests.slice(before),
  uploads: requests.slice(before).filter(r => r.method === 'POST' && r.path === '/v1/files').length,
  messages: requests.slice(before).filter(r => r.method === 'POST' && r.path === '/v1/messages').length,
  indexRecords: records.map(r => ({ attachmentId: r.attachmentId, fileId: r.fileId, expiresAt: r.expiresAt })),
};
fs.writeFileSync(outFile, JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify({ terminal: result.terminal, uploads: result.uploads, messages: result.messages, indexRecords: result.indexRecords.length }));
