/**
 * Resolve the DeepSeek transport from the launcher-owned DSH installation.
 *
 * A profile-installed bundle lives under `$DSH_PROFILE_DIR/node_modules`, so a
 * bare `import('@deepseek-ai/dsh-llm-deepseek')` fails with
 * `ERR_MODULE_NOT_FOUND` (P1). The launcher exposes
 * `ctx.profileContext.installAnchor`, the shipped `@deepseek-ai/dsh/package.json`;
 * a `createRequire` rooted there resolves the host's package, and a dynamic
 * import of its entry loads the same module instance the Host already uses.
 */
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const DEEPSEEK_PACKAGE = '@deepseek-ai/dsh-llm-deepseek'
const LLM_PACKAGE = '@deepseek-ai/dsh-llm'
const REQUIRED_DEEPSEEK_EXPORTS = [
  'DeepSeekAdapter',
  'resolveAdapterOptions',
  'resolveRequestImageTarget',
]
const REQUIRED_LLM_EXPORTS = [
  'LlmAdapter',
  'LlmError',
  'isAgentLoopRequest',
  'resolveImageAttachmentAccess',
]

/** Read a package version without making the read fatal. */
function packageVersion(packageJsonPath) {
  try {
    const parsed = JSON.parse(readFileSync(packageJsonPath, 'utf8'))
    return typeof parsed.version === 'string' ? parsed.version : null
  } catch {
    return null
  }
}

/** Resolve one package's ESM entry through the installation anchor. */
function resolveShipped(requireFromAnchor, name) {
  let packageJsonPath
  try {
    packageJsonPath = requireFromAnchor.resolve(`${name}/package.json`)
  } catch (error) {
    throw new Error(
      `ds41f-mlx: cannot resolve ${name} from the installed Harness; the bundle requires the shipped transport (${error?.code ?? error})`,
    )
  }
  const entry = join(dirname(packageJsonPath), 'lib', 'index.js')
  return {
    packageJsonPath,
    entry,
    version: packageVersion(packageJsonPath),
    url: pathToFileURL(entry).href,
  }
}

/** Import one resolved entry and report a precise missing-export diagnostic. */
async function importEntry(resolved, name, required) {
  let module
  try {
    module = await import(resolved.url)
  } catch (error) {
    throw new Error(
      `ds41f-mlx: cannot load ${name} ${resolved.version ?? '(unknown version)'} from ${resolved.url}: ${error?.message ?? error}`,
    )
  }
  const missing = required.filter(key => typeof module[key] === 'undefined')
  if (missing.length > 0) {
    throw new Error(
      `ds41f-mlx: ${name} ${resolved.version ?? '(unknown version)'} does not export ${missing.join(', ')}; this DSH release is not supported by the P2 bundle`,
    )
  }
  return module
}

/**
 * Load the host's DeepSeek transport and LLM vocabulary.
 * @param {string} installAnchor - `ctx.profileContext.installAnchor`.
 * @returns {Promise<{deepseek: object, llm: object, versions: object, identity: object}>}
 */
export async function loadHostModules(installAnchor) {
  if (typeof installAnchor !== 'string' || installAnchor.length === 0) {
    throw new Error(
      'ds41f-mlx: ctx.profileContext.installAnchor is unavailable; this bundle must be launched by dsh inside a profile',
    )
  }
  const requireFromAnchor = createRequire(installAnchor)
  const deepseekPath = resolveShipped(requireFromAnchor, DEEPSEEK_PACKAGE)
  const llmPath = resolveShipped(requireFromAnchor, LLM_PACKAGE)
  const deepseek = await importEntry(deepseekPath, DEEPSEEK_PACKAGE, REQUIRED_DEEPSEEK_EXPORTS)
  const llm = await importEntry(llmPath, LLM_PACKAGE, REQUIRED_LLM_EXPORTS)
  const identity = Object.freeze({
    adapterExtendsHostLlmAdapter: deepseek.DeepSeekAdapter.prototype instanceof llm.LlmAdapter,
  })
  if (!identity.adapterExtendsHostLlmAdapter) {
    throw new Error(
      'ds41f-mlx: the imported DeepSeek transport is not an instance of the Host LLM base class; two module copies are loaded',
    )
  }
  return Object.freeze({
    deepseek,
    llm,
    versions: Object.freeze({
      [DEEPSEEK_PACKAGE]: deepseekPath.version,
      [LLM_PACKAGE]: llmPath.version,
    }),
    identity,
    paths: Object.freeze({
      installAnchor,
      deepseekEntry: deepseekPath.url,
      llmEntry: llmPath.url,
    }),
  })
}
