/**
 * Bounded, append-only, content-free attempt log.
 *
 * One JSONL file per UTC day under `log.dir`, one rotation shard suffix when a
 * file reaches `log.maxBytes`, and at most `log.maxFiles` files retained. Files
 * are created 0600 inside a 0700 directory. A write failure is warned once and
 * never fails a model request.
 */
import {
  chmodSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  statSync,
  unlinkSync,
  writeSync,
} from 'node:fs'
import { join } from 'node:path'

const FILE_PATTERN = /^attempts-\d{8}(?:-\d+)?\.jsonl$/u
const DAY_PREFIX = 'attempts-'

/**
 * Keep totals but drop per-image detail when one record would exceed the file
 * budget. The estimator's totals remain useful; the omitted detail is counted.
 */
function compactOversized(record) {
  const estimator = record?.estimator
  if (estimator === null || typeof estimator !== 'object' || !Array.isArray(estimator.images)
    || estimator.images.length === 0) {
    return null
  }
  return {
    ...record,
    estimator: {
      ...estimator,
      images: [],
      imagesTruncated: true,
      imageDetailsOmitted: estimator.images.length,
    },
  }
}

/** UTC day token used in file names. */
function utcDay(date) {
  return date.toISOString().slice(0, 10).replaceAll('-', '')
}

/** Shard number for one file name: the base file is 0, then -1, -2, ...; unknown is newest-unknown. */
function shardNumber(name) {
  const rest = name.slice(DAY_PREFIX.length + 8)
  if (rest === '.jsonl') return 0
  const match = /^-(\d+)\.jsonl$/u.exec(rest)
  return match === null ? Number.MAX_SAFE_INTEGER : Number.parseInt(match[1], 10)
}

/** Sort shard names for one day: base first, then numeric shards. */
function sortShardNames(left, right) {
  return shardNumber(left) - shardNumber(right) || left.localeCompare(right)
}

/** Chronological order across days, then shard order inside a day. */
function sortFileNames(left, right) {
  const day = name => name.slice(DAY_PREFIX.length, DAY_PREFIX.length + 8)
  const dayOrder = day(left).localeCompare(day(right))
  return dayOrder !== 0 ? dayOrder : sortShardNames(left, right)
}

export class AttemptLog {
  /**
   * @param {object} options
   * @param {string} options.dir - absolute log directory.
   * @param {number} options.maxBytes - per-file byte bound.
   * @param {number} options.maxFiles - total file bound.
   * @param {boolean} options.enabled - independent switch.
   * @param {object} [options.logger] - plugin logger (`warn`).
   * @param {() => Date} [options.now] - clock seam.
   */
  constructor({ dir, maxBytes, maxFiles, enabled, logger, now = () => new Date() }) {
    this.dir = dir
    this.maxBytes = maxBytes
    this.maxFiles = maxFiles
    this.enabled = enabled
    this.logger = logger
    this.now = now
    this.fd = null
    this.file = null
    this.day = null
    this.size = 0
    this.warned = false
    this.oversizedWarned = false
    this.statsState = {
      calls: 0,
      failures: 0,
      probes: 0,
      refusals: 0,
      lastCall: null,
      lastFailure: null,
      lastRefusal: null,
      lastProbeAt: null,
    }
  }

  /** In-memory counters for the status command; never content. */
  stats() {
    return Object.freeze({
      ...this.statsState,
      lastCall: this.statsState.lastCall === null ? null : Object.freeze({ ...this.statsState.lastCall }),
      lastFailure: this.statsState.lastFailure === null ? null : Object.freeze({ ...this.statsState.lastFailure }),
      lastRefusal: this.statsState.lastRefusal === null ? null : Object.freeze({ ...this.statsState.lastRefusal }),
    })
  }

  track(record) {
    const at = typeof record.ts === 'string' ? record.ts : new Date().toISOString()
    if (record.kind === 'call') {
      this.statsState.calls += 1
      this.statsState.lastCall = {
        at,
        outcome: record.outcome ?? null,
        turn: record.turn ?? null,
        step: record.step ?? null,
        model: record.model ?? null,
        estimator: record.estimator === undefined || record.estimator === null
          ? null
          : {
            totalPatches: record.estimator.totalPatches ?? null,
            budgetPatches: record.estimator.budgetPatches ?? null,
            overBudget: record.estimator.overBudget ?? null,
          },
      }
      if (record.failure !== null && record.failure !== undefined) {
        this.statsState.failures += 1
        this.trackFailure(record.failure, at)
      }
    } else if (record.kind === 'failure') {
      this.statsState.failures += 1
      this.trackFailure(record.failure, at)
    } else if (record.kind === 'probe') {
      this.statsState.probes += 1
      this.statsState.lastProbeAt = at
    }
  }

  trackFailure(failure, at) {
    const entry = {
      at,
      code: failure?.code ?? null,
      status: failure?.status ?? null,
      requestId: failure?.requestId ?? null,
      class: failure?.class ?? null,
    }
    this.statsState.lastFailure = entry
    if (failure?.class === 'refusal-suspect') {
      this.statsState.refusals += 1
      this.statsState.lastRefusal = entry
    }
  }

  /** Whether the log is enabled. */
  get active() {
    return this.enabled
  }

  /** Path of the open file, or null before the first record. */
  currentPath() {
    return this.file
  }

  /**
   * Append one record.
   * @param {object} record - already content-free.
   * @returns {boolean} whether the record reached the file.
   */
  append(record) {
    if (!this.enabled) return false
    try {
      this.track(record)
      let line = JSON.stringify(record)
      if (typeof line !== 'string') return false
      let bytes = Buffer.byteLength(`${line}\n`)
      if (bytes > this.maxBytes) {
        const compacted = compactOversized(record)
        if (compacted !== null) {
          line = JSON.stringify(compacted)
          bytes = Buffer.byteLength(`${line}\n`)
        }
        if (bytes > this.maxBytes) {
          this.skipOversized()
          return false
        }
      }
      const text = `${line}\n`
      this.openForAppend(bytes)
      writeSync(this.fd, text)
      this.size += bytes
      return true
    } catch (error) {
      this.fail(error)
      return false
    }
  }

  /** Close the open descriptor. */
  close() {
    this.closeFd()
  }

  openForAppend(upcomingBytes) {
    const day = utcDay(this.now())
    if (this.fd !== null && this.day !== day) this.closeFd()
    if (this.fd === null) this.openTarget(day)
    // The selected file can be nearly full (or have filled while the process
    // was stopped). Rotate before writing rather than exceeding maxBytes.
    if (this.size > 0 && this.size + upcomingBytes > this.maxBytes) this.rotate()
  }

  ensureDirectory() {
    mkdirSync(this.dir, { recursive: true, mode: 0o700 })
    try {
      chmodSync(this.dir, 0o700)
    } catch {
      // Best effort: a pre-existing directory may belong to another owner.
    }
  }

  listFiles() {
    let names
    try {
      names = readdirSync(this.dir)
    } catch {
      return []
    }
    return names.filter(name => FILE_PATTERN.test(name)).sort()
  }

  /** Newest existing file for one day that still has room, or the next shard name. */
  targetForDay(day) {
    const base = `${DAY_PREFIX}${day}.jsonl`
    const candidates = this.listFiles()
      .filter(name => name === base || name.startsWith(`${DAY_PREFIX}${day}-`))
      .sort(sortShardNames)
    if (candidates.length === 0) return base
    let target = null
    for (const name of candidates) {
      try {
        if (statSync(join(this.dir, name)).size < this.maxBytes) target = name
      } catch {
        // An unreadable candidate is skipped.
      }
    }
    if (target !== null) return target
    return this.nextShardName(day)
  }

  /** First shard name after every existing file for one day. */
  nextShardName(day) {
    const base = `${DAY_PREFIX}${day}.jsonl`
    let highest = 0
    for (const name of this.listFiles()) {
      if (!name.startsWith(`${DAY_PREFIX}${day}`)) continue
      if (name === base) {
        highest = Math.max(highest, 0)
        continue
      }
      const match = /-(\d+)\.jsonl$/u.exec(name)
      if (match !== null) highest = Math.max(highest, Number.parseInt(match[1], 10))
    }
    let shard = highest + 1
    while (existsSync(join(this.dir, `${DAY_PREFIX}${day}-${shard}.jsonl`))) shard += 1
    return `${DAY_PREFIX}${day}-${shard}.jsonl`
  }

  openTarget(day, { forceNew = false } = {}) {
    this.ensureDirectory()
    const name = forceNew ? this.nextShardName(day) : this.targetForDay(day)
    const path = join(this.dir, name)
    this.fd = openSync(path, 'a', 0o600)
    try {
      chmodSync(path, 0o600)
    } catch {
      // Best effort; the create mode above already applies to a new file.
    }
    this.file = path
    this.day = day
    this.size = statSync(path).size
    this.prune(name)
  }

  rotate() {
    this.closeFd()
    const day = utcDay(this.now())
    this.openTarget(day, { forceNew: true })
  }

  /** Keep the open file plus the newest `maxFiles - 1` others. */
  prune(keep) {
    const files = this.listFiles()
    const keepSet = new Set([keep])
    const others = files.filter(name => name !== keep).sort(sortFileNames).reverse()
    for (const name of others) {
      if (keepSet.size >= this.maxFiles) break
      keepSet.add(name)
    }
    for (const name of files) {
      if (keepSet.has(name)) continue
      try {
        unlinkSync(join(this.dir, name))
      } catch {
        // A file removed concurrently is already gone.
      }
    }
  }

  closeFd() {
    if (this.fd === null) return
    try {
      closeSync(this.fd)
    } catch {
      // A descriptor that the runtime already closed is fine.
    }
    this.fd = null
    this.file = null
    this.day = null
    this.size = 0
  }

  skipOversized() {
    this.closeFd()
    if (this.oversizedWarned) return
    this.oversizedWarned = true
    try {
      this.logger?.warn?.(`ds41f-mlx: one attempt log record exceeded maxBytes ${this.maxBytes} and was dropped after detail compaction`)
    } catch {
      // Logging a logging failure must itself stay best effort.
    }
  }

  fail(error) {
    this.closeFd()
    if (this.warned) return
    this.warned = true
    try {
      this.logger?.warn?.(`ds41f-mlx: attempt log write failed and was dropped (${error?.code ?? error?.message ?? 'error'})`)
    } catch {
      // Logging a logging failure must itself stay best effort.
    }
  }
}
