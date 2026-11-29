/**
 * Runtime planner port for ds41f-mlx images.
 *
 * The transport may resize an image before sending (`deepSeekRequestImageDimensions`
 * or `requestImageDimensions` with an `imagePixelBudget`); the Runtime then
 * applies this planner to the dimensions it receives: pad each edge to a whole
 * 14 px patch, enlarge images below 544×544 pixels, and shrink to the
 * 1,024-token grid if the padded grid overflows. Patches are the padded patch
 * grid, not provider vision tokens.
 *
 * Ported from `ds41f_mlx/model_execution/processing.py` (`plan_image_grid`,
 * `safe_resize`, `solve_resize_ratio`, `num_image_tokens`). A1 pins this port
 * against a fixture generated from the installed Runtime.
 */

export const PLANNER_DEFAULTS = Object.freeze({
  patchSize: 14,
  downsampleRatio: 3,
  maxImageTokens: 1_024,
  minPixels: 544 * 544,
  maxWhRatio: null,
})

const intDiv = (value, divisor) => Math.floor(value / divisor)
const ceilDiv = (value, divisor) => Math.floor((value + divisor - 1) / divisor)

/** Provider serialized token count: every row carries a separator, plus two framing tokens. */
export function imageTokenCount(tokenHeight, tokenWidth) {
  return tokenHeight * (tokenWidth + 1) + 2
}

/** Token grid of one padded pixel size. */
function tokenGrid(height, width, patchSize, downsampleRatio) {
  return {
    tokenHeight: Math.ceil(intDiv(height, patchSize) / downsampleRatio),
    tokenWidth: Math.ceil(intDiv(width, patchSize) / downsampleRatio),
  }
}

/** Largest aspect-preserving pixel size whose token grid fits the cap. */
function solveResizeRatio(height, width, { patchSize, downsampleRatio, maxImageTokens }) {
  const aspect = height / width
  const idealGridWidth = Math.sqrt((maxImageTokens - 2) / aspect + 0.25) - 0.5
  const idealGridHeight = idealGridWidth * aspect
  const cell = patchSize * downsampleRatio
  if (idealGridWidth < 1) {
    return { height: intDiv(maxImageTokens - 2, 2) * cell, width: cell }
  }
  if (idealGridHeight < 1) {
    return { height: cell, width: (maxImageTokens - 3) * cell }
  }
  const scale = Math.min(
    Math.floor(idealGridWidth) * cell / width,
    Math.floor(idealGridHeight) * cell / height,
  )
  return {
    height: Math.floor(height * scale / patchSize) * patchSize,
    width: Math.floor(width * scale / patchSize) * patchSize,
  }
}

/** Shrink one padded image until its token grid fits, and report both grids. */
function safeResize(height, width, paddedHeight, paddedWidth, options) {
  const direct = tokenGrid(paddedHeight, paddedWidth, options.patchSize, options.downsampleRatio)
  if (imageTokenCount(direct.tokenHeight, direct.tokenWidth) <= options.maxImageTokens) {
    return { ...direct, plannedHeight: paddedHeight, plannedWidth: paddedWidth }
  }
  const solved = solveResizeRatio(height, width, options)
  const solvedGrid = tokenGrid(solved.height, solved.width, options.patchSize, options.downsampleRatio)
  // The Runtime asserts this bound; a violated planner contract should be
  // visible rather than silently producing an over-budget estimate.
  if (imageTokenCount(solvedGrid.tokenHeight, solvedGrid.tokenWidth) > options.maxImageTokens) {
    throw new Error(`ds41f-mlx: no image grid fits ${width}x${height}`)
  }
  return {
    ...solvedGrid,
    plannedHeight: solved.height,
    plannedWidth: solved.width,
  }
}

/**
 * Plan one image the Runtime receives.
 * @param {number} width - positive sent width in pixels.
 * @param {number} height - positive sent height in pixels.
 * @param {object} [overrides] - planner constants for a different Runtime contract.
 * @returns {{plannedWidth: number, plannedHeight: number, tokenWidth: number, tokenHeight: number, patches: number}}
 */
export function planImageGrid(width, height, overrides = {}) {
  if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) {
    throw new RangeError('ds41f-mlx: image dimensions must be positive integers')
  }
  const options = { ...PLANNER_DEFAULTS, ...overrides }
  let scaledWidth = width
  let scaledHeight = height
  if (options.maxWhRatio !== null && width > height * options.maxWhRatio) {
    scaledWidth = height * options.maxWhRatio
  }
  const pixels = scaledWidth * scaledHeight
  if (pixels > 0 && pixels < options.minPixels) {
    const ratio = Math.sqrt(options.minPixels / pixels)
    scaledWidth = Math.trunc(scaledWidth * ratio)
    scaledHeight = Math.trunc(scaledHeight * ratio)
  }
  const paddedWidth = ceilDiv(scaledWidth, options.patchSize) * options.patchSize
  const paddedHeight = ceilDiv(scaledHeight, options.patchSize) * options.patchSize
  const result = safeResize(
    scaledHeight,
    scaledWidth,
    paddedHeight,
    paddedWidth,
    options,
  )
  return Object.freeze({
    plannedWidth: result.plannedWidth,
    plannedHeight: result.plannedHeight,
    tokenWidth: result.tokenWidth,
    tokenHeight: result.tokenHeight,
    patches: (result.plannedHeight / options.patchSize) * (result.plannedWidth / options.patchSize),
  })
}
