/** Fixed bundle identity and Runtime contract constants used before a probe. */

/** Provider route and model-selector label. */
export const ROUTE = 'ds41f-mlx'

/**
 * Implemented text capacity advertised by the ds41f-mlx contract
 * (`context_length`). Used only until a successful `/v1/models` probe supplies
 * the Runtime's own value; it is never a qualification claim.
 */
export const FALLBACK_CONTEXT_WINDOW = 1_048_576
