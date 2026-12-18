# Ordinary ingress memory check (model-free)

Date: 2026-12-18 JST. Scope: the 32 MiB ordinary JSON body fence and the
remaining 64 MiB request-image, 16 MiB per-image, 64 MiB Files-store and
36,864 fresh-patch boundaries. No model, checkpoint scan, Production restart or
inference was used.

## Method

`probe.py` runs `ds41f_mlx.serving.server.prepare_request` for ordinary Messages
using the installed `ds41f-1214` Python, Recipe 0.2.0 and tokenizer, with a
temporary checkpoint `config.json` (one vision layer) and the real image
validation/Recipe/multimodal preparation path. It records sampled process RSS,
`ru_maxrss` and Python `tracemalloc` current/peak at each stage. The request
wire/store bytes are created before `tracemalloc` starts, so the baseline
includes imports and the input image, not a zero-memory reference.

`output.json` contains five runs: 16 MiB and 20 MiB inline bodies, 48 MiB of
file-referenced images (24 x 2 MiB), the 64 MiB request-image boundary
(32 x 2 MiB), and one 16 MiB image. The 32 x 2 MiB case fails the fresh-patch
budget in this all-fresh synthetic request; it is not a successful 64 MiB
preparation.

## Observed peaks

| Scenario | Baseline RSS | Peak RSS | Python traced peak | Outcome |
| --- | ---: | ---: | ---: | --- |
| 16 MiB inline body (20 images) | 233 MiB | 376 MiB | 45.9 MiB | prepared |
| 20 MiB inline body (20 images) | 234 MiB | 419 MiB | 57.3 MiB | prepared |
| 48 MiB file-referenced occurrences | 214 MiB | 744 MiB | 192.1 MiB | prepared |
| 64 MiB file-referenced boundary (32 x 2 MiB) | 217 MiB | 829 MiB | 256.1 MiB | rejected: fresh-patch budget |
| 16 MiB single image | 290 MiB | 484 MiB | 101.8 MiB | prepared |

RSS is sampled resident set size, not macOS physical footprint; it includes
native Recipe/Pillow/allocator retention and imports. `tracemalloc` excludes
Rust/Vec/String, Pillow and MLX allocations. Baseline RSS varies across runs;
the archived numbers are one run each.

The host has 512 GiB of memory. The prior full-model multimodal E2E observed
494.938 GiB available before load and a minimum sampled 193.536 GiB available
with a roughly 300 GiB model footprint. The measured ingress peaks are below
1 GiB on this host, so they are not a host-capacity blocker at these limits.

## Design conclusion

The ordinary path is bounded but is not covered by a global request-memory
reservation. The raw JSON body, parsed Python trees, base64-expanded file
references, Recipe native copies and span-keyed `_sources` can coexist; the
preparation lock serializes conversion but does not lease bytes against model
or host memory. The 64 MiB request-image, 16 MiB per-image and 64 MiB store
guards therefore protect real transient/resident memory, not just transfer
size.

The 32 MiB JSON fence is a bounded local policy and its 16-20 MiB inline
measurements stayed under 0.45 GiB RSS. The worst case for arbitrary JSON
structure/text is not measured and raw JSON length is not its parsed/native
heap size. The remaining harness-sized limits (128 MiB raw Files, 32 MiB
per-image, larger persistent store) should not be raised to defaults without
a memory reservation/qualification; the 36,864 fresh-patch budget is a
fresh-work qualification, not a Python byte-memory guard.

File uploads now wait for the shared preparation lease. Uvicorn pause-reading
flow control (high-water mark 64 KiB) bounds unread socket staging, and the
lease serializes full-body receipt/conversion; three concurrent DSH uploads do
not queue three full bodies in the Runtime. This is consistent with the
no-global-memory-lease design: concurrency is bounded, but bytes are still
owned by the request/source guards above.
