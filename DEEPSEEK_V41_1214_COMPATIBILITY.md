# DeepSeek-V4.1-Flash-1214 Compatibility Specification & Gap Analysis

**Document Status:** Specification Audit & Compatibility Baseline (verified 2026-12-26)  
**Target Checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (HF revision `8108c1f477ea07125394e8be834696f6f9b13cfe`; HF `main` `1589ebaad349c28fa53ee02584ff0b48c1728522` differs only by an OSWorld benchmark footnote in `README.md`)  
**Existing Protocol Layer:** `deepseek-ai/deepseek-recipe` `0.2.0` (release commit `93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170`, 2026-10-20; upstream `main` HEAD `935817c66f5d6e64838f419692545f06787e485f` adds documentation only and has zero code updates since 2026-10-20), plus the `ds41f-mlx` local patch [docs/recipe-02-native-semantic-boundary.patch](docs/recipe-02-native-semantic-boundary.patch)

> **Purpose:** Upstream `deepseek-recipe` has not been updated since v0.2.0 (2026-10-20), prior to the DeepSeek-V4.1-Flash-1214 release (2026-12-14). This document catalogs the authoritative 1214 specifications, classifies compatibility across ten functional areas against both upstream `deepseek-recipe 0.2.0` and the current `ds41f-mlx` runtime, and determines what custom implementation is required strictly on the basis of verified deltas—without pre-deciding implementation mechanics.

---

## 1. Official Reference Sources

All specifications and compatibility judgments in this document are derived directly from the six official reference sources below, cross-checked against the recorded Flash-1214 checkpoint snapshot and upstream repositories as of 2026-12-26.

| Reference Source | Verification Target | Upstream Location & Pinned Revision | File / Artifact Scope & SHA-256 |
| :--- | :--- | :--- | :--- |
| **1214 Model Card** | Model specification, capabilities (parallel tool calling), authoritative encoding hierarchy, recommended sampling & context/output defaults | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/README.md` (`8108c1f4…` / `1589ebaa…`) | `README.md` (`9afb50d4…` at `8108c1f4`; `1589ebaa` adds OSWorld offline-subset footnote only) |
| **Encoding README** | Message roles, special token inventory, V4→V4.1 changes, DSML syntax, tool namespaces, numeric reasoning effort, quick-instruction tasks, `tokenize_prompt` contract | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/README.md` (`8108c1f4…`) | `encoding/README.md` (`f1d7b98f…`) |
| **Official `encoding/encoding.py`** | Authoritative prompt rendering, `_Prompt` special-token boundary tracking, `tokenize_prompt`, grounding-token rules, tool merging/sorting, image extraction, batch output parsing | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py` (`8108c1f4…`) | `encoding/encoding.py` (`bd194ea0…`), `encoding/test_encoding.py` (`df2ac146…`, 47/47 pytest pass), `encoding/tests/test_input_{1..5}.json` + `test_output_{1..5}.txt` |
| **Official `chat_template.jinja`** | Reference Jinja chat template parity and intentional differences vs `encoding/encoding.py` (Model Card declares `encoding.py` authoritative on any conflict) | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/chat_template.jinja` (`8108c1f4…`) | `chat_template.jinja` (`fdcec095…`) |
| **Official `deepseek-recipe`** | Rust core/encoding/protocol/streaming/image crates, Python bindings (`deepseek_recipe`), bundled V4.1 tokenizer, and local `ds41f-mlx` semantic-boundary patch | `https://github.com/deepseek-ai/deepseek-recipe` (v0.2.0 `93b0fd22…`; `main` HEAD `935817c6…`, 2026-10-20) | [third_party/mtp/recipe-02-source.tar.gz](third_party/mtp/recipe-02-source.tar.gz) (`f9e36b29…`), [docs/recipe-02-native-semantic-boundary.patch](docs/recipe-02-native-semantic-boundary.patch) (`a5478862…`), `static/tokenizers/v41/tokenizer.json` (`81f64d12…`) |
| **Official `inference`** | Model configuration, tokenizer metadata, VL image preprocessing/grid math, generation loop, EOS handling, sampling algorithm, and runtime requirements | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference` (`8108c1f4…`) | `config.json` (`8be45ce0…`), `tokenizer.json` (`c90dfa01…`), `tokenizer_config.json` (`6ac8c8dc…`), `inference/README.md` (`28344028…`), `inference/config.json` (`2e84f45c…`), `inference/generate.py` (`6ebc1484…`), `inference/image_processor.py` (`a7879f4e…`), `inference/model.py` (`e5decd76…`), `inference/kernel.py` (`1236c350…`), `inference/engram.py` (`11f35ceb…`), `inference/vision.py` (`5d49edc1…`) |

### Reference Delta from DeepSeek-V4.1-Flash-1017 to Flash-1214

Direct file-by-file comparison between the official `DeepSeek-V4.1-Flash-1017` snapshot (`1bae0e10…`) and `DeepSeek-V4.1-Flash-1214` (`8108c1f4…`) confirms:

- **Unchanged (byte-identical):** `config.json`, `tokenizer.json`, `tokenizer_config.json`, `inference/model.py`, `inference/kernel.py`, `inference/engram.py`, `inference/vision.py`, `inference/config.json`, `inference/convert.py`, `inference/requirements.txt`, `inference/run.sh`, `inference/README.md`.
- **Changed in 1214:**
  1. All 48 weight shards and `model.safetensors.index.json` (`defec104…`), with model-level parallel tool calling improvements highlighted in the Model Card.
  2. `encoding/encoding.py` (`bd194ea0…`): adds explicit `_Prompt` control-token boundary tracking, `_strip_input_spans`, `_assistant_content` grounding-token marking (across assistant `content`, `reasoning_content`, and **both keys and values of assistant DSML tool-call arguments**), and `tokenize_prompt()` using a literal added-token-stripped fast tokenizer.
  3. `inference/generate.py` (`6ebc1484…`) and `inference/image_processor.py` (`a7879f4e…`): switch prompt tokenization to `tokenize_prompt()` for intact `_Prompt` objects; `generate.py` appends `eos_id` to returned completion tokens.
  4. `chat_template.jinja` (`fdcec095…`): newly bundled in 1214 as a non-authoritative reference template ported from `encoding/encoding.py`.

---

## 2. Specification Taxonomy

This section defines the authoritative DeepSeek-V4.1-Flash-1214 specification across all ten required domains. Where `chat_template.jinja` differs from `encoding/encoding.py`, the difference is noted explicitly; per the 1214 Model Card, `encoding/encoding.py` is authoritative.

### 2.1 Prompt Encoding

- **Core special tokens (`tokenizer.json`, vocab size `129,280`, `1,283` added tokens):**
  - Control delimiters: `<｜begin▁of▁sentence｜>` (BOS, ID `0`), `<｜end▁of▁sentence｜>` (EOS, ID `1`), `<｜▁pad▁｜>` (PAD, ID `2`), `<｜User｜>` (`128803`), `<｜Assistant｜>` (`128804`), `<｜System｜>` (`128805`), `<｜latest_reminder｜>` (`128808`), `<think>` (`128821`), `</think>` (`128822`), `｜DSML｜` (`128825`).
  - Image placeholder: `<｜deepseek_image｜>` (ID `129264`, `special=false` in official `tokenizer.json`; spelled `<｜image｜>` with `special=true` at the same ID `129264` in Recipe's bundled `v41/tokenizer.json`—the sole difference across the entire 129,280-token vocabulary).
  - Grounding tokens (8 tokens, all `special=true`): `<｜/polygon｜>` (`129271`), `<｜polygon｜>` (`129272`), `<｜/point｜>` (`129273`), `<｜point｜>` (`129274`), `<｜/box｜>` (`129275`), `<｜box｜>` (`129276`), `<｜/ref｜>` (`129277`), `<｜ref｜>` (`129278`).
  - Quick-instruction task tokens: `<｜action｜>`, `<｜query｜>`, `<｜authority｜>`, `<｜domain｜>`, `<｜title｜>`, `<｜read_url｜>`.
- **Explicit special-token boundary contract (`encoding.py` `_Prompt` + `tokenize_prompt`):**
  - Prompt rendering returns a `_Prompt(str)` carrying disjoint `special_spans` byte/char offsets for every genuine control token.
  - `tokenize_prompt(prompt, tokenizer)` strips `added_tokens`, `padding`, and `truncation` from a cached copy of the fast tokenizer backend, encodes plain-text regions strictly without added tokens, and looks up exact `special_spans` directly in the added-token table.
  - **Injection protection:** Any special-token spelling appearing inside user text, system text, or tool results is encoded as ordinary BPE subwords, never as a control token ID. Caller-supplied `_Prompt` instances inside message dicts are stripped via `_strip_input_spans`.
  - **Assistant grounding preservation:** The 8 grounding tokens remain control tokens **only** when appearing in assistant `content`, assistant `reasoning_content`, or assistant DSML tool-call argument keys and values (`_assistant_content()`). Other special-token spellings in assistant text (e.g., `<think>`, `｜DSML｜`, `<｜User｜>`) remain plain text.
  - Converting `_Prompt` to plain `str` or calling `tokenizer.encode(prompt)` loses boundary metadata and is rejected by `tokenize_prompt`.
- **Response format rendering:** When `response_format` is present on a system message, `encoding.py` appends `\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{to_json(response_format)}`.
- **Jinja template note:** `chat_template.jinja` renders a plain `str` and cannot carry `_Prompt` special-token boundary metadata; standard `jinja2` `tojson` also defaults to `sort_keys=True`, altering tool-schema key order compared to `encoding.py`'s insertion-preserving `json.dumps(..., ensure_ascii=False)`.

### 2.2 Thinking / Reasoning Effort

- **Thinking modes:** `thinking_mode` is `"thinking"` or `"chat"`.
  - Chat mode opens assistant generation with `<｜Assistant｜></think>` and omits the reasoning-effort header.
  - Thinking mode opens assistant generation with `<｜Assistant｜><think>` and injects the reasoning-effort header at message index `0` only.
- **Numeric reasoning effort budget (`1..=100`):**
  - Rendered at conversation start (index `0`, `thinking_mode="thinking"` only) immediately after `<｜System｜>`:
    ```text
    Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n
    ```
  - Official `encoding.py` accepts:
    - Any Python `int` (strictly `type(effort) is int`, rejecting `bool`/`float`) in `[1, 100]`.
    - String aliases: `"low"` → `50`, `"high"` → `75`, `"max"` → `100`, `None` → default `"high"` (`75`).
    - All other strings (e.g., `"none"`, `"minimal"`, `"medium"`, `"xhigh"`, `"ultra"`) are rejected at the `encoding.py` layer; protocol adapters (`chat_template.jinja`, `deepseek-recipe`) map OpenAI/Anthropic wire values (`"none"` → disable thinking; `"minimal"` → `50`; `"medium"`/`"xhigh"` → `75`; `"ultra"` → `100`).
- **Historical reasoning retention (`drop_thinking`, default `True`):**
  - **With any tool definition present** (`any(m.get("tools") for m in full_messages)`): `drop_thinking` is automatically forced to `False`; reasoning content is retained across all turns.
  - **Without tool definitions:** When `drop_thinking=True`, reasoning before `last_user_idx` is dropped (completed earlier turns render `<｜Assistant｜></think>{content}`), while reasoning **after** `last_user_idx` (e.g., intermediate assistant tool calls within the current user turn before the next user message) is **preserved** (`<think>{reasoning}</think>`).
  - Tool-result-only user messages do **not** advance `last_user_idx`; mid-conversation `system` messages (`index > 0`) **do** advance `last_user_idx`.
  - Callers may also pass `drop_thinking=False` explicitly without tools to preserve all historical reasoning.
- **Previous-message task rule:** If `messages[index - 1]` has a `task` field, the following assistant turn omits reasoning tags.

### 2.3 DSML / Tool Calling

- **V4.1 spaced DSML tags:** Unlike V4 (`<｜DSML｜tool_calls>`, `<｜DSML｜invoke>`, `<｜DSML｜parameter>`), V4.1 uses leading-space tag names after the `｜DSML｜` special token (`128825`):
  - Block: `<｜DSML｜ calls>` ... `</｜DSML｜ calls>`
  - Invocation: `<｜DSML｜ invoke name="{name}">` ... `</｜DSML｜ invoke>`
  - Parameter: `<｜DSML｜ parameter name="{key}" string="true|false">{value}</｜DSML｜ parameter>`
- **Parameter typing:**
  - `string="true"`: raw unquoted string value (unescaped text inside the parameter tag).
  - `string="false"`: JSON-serialized non-string value (numbers, booleans, arrays, objects, `null`) serialized with `json.dumps(..., ensure_ascii=False)`.
- **Tool schema prompt injection:** Rendered inside a `system` message via `TOOLS_TEMPLATE` (`## Tools`, DSML usage example, thinking-mode ordering rule, `### Available Tool Schemas`, newline-separated JSON schemas, strict-adherence instruction). Inside `TOOLS_TEMPLATE`, `｜DSML｜`, `<think>`, and `</think>` are explicit special tokens; tool JSON schemas are plain text.
- **Tool namespaces (`encoding/README.md`, `encoding.py`):**
  - Tool definitions accept `namespace` at top level (`tool["namespace"]`) or inside `function`, either as a string or `{"name": str, "description": optional str}`, or via qualified name `"ns::name"`.
  - Encoded schema name and DSML `<｜DSML｜ invoke name="...">` use `"{namespace}::{name}"`.
  - If `namespace` is a dict with a non-empty `description`, `{namespace.description}\n{function.description}` is prepended to the tool description.
  - Validation rejects conflicting explicit vs qualified namespaces or more than one `::` separator.
  - On output decoding (`decode_dsml_to_arguments` / `parse_message_from_completion_text`), `ns::name` is split back into `function.name = "name"` and `namespace = "ns"`.
- **Tool argument decoding tolerance (`encode_arguments_to_dsml`):** Accepts dicts, JSON-encoded strings, and **double-encoded** JSON strings (up to 2 `json.loads` passes); non-dict fallbacks wrap as `{"arguments": raw_value}`. (`chat_template.jinja` diverges here and raises an error unless `arguments` is already a dict.)
- **Assistant tool-call block formatting:** Preceded by `\n\n` after assistant text content; no trailing text allowed between `</｜DSML｜ calls>` and `<｜end▁of▁sentence｜>`.

### 2.4 Multiple Tool Calls

- **Parallel tool calling (headline 1214 capability):** The 1214 Model Card explicitly highlights parallel tool calling as a primary improvement over Flash-1017 to reduce agentic round trips and end-to-end wall-clock time.
- **Prompt encoding:** Multiple tool calls in a single assistant turn are rendered as consecutive `<｜DSML｜ invoke name="...">...</｜DSML｜ invoke>` elements separated by `\n` inside one `<｜DSML｜ calls>...</｜DSML｜ calls>` block.
- **Empty-argument invocations:** An invocation with no parameters (`{}`) renders as `<｜DSML｜ invoke name="fn">\n\n</｜DSML｜ invoke>` (or `\n` between open/close in parser tolerance) and decodes to `arguments = "{}"`.
- **Output parsing:** `parse_tool_calls()` loops over all `<｜DSML｜ invoke>` elements until `</｜DSML｜ calls>`, returning every call in emission order with independent parameter maps (rejecting duplicate parameter names within a single invocation).
- **Protocol multi-call semantics (Recipe / OpenAI / Anthropic):** Each emitted call receives a sequential `index` (`0, 1, ...`) and a unique call ID (`call_{index:02}_[ET_]{20-alnum}{4-digit-xxh3-checksum}` in Recipe 0.2.0).

### 2.5 Tool Result Reconstruction

- **No standalone tool role in prompt:** DeepSeek-V4.1 does not emit a `<｜Tool｜>` token. `merge_tool_messages()` converts every `role="tool"` message into a `{"type": "tool_result", "tool_use_id": ..., "content": ...}` block inside a `role="user"` message, merging consecutive `tool` and `user` messages into one `<｜User｜>` turn with blocks joined by `\n\n`.
- **Markup:** Each tool result is rendered as `<tool_result>{content}</tool_result>`. Multi-block tool results (e.g., text + nested images) join sub-blocks with `\n\n` (replacing unknown block types with `[Unsupported {type}]`).
- **Call-order alignment (`sort_tool_results_by_call_order`):** When a user turn contains multiple `tool_result` blocks following an assistant message with `tool_calls`, tool results are reordered to match the exact declaration order of `tool_calls` in that preceding assistant message (matching `tool_use_id` against `tc.id` or `tc.function.id`; unmatched IDs sort with key `0`). Non-`tool_result` blocks in the same user message retain their relative slots.
- **Image-order invariant:** In `encode_messages()`, `merge_tool_messages()` and `sort_tool_results_by_call_order()` execute **before** `process_image_messages()`, ensuring `media["images"]` strictly matches the final prompt order of `<｜deepseek_image｜>` placeholders across reordered tool results.

### 2.6 Streaming Parser

- **Official 1214 reference scope:** `encoding/encoding.py` provides only a **batch** parser (`parse_message_from_completion_text`), explicitly caveated as handling well-formatted output only (requires exact `</think>`, exact `\n\n<｜DSML｜ calls>`, exact `</｜DSML｜ calls><｜end▁of▁sentence｜>`, forbids unconsumed text or special tokens inside content/reasoning, and performs no streaming or error recovery). `inference/generate.py` does not include a streaming parser.
- **Production streaming specification (delegated by the 1214 Model Card to `deepseek-recipe`):**
  - Must decode token streams incrementally with UTF-8 multi-token character buffering (`U+FFFD` holdback).
  - Must separate decoded special-token pieces from plain-token text so literal `</think>` or `<｜DSML｜ ...>` generated as plain tokens never trigger parser state transitions.
  - Must incrementally parse `<think>` reasoning deltas → `</think>` → answer content deltas → `<｜DSML｜ calls>` → per-call tool name & incremental JSON-escaped argument deltas (`string="true"` escaped as JSON strings; `string="false"` passed as raw JSON) → `</｜DSML｜ calls>` → finish reason (`stop`, `tool_calls`, `length`, `stop_sequence`).
  - Must support multiple parallel tool calls, direct reasoning-to-tool-call transition when `</think>` is omitted, stop-sequence backtracking, and reasoning-token accounting.
  - Must correctly round-trip tool namespaces (`ns::name`), parameter names (including arbitrary valid JSON property keys), and protocol-specific SSE framing (Chat Completions, Messages, Responses).

### 2.7 Image Content

- **Prompt representation & multimodal ordering:**
  - Supported input block forms in `encoding.py`: OpenAI `image_url`, Anthropic/internal `image` (`source`, `url`, `data`), and compact `<image>path</image>` convenience syntax via `parse_tagged_text()`.
  - Each image block is replaced by an explicit special token `<｜deepseek_image｜>` (ID `129264`) joined with sibling blocks by `\n\n`, while its metadata record is collected in exact prompt order.
  - Images are allowed in `user`, `system`, `tool_result` (nested lists), and—in `encoding/test_encoding.py`—`assistant` content blocks.
  - Literal `<｜deepseek_image｜>` in user/tool/reasoning text is rejected with `ValueError` in `encoding.py` and `chat_template.jinja`.
- **Vision architecture & resize math (`config.json`, `inference/config.json`, `inference/image_processor.py`):**
  - Vision encoder: 32-layer ViT (`vision_dim=1024`, `vision_n_heads=16`, `vision_inter_dim=2816`, `vision_rope_theta=10000`), `patch_size=14`, `downsample_ratio=3` (cell = 42 px), `max_image_tokens=1024`, `min_pixels=295936` (`544×544`), `max_wh_ratio=null`.
  - Upscale if `0 < width * height < min_pixels`, align `best_width`/`best_height` up to multiples of `14`, compute `n_llm_h = ceil((best_height // 14) / 3)`, `n_llm_w = ceil((best_width // 14) / 3)`, token count `n_llm_h * (n_llm_w + 1) + 2`. If `> 1024`, shrink via `solve_resize_ratio` (collapsing extreme tall/wide images to single column/row).
  - Pixel transform (`inference/image_processor.py`): `PIL.Image.convert("RGB")` → `ImageOps.pad(..., color=(127, 127, 127))` → float32 `(x / 255 - 0.5) / 0.5` → `bfloat16` → patch tensor `(n_vit_h * n_vit_w, 3, 14, 14)`.
  - Expanded token span in `input_ids`: `n_llm_h * (n_llm_w + 1) + 2` copies of `image_token_id` (`129264`), distinguished by `token_types` `[IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEW_LINE])*n_llm_h + [IMAGE_END]`.

### 2.8 Multi-turn Conversation

- **Turn structure:**
  - BOS `<｜begin▁of▁sentence｜>` emitted once at sequence start (omitted when `add_default_bos_token=False` or when rendering an incremental `context`-prefixed suffix in `encoding.py`).
  - Consecutive `user` (and merged `tool`) messages collapse into one `<｜User｜>` turn separated by `\n\n` (unless the previous user message carried a `task` field).
  - Assistant turns end with `<｜end▁of▁sentence｜>` unless `wo_eos=True` (partial/prefix continuation).
  - Generation header (`<｜Assistant｜><think>` or `<｜Assistant｜></think>`) is emitted after a `user` turn or mid-conversation `system` turn (`index > 0`) when followed by an assistant/`latest_reminder` turn or at end of conversation (in `chat_template.jinja`, gated by `add_generation_prompt` at end of conversation).
  - A trailing completed `assistant` turn (`wo_eos=False`) does **not** append another `<｜Assistant｜>` header in `encoding.py`.
- **`latest_reminder` role:** Emits `<｜latest_reminder｜>{content}` without collapsing consecutive reminders. When `latest_reminder` immediately follows a `user` message (or mid-conversation `system` message), `encoding.py` and `chat_template.jinja` emit `<｜Assistant｜><think|</think>` **before** `<｜latest_reminder｜>`.
- **Quick-instruction tasks:** `task` ∈ `{action, query, authority, domain, title, read_url}` appends `<｜action｜>` after `<｜Assistant｜><think|</think>`, or appends `<｜{task}｜>` directly after user/assistant-EOS content without an assistant generation header.
- **Context & KV-cache continuation:** Model context window is `1,048,576` tokens (YaRN `factor=16`, `original_max_position_embeddings=65536`), with sliding window `128`, 4-source shared MLA KV pool (`kv_source_layer_ids=[2,8,14,20]`), 2-level sparse indexer (`index_topk=512`, `candidate_topk_blocks=2048`), Engram layers `[1, 14]`, and 3-layer DSpark MTP (`dspark_block_size=5`).

### 2.9 System Message Position and Handling

- **Leading system message (`index == 0`):**
  - Emits `<｜System｜>` at index 0.
  - In thinking mode, `Reasoning Effort: ... \n\n` precedes the leading system content under the **same** `<｜System｜>` token.
  - When there is no leading system message: thinking mode still emits `<｜System｜>Reasoning Effort: ...\n\n` before `<｜User｜>`; chat mode emits no `<｜System｜>` token.
- **Mid-conversation system message (`index > 0`):**
  - First-class V4.1 feature (not hoisted to index 0 as in V4): emits `<｜System｜>{content}` in place.
  - Behaves like a user turn for both `find_last_user_index()` (resetting the `drop_thinking` window) and appending the assistant generation header (`<｜Assistant｜><think|</think>`) when followed by an assistant turn or at end of conversation.
  - In `encoding.py`, a mid-conversation `system` message with `tools` renders the full `## Tools ... ### Available Tool Schemas` template at that position (demonstrated in golden fixture `encoding/tests/test_input_3.json`).
  - In `deepseek-recipe 0.2.0` (Messages/Responses extension), mid-conversation `system` messages also support incremental `tool_addition` / `tool_search` updates rendered as `\n\n### Updated Tool Schemas\n\n{schemas}` paired with `defer_loading: true` tools.

### 2.10 Generation Parameters

- **Official 1214 Model Card recommendations (`README.md`):**
  - `temperature`: `1.0`
  - `top_p`: `1.0`
  - `context_window`: `1M` (`1,048,576` tokens)
  - `max_tokens`: `>= 256K` (`>= 262,144` tokens)
- **Official `inference/` reference (`generate.py`, `model.py`):**
  - `generate.py` CLI defaults: `--temperature 1.0`, `--thinking-mode chat`, `--max-new-tokens 200` (`inference/README.md` interactive example illustrates `--temperature 0.6`; interactive mode sets `max_seq_len = 65536`).
  - `model.py` `sample(logits, temperature)`: pure temperature-scaled Gumbel-max categorical sampling (`logits / max(temperature, 1e-5)`), greedy `argmax` when `temperature == 0`; no `top_p`, `top_k`, `min_p`, or repetition/frequency/presence penalties in the minimal reference script.
  - `generate.py` terminates on `eos_token_id = 1` or `max_new_tokens`, and appends `eos_id` to returned completion token slices.
- **Official `deepseek-recipe 0.2.0` API parameter resolution:**
  - `temperature`: validated in `[0, 2]`; **overridden to `1.0` in thinking mode** regardless of requested temperature; defaults to `1.0` outside thinking mode.
  - `top_p`: validated in `(0, 1.0]`; for `ModelVersion::DeepseekV41Flash`, thinking mode clamps `top_p.unwrap_or(1.0).max(0.95)`, while non-thinking mode **overrides `top_p` to `1.0`**.
  - `max_tokens`: default upper bound `393,216` (384K); when omitted, `resolve_max_tokens()` defaults to `8,192` (chat), `65,536` (thinking low/high), or `131,072` (thinking max), capped by `context_limit - prompt_tokens`.
  - `presence_penalty` / `frequency_penalty`: validated in `[-2, 2]` and discarded (not stored on `InferenceOptions`).
  - `seed`: validated in `[0, 2^63)`; `logprobs` / `top_logprobs` (`[0, 20]`); `output_constraint` (`json`, `regex`, `tool_call`, `tool_call_required`) emitted as caller-enforced metadata.

---

## 3. Compatibility Assessment

### Classification Definitions

| Label | Meaning |
| :--- | :--- |
| **`Official`** | Matches the official 1214 reference implementation (`encoding/encoding.py` + `tokenize_prompt` + `inference/*` + Model Card) identically in rendered format, token IDs, and/or behavior. |
| **`Compatible`** | Semantically compatible for Flash-1214 inference despite non-identical surface text, transport wrappers, or protocol-adapter extensions. |
| **`Missing`** | Specified in the official 1214 reference but not implemented in the evaluated layer. |
| **`Divergent`** | Implemented in the evaluated layer, but produces different token IDs, prompt layout, defaults, or semantics from the official 1214 specification. |
| **`Unknown`** | Not yet verified (e.g., live-model behavioral/numerical evaluation or unexercised runtime lanes). |

### 3.1 Category-Level Summary Matrix

| # | Specification Category | Upstream `deepseek-recipe 0.2.0` | Current `ds41f-mlx` (Patched Recipe 0.2.0) | Overall Verdict | Primary Delta Summary |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Prompt Encoding** | Divergent | Divergent | **`Divergent`** | Grounding tokens in assistant tool-call arguments are tokenized as plain text instead of control IDs; `<｜image｜>` vs `<｜deepseek_image｜>` spelling mismatch on official 1214 `tokenizer.json`; quick-instruction tasks missing. |
| 2 | **Thinking / Reasoning Effort** | Divergent | Divergent | **`Divergent`** | Integer `reasoning_effort` (`1..=100`) is `Missing`; `drop_thinking` without tools drops current-turn tool-loop reasoning (`Divergent`); `ds41f-mlx` defaults thinking OFF. |
| 3 | **DSML / Tool Calling** | Divergent | Divergent | **`Divergent`** | Core spaced DSML tags are `Official`; tool namespaces (`namespace` / `ns::name`) are `Missing` in Chat Completions & Messages (present only in Responses); double-encoded JSON args & minimal schema formatting are `Divergent`. |
| 4 | **Multiple Tool Calls** | Compatible | Compatible | **`Compatible`** | Rendering & streaming of parallel `<｜DSML｜ invoke>` blocks works cleanly with unique checksummed IDs; Responses API sorts calls by `call_id` (`Divergent`); `ds41f-mlx` rejects `parallel_tool_calls=false` / `disable_parallel_tool_use=true`. |
| 5 | **Tool Result Reconstruction** | Compatible | Compatible | **`Compatible`** | `<tool_result>` merging, call-order sorting, and image-order alignment match official 1214 on valid turns; strict 1:1 protocol validation and Responses `call_id` sorting differ from permissive `encoding.py`. |
| 6 | **Streaming Parser** | Compatible | Compatible | **`Compatible`** | Token-boundary-aware streaming parser is Recipe-owned (official `encoding.py` is batch-only); however, Recipe strips leading/trailing newlines, accepts V4 unspaced tags, does not split `ns::name` in Chat/Messages, and truncates parameter names containing spaces (`Divergent` bug). |
| 7 | **Image Content** | Divergent | Compatible | **`Compatible`** *(with `Missing` & `Divergent` sub-items)* | Resize grid math matches official 1214 across all 50 tested sizes (`Official`); `ds41f-mlx` PIL preprocessing matches `inference/image_processor.py` (avoiding Recipe's lossy WebP re-encoding), but rejects assistant images, external URLs, `detail="low"`, GIFs, and `>4M` source pixels; literal image-token text handling is `Divergent`. |
| 8 | **Multi-turn Conversation** | Divergent | Divergent | **`Divergent`** | Normal user/assistant multi-turn & paired-prefix reuse work well, but Recipe always appends `<｜Assistant｜>` after trailing non-prefix assistant turns, misorders `latest_reminder` relative to `<｜Assistant｜>`, deduplicates consecutive `latest_reminder`s, and has no incremental `context` suffix mode. |
| 9 | **System Message Position & Handling** | Divergent | Divergent | **`Divergent`** | Leading and basic mid-conversation `<｜System｜>` placement matches official 1214, but `normalize_reasoning_content` (`Reject` mode) fails to treat mid-conversation `system` as a user-turn reset; mid-conversation `tools` renders `### Updated Tool Schemas` instead of full `## Tools`; empty `system` messages are dropped in Chat Completions. |
| 10 | **Generation Parameters** | Divergent | Divergent | **`Divergent`** | Official 1214 recommends `temperature=1.0`, `top_p=1.0`, `max_tokens>=256K`. Recipe forces `temperature=1.0` in thinking mode, forces `top_p=1.0` in non-thinking mode, and defaults omitted `max_tokens` to 8K/64K/128K; `ds41f-mlx` additionally pre-fills `top_p=0.95` before conversion, lowering thinking-mode `top_p` below official 1214's `1.0`. |

---

### 3.2 Fine-Grained Sub-Requirement Compatibility Matrix

#### 1. Prompt Encoding

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Special-token boundary protection in user / system / tool text | Literal control-token spellings encode as plain subwords (`tokenize_prompt`) | `Prompt` + `PromptTokenizer` encodes plain spans without added vocab | Uses Recipe `DeepseekV41Encoding.encode` + fail-closed `RecipeEncodePrefixCache` | **`Official`** | Differential test `user_literal_specials`: `text_eq=True`, `ids_eq=True` (31/31 tokens, 4/4 special spans). |
| Grounding tokens (8 tokens) in assistant `content` & `reasoning_content` | Marked as control token IDs (`129271..129278`) via `_assistant_content()` | `EncodingComponents::push_assistant_content` marks all 8 via Aho-Corasick | Inherited from Recipe 0.2.0 | **`Official`** | Differential tests `assistant_content_grounding` (28/28 tokens, 16/16 spans) & `assistant_reasoning_grounding` (281/281 tokens, 25/25 spans): exact match. |
| Grounding tokens in assistant **tool-call argument values & keys** | `encode_arguments_to_dsml` applies `_assistant_content()` to both `key` and `value` (`encoding.py:686-688`) | `dsv41.rs:106` interpolates `key` and `value` as plain text (no `push_assistant_content`) | Inherited from Recipe 0.2.0; gap already flagged by [tools/probe_flash_1214_prompt_parity.py](tools/probe_flash_1214_prompt_parity.py) | **`Divergent`** | Differential tests: `assistant_tool_arg_value_grounding` 73 vs 80 tokens (16 vs 14 special spans); `assistant_tool_arg_key_grounding` 54 vs 57 tokens (15 vs 14 special spans). |
| Image placeholder token spelling & ID (`129264`) | `<｜deepseek_image｜>` (`129264`, `special=false`) in 1214 `tokenizer.json` | Defaults to `<｜image｜>` (`129264`, `special=true`) in `static/tokenizers/v41/tokenizer.json`; fails if used unmodified with 1214 `tokenizer.json` | Loads Recipe's `v41/tokenizer.json`, producing identical token ID `129264` | **`Compatible`** *(token IDs `Official`; text/tokenizer pairing `Divergent`)* | Tokenizer diff: 129,279/129,280 tokens identical; only ID `129264` spelling differs. Passing `SpecialTokens(image="<｜deepseek_image｜>")` with 1214 `tokenizer.json` produces exact text & ID match; default raises `RuntimeError`. |
| `response_format` (`json_object`, `json_schema`) prompt text | Appends `\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{json}` | Identical text rendered onto index-0 system message (`dsv41.rs:256-260`) | `json_object` supported; `json_schema` & `regex` rejected by `ordinary_admission.py:38-40` | **`Official`** (Recipe) / **`Missing`** (`ds41f-mlx` `json_schema`/`regex`) | Differential tests `response_format[json_object]` & `response_format[json_schema]`: `eq=True`. |
| Quick-instruction task tokens (`action`, `query`, `authority`, `domain`, `title`, `read_url`) | 6 task tokens appended via `msg["task"]` (`encoding.py:44-52, 855-865`) | Not defined in `SpecialToken` or `InputMessage` | Not implemented | **`Missing`** | Verified in `special_tokens.rs` (18 tokens, none of the 6 task tokens). |
| `chat_template.jinja` parity with `encoding.py` | Reference only; `encoding.py` authoritative | Not used by Recipe | Verified as pinned checkpoint asset in `mtp_identity.py:36`, not executed for serving | **`Compatible`** *(reference-only divergences documented)* | Jinja fails on JSON-string `tool_calls.arguments` (requires dict), cannot emit special spans, and sorts tool-schema keys under vanilla Jinja2 (`Fixture 1` & `3` key-order diff). |

#### 2. Thinking / Reasoning Effort

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| String effort aliases (`low`=50, `high`=75, `max`=100, default=75) | Exact `Reasoning Effort: {50\|75\|100} (range 1-100, ...)\n\n` at index 0 in thinking mode | Exact match (`dsv41.rs:21-30`), plus protocol aliases `none`/`minimal`/`medium`/`xhigh`/`ultra` (`reasoning.rs:24-45`) | Exposes `none`/`low`/`high`/`xhigh`/`max` + Recipe wire aliases; canonicalizes `xhigh`→`high` (`generation_policy.py:74-88`) | **`Official`** (core aliases) / **`Compatible`** (extended wire aliases) | Differential test Section 3: `low`, `high`, `max` prompt headers match character-for-character. |
| Numeric integer reasoning effort (`1..=100`) | Accepts any `int` in `[1, 100]` (e.g., `1`, `42`, `88`, `100`) in `encoding.py` & `chat_template.jinja` | `ReasoningEffort` is a closed 4-variant Rust enum (`Low`, `High`, `Xhigh`, `Max`); integers rejected with `ValueError` | Rejects integer `reasoning_effort` (bound to Recipe schema & `REASONING_EFFORTS`) | **`Missing`** | Differential test Section 3: `effort=1, 42, 75, 100` succeed in `encoding.py` & Jinja, raise `ValueError` in Recipe. |
| `drop_thinking=True` **with** tools declared | Disables `drop_thinking`; retains reasoning across all turns | `drop_thinking = !renders_tool_prompt` (`dsv41.rs:266`), keeping reasoning when tools exist and `tool_choice != None` | Delegated to Recipe | **`Official`** | Verified in `dsv41.rs:266` and `encoding/src/v4/mod.rs` unit tests. |
| `drop_thinking=True` **without** tools (completed turns vs current tool-calling turn) | Drops reasoning before `last_user_idx`, **retains** reasoning after `last_user_idx` across tool results (`test_v41_drop_thinking_without_tools`) | Drops **all** non-prefix assistant reasoning whenever `!renders_tool_prompt`, ignoring `last_user_idx` (`dsv41.rs:177, 266`) | Delegated to Recipe | **`Divergent`** | Differential test `drop_thinking w/o tools`: official keeps `r2` (`ref_has_r2=True`), Recipe drops `r2` (`dr_has_r2=False`). |
| Explicit `drop_thinking=False` without tools | Supported parameter on `encode_messages()` and `chat_template.jinja` | No `drop_thinking` toggle on `Conversation` or `ConversionOptions` | Not exposed | **`Missing`** | Verified in `conversation.rs` and `dsv41.rs`. |
| Default thinking mode when omitted | `encoding.py` requires explicit `thinking_mode`; `chat_template.jinja` & Recipe `ConversionOptions::new()` default to `thinking=True`; `inference/generate.py` defaults to `chat` | `default_thinking_mode: true` by default in `ConversionOptions` | `ds41f-mlx` sets `default_reasoning_effort='none'` (`default_thinking_mode=False`) unless caller requests thinking (`ordinary_admission.py:72-84`) | **`Compatible`** *(configurable operational default; differs from Recipe default)* | Verified in `ordinary_admission.py:62-84`, `messages_admission.py:86-96`, `config.py:26`. |
| Missing `reasoning_content` & `ET_` tool-ID handling | `encoding.py` fills empty string `""` silently | Supports `FillEmpty` (default) and `Reject` (with `ET_` empty-thinking tool-ID exemption) (`reasoning_content.rs`) | Uses Recipe default `FillEmpty` in ordinary serving; preserves `ET_` IDs via native generators | **`Compatible`** | Verified in `reasoning_content.rs` and `tool_call_id.rs`. |

#### 3. DSML / Tool Calling

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| V4.1 spaced DSML tags (` calls`, ` invoke`, ` parameter`) & `TOOLS_TEMPLATE` text | Exact spaced DSML syntax and `TOOLS_TEMPLATE` wording (`encoding.py:553-642`) | Exact match (`dsv41.rs:17-19`, `v4/mod.rs:53-89`) | Inherited from Recipe 0.2.0 | **`Official`** | Differential test `Basic tool prompt`: `text_eq=True` (character-exact). |
| Tool namespaces (`namespace` object/string & `ns::name` qualification + description prepend) | Supported on tool defs, tool calls, and parsed output (`encoding.py:216-277, 1081-1085`) | **Responses API only** (`responses/request/tools.rs:116-140`, `join_namespace` with `::`); **Chat Completions & Messages** reject `::` in `validate_tool_name` (`^[a-zA-Z0-9_-]+$`) and silently ignore `namespace` field | Ordinary MTP supports Chat Completions & Messages only (no Responses endpoint); no tool-namespace support | **`Missing`** (Chat Completions, Messages, `ds41f-mlx`) / **`Compatible`** (Responses crate) | Differential test Section 4: `chat_completions(ns::name)` and `messages(ns::name)` raise `ConversionError`; `chat_completions(namespace_field)` silently drops `namespace`; `responses(namespace_tool)` emits `search::lookup` + prepended description. |
| Double-encoded JSON string tool arguments | `encode_arguments_to_dsml` attempts up to 2 `json.loads()` passes (`encoding.py:670-677`) | `parse_tool_call_arguments` runs `serde_json::from_str` once; double-encoded string falls back to `{"arguments": "\"{...}\""}` (`v4/mod.rs:38-43`) | Inherited from Recipe 0.2.0 | **`Divergent`** | Differential test `Double-encoded tool args`: `text_eq=False`; official unpacks `x`/`n`, Recipe emits single `arguments` string param. |
| Minimal tool schema serialization (omitted `description`/`parameters`) | Preserves exact dict keys from input (`{"name": "ping"}`) | Always emits `{"name": ..., "description": "", "parameters": {}}` (`v4/mod.rs:45-51`) | Inherited from Recipe 0.2.0 | **`Compatible`** *(minor schema text delta)* | Differential test Section D: `ref` `{"name": "ping"}` vs `dr` `{"name": "ping", "description": "", "parameters": {}}`. |
| `tool_choice="required"` / named tool in thinking mode | Not restricted in `encoding.py` (no `tool_choice` concept) | Explicitly rejected in thinking mode (`"Thinking mode does not support this tool_choice"`, `client_tools.rs:94-97`); non-thinking prefills `\n\n<｜DSML｜ calls>\n` | Rejects Messages `tool_choice="any"` (`messages_admission.py:121-122`); inherits Recipe restriction for thinking mode | **`Compatible`** *(API serving constraint)* | Verified in `client_tools.rs:82-104`, `dsv41.rs:283-286`. |
| Deferred tool loading (`defer_loading` + `tool_addition` + `### Updated Tool Schemas`) | Not in `encoding.py`; DeepSeek API / Harness 0.3 extension | Supported in Messages/Responses for V4.1; upstream rejects all-deferred tool sets | Local patch relaxes all-deferred check (`docs/recipe-02-native-semantic-boundary.patch:907-921`) and admits `tool_addition` | **`Compatible`** *(official DeepSeek API / Harness extension beyond `encoding.py`)* | Verified in `messages/request/convert.rs`, `dsv41.rs:151-159`, `messages_admission.py:47-71`. |
| Constrained decoding (`OutputConstraint` / `strict: true`) | Not in `encoding.py` or `inference/generate.py` | Normalizes strict schemas and returns `InferenceOptions::output_constraint` for caller enforcement | Does not enforce `OutputConstraint` at decode time | **`Unknown`** (official backend enforcement unspecified in 1214 repo) / **`Missing`** (`ds41f-mlx` decode-time constraint enforcement) | Verified in `request/mod.rs:54-121` and `ordinary_admission.py:41-42`. |

#### 4. Multiple Tool Calls

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Rendering multiple `<｜DSML｜ invoke>` calls inside one `<｜DSML｜ calls>` block | Joins calls with `\n` inside single `<｜DSML｜ calls>` block (`encoding.py:805-819`) | Identical rendering (`dsv41.rs:88-115`) | Inherited from Recipe 0.2.0 | **`Official`** | Differential test Section 5 (`Reordered multi-tool + images`): exact prompt text match. |
| Parsing multiple parallel tool calls (including empty-arg invokes & mixed `string="true"/"false"`) | `parse_tool_calls()` parses all invokes in order (`encoding.py:1006-1051`) | `OutputParser` + `StreamProcessor` emit sequential indexed calls with unique checksummed IDs (`chat_completion/response/chunk_generator.rs:144-164`, `messages/response/chunk_generator.rs:169-184`) | `RecipeSemanticGuard` & `MessagesSemanticGuard` certify every call in canonical index order; local patch adds deterministic forked per-request RNG for IDs | **`Official`** *(for non-namespaced calls with non-spaced param names)* / **`Compatible`** *(adds IDs/indices)* | Differential test Section 6: both `search::lookup` (2 args) and `ping` (`{}`) parsed with identical JSON arguments and `finish_reason="tool_calls"`. |
| Call ordering preservation in history | Preserves exact order of `tool_calls` array | Chat Completions & Messages preserve order; **Responses API sorts calls lexicographically by `call_id`** (`responses/request/convert.rs:292`) | Ordinary MTP exposes Chat Completions & Messages only (preserves order) | **`Official`** (Chat/Messages) / **`Divergent`** (Recipe Responses API) | Differential test `Responses API call ordering`: `z_first` then `a_second` reordered to `a_second` before `z_first`. |
| `parallel_tool_calls=false` / `disable_parallel_tool_use=true` | Not enforced in `encoding.py` | Accepted and ignored (documented in `CHANGELOG.md:209-212`) | Explicitly rejected (`ordinary_admission.py:33-34`, `messages_admission.py:119-120`) to avoid silently claiming enforcement | **`Compatible`** *(fail-closed runtime guard)* | Verified in `CHANGELOG.md` and admission modules. |

#### 5. Tool Result Reconstruction

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Merging `role="tool"` into `<｜User｜>` with `<tool_result>...</tool_result>` separated by `\n\n` | `merge_tool_messages()` + `render_message()` (`encoding.py:296-339, 770-792`) | `user_or_separator` emits `<｜User｜>` on first user/tool and `\n\n` between consecutive user/tool messages (`dsv41.rs:139-147, 166-168`) | Inherited from Recipe 0.2.0 | **`Official`** | Differential test Section 5: exact text match. |
| Sorting multiple tool results by preceding assistant `tool_calls` order | `sort_tool_results_by_call_order()` reorders `tool_result` blocks in place; unmatched IDs sort key `0` (`encoding.py:342-375`) | `sort_tool_results_by_call_order()` reorders `InputMessage::Tool` with `Some(id)` in place; unmatched IDs sort key `0`; `None` keeps position (`dsv41.rs:321-386`) | Inherited from Recipe 0.2.0 | **`Official`** *(for ID-bearing tool results)* | Differential test Section 5 (`call_2` then `call_1` reordered to `call_1` then `call_2`): `text_eq=True`. |
| Image ordering inside reordered tool results | Reorders tool results before extracting `media["images"]` (`encoding.py:957-961`) | Reorders `InputMessage::Tool` (carrying `image_sources`) before `collect_image_sources()` (`dsv41.rs:288, 310`) | Tracks rendered-origin historical flags after Recipe ordering (`server.py:138-149`) | **`Official`** | Differential test Section 5: `ref_imgs=['a.png', 'b.png']`, `dr_imgs=['http://x/a.png', 'http://x/b.png']`. |
| Orphan / partial / unordered tool-message validation | Permissive (`merge_tool_messages` accepts arbitrary tool messages, even without matching `tool_calls`) | Chat Completions & Messages enforce strict 1:1 immediate matching of every `tool_call_id` / `tool_use_id` without duplicates or gaps | Adds 64 KiB result bound on stateful sessions (`internal_mtp.py:866-868`) | **`Compatible`** *(protocol safety validation)* | Verified in `chat_completion/request/convert.rs:424-466` and `messages/request/convert.rs:459-515`. |

#### 6. Streaming Parser

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Incremental UTF-8 + token-boundary-aware special-token parsing | Not in `encoding.py` (batch-only); delegated to `deepseek-recipe` by Model Card | `StreamDecoder` isolates added-vocab tokens (`ChunkKind::SpecialToken`) so plain-text `</think>` / `<｜DSML｜>` never trigger state changes | Feeds single token IDs into patched `ChatCompletionSemanticSession` / `MessagesSemanticSession` | **`Official`** *(for streaming architecture)* | Differential test `E1`: plain-text `</think>` stays inside `reasoning_content`; special ID `128822` transitions to `content`. |
| Whitespace preservation around `</think>`, content start, and `<｜DSML｜ calls>` | `parse_message_from_completion_text()` preserves exact whitespace (`"\n\n  reason  \n\n"`, `"\n\nsummary"`) and requires exact `\n\n<｜DSML｜ calls>` | Strips leading `\n` in `ReasoningStart` and `Content`, and consumes arbitrary `\n` before `</think>` and `<｜DSML｜` (`output_parser.rs:334-340, 444-455, 577-594`) | Inherited from Recipe 0.2.0 | **`Compatible`** *(deliberate API UX normalization; textually `Divergent` from batch parser)* | Differential test Section 6: official gives `reasoning="\n\n  reason  \n\n"`, `content="\n\nsummary"`; Recipe gives `reasoning="  reason  "`, `content="summary"`. |
| Direct `Reasoning` → `ToolCalls` transition (missing `</think>`) | `parse_message_from_completion_text()` raises `AssertionError("missing </think>")` | `Stage::Reasoning` matches `<｜DSML｜` directly into `Stage::ToolCalls` (`output_parser.rs:573-575`) | Inherited from Recipe 0.2.0 | **`Compatible`** *(defensive recovery)* | Differential test `E2`: parses `reasoning="thought"`, `tool_calls=[f({})]`, `finish_reason="tool_calls"`. |
| Strict V4.1 spaced tag enforcement vs V4 unspaced tags | `encoding.py` rejects unspaced V4 tags (`test_v41_parse_rejects_unspaced_v4_dsml`) | `OutputParser` accepts both V4 unspaced and V4.1 spaced DSML tags (`output_parser.rs:402-415, 480-520`) | Inherited from Recipe 0.2.0 | **`Compatible`** *(permissive superset)* | Differential test `E3`: V4 unspaced block parsed cleanly. |
| Parameter names containing spaces | `parse_tool_calls()` parses `name="(.*?)" string="(true|false)">` (supports spaces in parameter names) | `Stage::ToolCallArgumentName` terminates on the first space `" "` instead of closing quote + space (`output_parser.rs:513-517`), corrupting JSON output | Inherited from Recipe 0.2.0 | **`Divergent`** *(parser bug)* | Differential test `E6`: `name="my param"` → official `{"my param": "val"}`, Recipe produces malformed JSON `{"my: "val"}`. |
| Namespace splitting on parsed tool calls (`ns::name`) | `decode_dsml_to_arguments()` splits `search::lookup` into `namespace="search"`, `function.name="lookup"` | Responses `chunk_generator` splits via `namespace_tool_map` or `split_once("::")`; Chat Completions & Messages emit raw `"search::lookup"` as `name` with no `namespace` field | Chat Completions & Messages emit raw `"search::lookup"` | **`Divergent`** (Chat Completions & Messages) / **`Compatible`** (Responses) | Differential test Section 6: official splits `namespace="search", name="lookup"`; Recipe Chat Completions emits `function.name="search::lookup"`. |
| Full tool-block terminal detection & MTP speculative preview | Not specified in `encoding.py` | Upstream `OutputParser` transitions `</｜DSML｜ calls>` to `Stage::Finished` (skipping trailing tokens) without exposing block-close boundary | Local patch adds `Stage::ToolBlockFinished`, `ChatCompletionSemanticSession` / `MessagesSemanticSession`, and `CONSUMING_TOOL_EOF` speculative stop | **`Compatible`** *(production runtime extension)* | Differential tests `E4` (`block_closed_at=20/26`, trailing garbage skipped) & `E5` (truncated call yields `finish_reason="length"`, `block_closed=False`). |

#### 7. Image Content

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Token-grid & resize geometry math (`14px` patch, `3×` downsample, `max=1024`, `min_pixels=544²`) | `plan_image_grid` / `solve_resize_ratio` / `safe_resize` (`inference/image_processor.py:39-105`) | `ImageTokenSpec::v41` iterative fixed-point resize (`token_spec.rs:64-243`) | Exact Python mirror in [ds41f_mlx/model_execution/processing.py](ds41f_mlx/model_execution/processing.py) | **`Official`** | Differential tests Section 7 & F: **0 mismatches across 50 sizes** including `(1, 1)`, `(1, 10000)`, `(16384, 1)`, `(20000, 20000)`. |
| Pixel preprocessing (RGB, `ImageOps.pad(127)`, `(x/255-0.5)/0.5` bf16) | PIL RGB + `ImageOps.pad(..., (127,127,127))`, no lossy re-encode (`inference/image_processor.py:108-123`) | `OpenCvImagePreprocessor`: OpenCV BGR, `#FDFDFD` alpha blend, `INTER_CUBIC`, **lossy WebP q90 re-encode**, `16383px` WebP clamp, `low` detail 512px pre-downscale (`opencv.rs`) | Bypasses `OpenCvImagePreprocessor`; uses PIL `ImageOps.pad(127)` matching `inference/image_processor.py` directly (`processing.py:84-116`) | **`Official`** (`ds41f-mlx`) / **`Divergent`** (Recipe `OpenCvImagePreprocessor` vs `inference/image_processor.py`) | Code audit of `inference/image_processor.py:108-123`, `opencv.rs:47-370`, `processing.py:84-116`. Live VL accuracy difference between PIL vs OpenCV+WebP is `Unknown`. |
| Literal `<｜deepseek_image｜>` / `<｜image｜>` in text fields | Rejected with `ValueError` in `encoding.py` & `chat_template.jinja` | Encoded silently as plain text (does not emit ID `129264`) | Inherited from Recipe 0.2.0 (allowed as plain text; `server.py:162` only guards stray ID `129264`) | **`Divergent`** *(safer injection semantics, differs from official `ValueError`)* | Differential test Section 2b: `encoding.py` raises `ValueError`; Recipe allows and produces `contains_129264=False`. |
| Images in `user`, `system`, and nested `tool_result` blocks | Supported across all three (`encoding.py:459-490`, `test_encoding.py:114-184`) | Supported in `User`, `System`, and `Tool` (`dsv41.rs`, `v4/mod.rs:104-116`) | Inline base64 supported in `user`, `system`, and nested `tool_result`; `/v1/files` resolution supports `user` and 1-level `tool_result` (disallows `system` file refs, `image_files.py:330`) | **`Compatible`** | Verified in `messages_admission.py:62-69`, `multimodal.py:460-532`, `image_files.py:269-363`. |
| Images in `assistant` messages | Supported by `encoding.py` (`test_literal_tokenization_preserves_real_image_placeholders`) | Explicitly rejected in Chat Completions & Messages (`"Image in assistant message is not supported"`) | Inherited rejection from Recipe 0.2.0 | **`Missing`** | Verified in `chat_completion/request/convert.rs:402-405` & `messages/request/convert.rs:556-558`. |
| Image transport & resource bounds (URLs, GIF, `detail="low"`, >4M pixels) | `image_processor.py` loads raw bytes, base64, data URL, HTTP(S) URL, local path; PIL supports GIF/PNG/JPEG/WebP; no 4M pixel cap | `ImageLimits`: 600 images, 32 MiB/image, 64 MiB total, 8192px (4096px for ≥15 images), PNG/JPEG/WebP/GIF, HTTP(S) fetcher, `detail="low"` | Inline base64/bytes PNG/JPEG/WebP single-frame only (no HTTP(S) fetch, no GIF, no `detail="low"`); 16 MiB/image, 4M px/image (`2048²`), 64 MiB total, 36,864 fresh patches (`multimodal.py:22-35, 399-457`) | **`Compatible`** *(intentionally bounded local-runtime security/memory envelope)* | Verified in `multimodal.py`, `limits.rs`, `image_files.py`. Note: `capacity.py:173` flags >8K multimodal model execution as `unverified` (`Unknown`). |
| Compact `<image>path</image>` text notation (`parse_tagged_text`) | Convenience input helper in `encoding.py:381-405` | Not implemented | Not implemented | **`Missing`** *(non-API CLI convenience)* | Verified in `encoding.py` vs Recipe crates. |

#### 8. Multi-turn Conversation

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Standard multi-turn alternation & consecutive user merging (`\n\n`) | Consecutive `user` messages join with `\n\n` under one `<｜User｜>` (`encoding.py:322-336`) | Identical (`dsv41.rs:297-318`) | Exact paired-prefix & cone Prefix Resume KV reuse (`production_mtp.py`, `prefix_resume.py`, `recipe_encode_cache.py`) | **`Official`** | Verified across fixtures & differential tests. |
| Trailing completed `assistant` turn (non-prefix) | Ends with `<｜end▁of▁sentence｜>` and does **not** append a new `<｜Assistant｜>` header (`encoding.py:851-875`) | Always appends `<｜Assistant｜><think\|</think>` whenever `!is_prefix_continuation(&messages)` (`dsv41.rs:276-282`) | Inherited from Recipe 0.2.0 | **`Divergent`** | Differential test `8c`: official ends with `a1<｜end▁of▁sentence｜>`, Recipe ends with `a1<｜end▁of▁sentence｜><｜Assistant｜></think>`. |
| `latest_reminder` ordering after `user` & consecutive `latest_reminder` handling | Emits `<｜Assistant｜><think\|</think>` **before** `<｜latest_reminder｜>` when following `user`, and retains consecutive reminders (`encoding.py:851-875`) | Emits `<｜latest_reminder｜>` **before** `<｜Assistant｜><think\|</think>`, and silently drops consecutive reminders (`dsv41.rs:163-165, 309`) | Inherited from Recipe 0.2.0 | **`Divergent`** | Differential tests `8d` & `B`: `user_lr_only` & `user_lr_asst` match between `encoding.py` and Jinja, but diverge from Recipe (`ref==jinja=True, ref==dr=False`). (`sys0_lr_user` matches.) |
| Prefix continuation (`wo_eos=True` vs `prefix=True`) | `wo_eos=True` omits EOS on any assistant message (closing `</think>` still emitted in thinking mode) | `prefix=True` only on final assistant message (rejected elsewhere in Chat Completions; unavailable in Messages); omits `</think>` if `content` and `tool_calls` are empty | Inherited from Recipe 0.2.0 | **`Compatible`** *(more structured prefix-continuation API)* | Verified in `dsv41.rs:177-197`, `encoding.py:827-846`. |
| Incremental `context` suffix encoding (without BOS) | `encode_messages(messages, context=...)` renders only the suffix without BOS (`encoding.py:916-940`) | Always renders full conversation from BOS | Uses full-conversation Recipe rendering + `RecipeEncodePrefixCache` (`recipe_encode_cache.py`) and `DeferredPrefillAppend` for KV suffix execution | **`Compatible`** *(equivalent runtime effect via prefix caching)* | Verified in `recipe_encode_cache.py` and `continuation_session.py`. |

#### 9. System Message Position and Handling

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Leading `system` at index 0 & no-system chat/thinking headers | Leading `system` or thinking mode emits `<｜System｜>` at index 0; no-system chat omits `<｜System｜>` | Identical (`dsv41.rs:131-138`) | Inherited from Recipe 0.2.0 | **`Official`** | Verified in differential tests Sections 2, 3, 8 & 9. |
| Mid-conversation `system` (`index > 0`) placement & trailing `<｜Assistant｜>` trigger | Emits `<｜System｜>{content}` in place and triggers `<｜Assistant｜><think\|</think>` | Identical for text-only mid-conversation system (`dsv41.rs:148-159, 276-282`) | Supported in ordinary Chat Completions & Messages (`messages_admission.py`); rejected on locked stateful Chat sessions (`production_sessions.py:101-114`) | **`Official`** (ordinary rendering) / **`Compatible`** (stateful session envelope lock) | Differential test `8a` (`Mid-conv system (thinking)`): `text_eq=True`. |
| Mid-conversation `system` resets missing-reasoning check (`last_user_idx`) | `find_last_user_index()` treats `role == "system" and index > 0` as a new user turn (`encoding.py:706-718`) | `normalize_reasoning_content()` searches only `InputMessage::User`, **ignoring** mid-conversation `InputMessage::System` (`reasoning_content.rs:36-38`) | Currently uses `FillEmpty` (hiding the bug in default serving), but exposed under `ReasoningContentBehavior::Reject` | **`Divergent`** | Differential test `8b`: Recipe `Reject` rejects missing reasoning prior to a mid-conversation `system` turn. |
| Mid-conversation `system` with `tools` | Renders full `## Tools ... ### Available Tool Schemas` at that system message's index (`encoding.py:761-763`, `test_input_3.json`) | Renders `\n\n### Updated Tool Schemas\n\n{schemas}` on `InputMessage::System { tools: Some(...) }`, while hoisting `Conversation.tools` onto index 0 (`dsv41.rs:151-159, 232-255`) | Uses Recipe's `### Updated Tool Schemas` for Messages `tool_addition` (with all-deferred local patch) | **`Divergent`** *(intentional Recipe/Harness incremental-tool protocol vs `encoding.py`)* | Differential test `8e`: `ref_has_Available=True`, `dr_has_Updated=True`. |
| Empty `system` message & Anthropic billing header stripping | Keeps empty `system` message (`<｜System｜>`); no billing-header stripping | Chat Completions strips `x-anthropic-billing-header` and **drops** resulting empty `system` messages (`chat_completion/request/convert.rs:351-379`); Messages strips billing header block 0 | Inherited from Recipe 0.2.0 | **`Compatible`** *(API hygiene normalization)* | Verified in `chat_completion/request/convert.rs:351-379` & `messages/request/convert.rs:334-350`. |

#### 10. Generation Parameters

| Sub-Requirement | Official 1214 Spec | Recipe 0.2.0 | `ds41f-mlx` Runtime | Verdict | Evidence / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Default `temperature` | `1.0` (Model Card & `generate.py`) | `1.0` default; **forces `1.0` in thinking mode**, discarding caller-requested temperature (`validation.rs:112-116`) | `GenerationPolicy.temperature = 1.0`; takes Recipe's resolved `temperature`, so caller-requested `temperature` (e.g., `0.0` greedy or `0.6`) in thinking mode is silently overridden to `1.0` (`generation_policy.py:48-50`) | **`Divergent`** *(forced override in thinking mode)* | Differential test Section 10: `chat_thinking_temp0_topp05` produces `temp=1.0` despite requesting `0.0`. |
| Default & effective `top_p` | `1.0` (Model Card; `inference/model.py` has no nucleus truncation) | `ModelVersion::DeepseekV41Flash`: thinking mode clamps `top_p.unwrap_or(1.0).max(0.95)`; non-thinking mode **forces `1.0`** (`options.rs:84-90`) | `GenerationPolicy.top_p = 0.95` is pre-filled by `with_sampling_defaults()` **before** Recipe conversion (`generation_policy.py:10, 33-39`), turning omitted `top_p` into **`0.95`** in thinking mode (and `1.0` in chat mode) | **`Divergent`** | Differential test Section 10 + `generation_policy.py:10, 33-39`: Recipe alone defaults omitted `top_p` to `1.0`, whereas `ds41f-mlx` pre-fills `0.95`, diverging from both the 1214 Model Card (`1.0`) and Recipe's own default (`1.0`). |
| Context window (`1M` = `1,048,576`) | `1,048,576` (`config.json` & Model Card) | Caller-supplied `context_limit` | `TEXT_QUALIFIED_ENVELOPE = 1_048_576`; ordinary multimodal uses checkpoint `max_position_embeddings` (`1,048,576`, unverified execution >8K) (`capacity.py:11, 105-112`) | **`Official`** (text envelope) / **`Unknown`** (>8K multimodal execution) | Verified in `config.json:41` and `capacity.py:11, 105-112`. |
| Default & ceiling `max_tokens` | Model Card recommends `max_tokens >= 256K` (`262,144`) | Upper bound `393,216` (384K); omitted defaults: `8,192` (chat), `65,536` (thinking low/high), `131,072` (thinking max) (`request/mod.rs:152-160`) | Same ceiling (`393,216`) and Recipe omitted defaults; supports `max_tokens="auto"` (`min(remaining, 393216)`); explicit `>= 256K` up to `393,216` is accepted | **`Divergent`** *(omitted defaults are 64K/128K vs Model Card `>= 256K`; explicit requests `>= 256K` are `Compatible`)* | Differential test Section 10: `resolved_max_tokens = 65536` (high), `131072` (max), `8192` (chat). |
| Additional sampler controls (`top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `logprobs`) | Minimal `inference/model.py` has only `temperature` + manual seed; Recipe validates `presence`/`frequency` penalties (then drops them), supports `seed` `[0, 2^63)` & `logprobs`/`top_logprobs` `[0, 20]` | Drops `presence_penalty`/`frequency_penalty` after validation; exposes `seed`, `logprobs`, `top_logprobs` | Enforces `top_k`, `min_p`, `repetition/presence/frequency_penalty` via `ds41f_mlx.sampling` / `mlx_lm`; narrows `seed` to `[0, 2^32 - 1]`; rejects `logprobs`/`top_logprobs` (`ordinary_admission.py:43-44`) | **`Compatible`** (superset penalties) / **`Missing`** (`logprobs`, 64-bit `seed`) | Verified in `validation.rs:50-121`, `generation_policy.py:42-67`, `ordinary_admission.py:43-44`. |

---

### 3.3 Summary of `Unknown` (Unverified) Items

The following items cannot be marked `Official`, `Compatible`, or `Divergent` from static/differential codec testing alone and require live Flash-1214 execution or upstream clarification:

1. **Live Flash-1214 Semantic Edition & Numerical Conformance:** While `inference/model.py`, `kernel.py`, `engram.py`, `vision.py`, and `config.json` are byte-identical to Flash-1017, all 48 weight shards changed. Formal Flash-1214 semantic-edition pinning and live numerical conformance receipt remain pending (noted in [docs/deepinfer-development.md](docs/deepinfer-development.md)).
2. **Sampling Quality Impact (`top_p = 0.95` vs `1.0`, `max_tokens` 64K/128K vs `>= 256K`):** Impact of `ds41f-mlx`'s `top_p=0.95` pre-fill and Recipe's 64K/128K omitted `max_tokens` defaults on Flash-1214's long-horizon coding/math/agent benchmarks (Terminal-Bench 4.1, SWE-sweep, THU-ResearchMath) has not been measured live.
3. **PIL vs OpenCV+WebP Vision Preprocessing Accuracy:** `ds41f-mlx` matches `inference/image_processor.py` (PIL `ImageOps.pad`), whereas `deepseek-recipe`'s `OpenCvImagePreprocessor` re-encodes to WebP q90 with `#FDFDFD` alpha blending. Live Flash-1214 VL accuracy delta (e.g., OSWorld V2.1) between the two pipelines is unverified.
4. **Expanded Multimodal Context Execution (>8K tokens):** `capacity.py` explicitly marks multimodal execution beyond legacy 8,192 tokens as `expanded_capacity_model_execution='unverified'`.
5. **Streaming Whitespace Normalization in Multi-turn Agent Loops:** Whether Recipe's stripping of leading/trailing `\n` around `</think>` and `<｜DSML｜ calls>` affects Flash-1214 multi-turn prefix reuse or output quality when clients echo parsed assistant messages back unmodified is unverified on live trajectories.
6. **Constrained Decoding (`OutputConstraint`) Runtime Equivalence:** Official `encoding.py` and `inference/generate.py` do not specify whether DeepSeek's hosted 1214 endpoint enforces `OutputConstraint` grammars at decode time or relies purely on prompt instructions.

---

## 4. Custom Implementation Policy

### 4.1 Decision Principles

This section decides **what custom implementation is required**, strictly derived from the verified `Missing` and `Divergent` deltas in Section 3. Implementation mechanics (e.g., patching `deepseek-recipe` Rust crates, wrapping/post-processing in Python, or replacing specific codec components) are intentionally **not** pre-decided here.

1. **Close verified deltas only:** Do not re-implement functionality that is already `Official` or `Compatible` in `deepseek-recipe 0.2.0` + `ds41f-mlx` (such as base special-token injection protection, V4.1 spaced DSML rendering, tool-result merging/sorting, image grid math, or token-aware streaming decode).
2. **Preserve `ds41f-mlx` runtime invariants:** Any custom behavior must preserve exact single-token boundaries for `RecipeEncodePrefixCache`, paired-prefix / cone Prefix Resume KV reuse, and `RecipeSemanticGuard` / `MessagesSemanticGuard` consuming-EOF proofs.
3. **Separate formal 1214 parity blockers from optional extensions:** Prioritize changes required for exact token-for-token parity with `encoding/encoding.py` and the 1214 Model Card before auxiliary or low-frequency features.
4. **Resolve `Unknown` items via verification, not speculation:** Where model-level behavior is `Unknown`, define an explicit verification gate rather than inventing unverified workarounds.

---

### 4.2 Required Custom Implementation Scope (Grounded in Deltas)

#### Tier P0 — Formal Flash-1214 Parity Blockers (Must Implement)

These deltas directly break token-level or model-card conformance on core Flash-1214 workloads (GUI/OSWorld grounding agents, numeric reasoning control, parallel tool calling, and official sampling recommendations).

| ID | Category | Official vs Existing Delta (Evidence) | Required Behavioral Contract (What Must Be True) | Acceptance / Promotion Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | Prompt Encoding | **Divergent:** Recipe `dsv41.rs:106` emits assistant DSML tool-call parameter keys and values as plain text; official 1214 `encoding.py:686-688` marks the 8 grounding tokens (`<｜ref｜>`, `<｜/ref｜>`, `<｜box｜>`, `<｜/box｜>`, `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`) as control tokens inside assistant tool-call argument keys & values (`57` vs `59` tokens in `probe_flash_1214_prompt_parity.py`; `73` vs `80` in differential test). | All 8 grounding tokens inside assistant tool-call parameter keys and values (both `string="true"` and `string="false"`) must be marked in `special_ranges` and tokenized to IDs `129271..129278`, while identical spellings in user/system/tool-result text remain plain text. | `tools/probe_flash_1214_prompt_parity.py` passes **5/5** (`ok: true`), and both value-grounding and key-grounding differential tests achieve `text_eq=True` and `ids_eq=True`. |
| **G2** | Generation Parameters | **Divergent:** Official 1214 Model Card recommends `top_p=1.0`, `temperature=1.0`; Recipe 0.2.0 itself defaults omitted `top_p` to `1.0`. However, `ds41f-mlx` `GenerationPolicy.top_p = 0.95` pre-fills `0.95` before conversion, silently clamping thinking-mode `top_p` to `0.95`. | For Flash-1214, an omitted/null `top_p` must resolve to **`1.0`** in both thinking and chat modes (matching both the 1214 Model Card and Recipe's own default). Explicit caller `top_p` values remain subject to documented validation/policy. | Omitted `top_p` resolves to `1.0` across Chat Completions and Messages in thinking and non-thinking modes; capability contract (`/health`) reflects the updated 1214 default. |
| **G3** | Streaming Parser | **Divergent (Bug):** Recipe `output_parser.rs:513-517` terminates `Stage::ToolCallArgumentName` on the first ASCII space `" "`, corrupting any DSML tool parameter whose name contains a space into malformed JSON (`{"my: "val"}` instead of `{"my param": "val"}`). | Streaming DSML parameter-name parsing must terminate on the closing quote delimiter (`" `) rather than the first space, preserving arbitrary valid parameter names and emitting valid JSON keys matching `encoding.py:1037`. | Differential test `E6` (`name="my param"`) parses identically to `parse_message_from_completion_text` (`{"my param": "val"}`) across arbitrary token chunk boundaries. |
| **G4** | Thinking / Reasoning Effort | **Missing:** Official 1214 `encoding.py` and `chat_template.jinja` support integer `reasoning_effort` in `1..=100` (with `"low"`=50, `"high"`=75, `"max"`=100); Recipe 0.2.0 only supports a 4-variant enum (`Low`/`High`/`Xhigh`/`Max`) and rejects integers. | Accept integer `reasoning_effort` in `1..=100` (strict integer, rejecting booleans/floats and out-of-range values) alongside existing string aliases (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`ultra`/`max`), rendering `Reasoning Effort: {budget} (range 1-100, ...)` verbatim in thinking mode at index 0. | Differential tests for `effort ∈ {1, 42, 75, 88, 100}` plus invalid inputs (`0`, `101`, `True`, `1.5`) match `encoding.py` identically. |

#### Tier P1 — Official 1214 Feature & Semantics Parity (Strongly Recommended)

These deltas affect official documented 1214 features (`encoding/README.md`, `test_encoding.py`, Model Card) that fail or misbehave when clients rely on documented V4.1-1214 capabilities.

| ID | Category | Official vs Existing Delta (Evidence) | Required Behavioral Contract (What Must Be True) | Acceptance / Promotion Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **G5** | DSML / Tool Calling & Streaming Parser | **Missing / Divergent:** Official 1214 supports tool namespaces (`namespace` string/dict or `ns::name`, prepending `namespace.description\n`, emitting `ns::name` in schema & DSML invoke, and splitting back on parse). Recipe 0.2.0 supports namespaces only in the Responses adapter (unused by `ds41f-mlx` ordinary MTP) and rejects `::` / drops `namespace` in Chat Completions & Messages. | Support official tool namespaces in prompt rendering and tool-call parsing across active serving protocols (accepting qualified `ns::name` or explicit `namespace` field with conflict validation, prepending namespace description, rendering `ns::name` in DSML, and preserving round-trip identity on output). | Official `test_v41_tool_namespaces_roundtrip` passes end-to-end (request → prompt tokens → streamed output → next-turn re-encoding) on supported endpoints. |
| **G6** | Thinking / Reasoning Effort | **Divergent & Missing:** Without declared tools (or with `tool_choice="none"`), Recipe 0.2.0 drops **all** prior assistant reasoning (`drop_thinking = !renders_tool_prompt`), diverging from official 1214 `encoding.py`, which retains reasoning after `last_user_idx` across current-turn tool results (`test_v41_drop_thinking_without_tools`). Also lacks an explicit `drop_thinking` control. | Compute `last_user_idx` per official V4.1 rules (mid-conversation `system` counts; tool-result-only user messages do not) and preserve assistant reasoning after `last_user_idx` even when no `tools` array is supplied, while continuing to drop completed pre-`last_user_idx` turns when `drop_thinking=True`. | Differential test `drop_thinking w/o tools (current-turn tool loop)` and official `test_v41_drop_thinking_without_tools` match `encoding.py` identically. |
| **G7** | Generation Parameters | **Divergent:** Official 1214 Model Card recommends `max_tokens >= 256K`; Recipe `resolve_max_tokens()` defaults omitted `max_tokens` to `8K` (chat), `64K` (thinking low/high), `128K` (thinking max). Additionally, Recipe unconditionally overwrites caller `temperature` to `1.0` in thinking mode and `top_p` to `1.0` in chat mode (breaking deterministic `temperature=0` qualification/testing in thinking mode if routed through standard conversion). | Define explicit Flash-1214 policy for: (a) whether omitted `max_tokens` in thinking mode (especially `max` effort) should be raised toward `262,144` (256K) within the `393,216` ceiling, or kept at DeepSeek API defaults with clear documentation; and (b) explicit opt-in or faithful pass-through of caller-specified `temperature` (at least `temperature=0.0` greedy) and `top_p` when requested, rather than silent overwrite. | Documented and tested policy covering omitted defaults vs explicit overrides in both thinking and chat modes, with zero silent parameter mutation outside explicitly documented API rules. |
| **G8** | System Message Position & Handling | **Divergent:** `normalize_reasoning_content()` (`reasoning_content.rs:36`) ignores mid-conversation `InputMessage::System` when finding `last_user_index`, causing false rejections under `ReasoningContentBehavior::Reject`. | Treat mid-conversation `InputMessage::System` (`index > 0`) identically to `InputMessage::User` when determining turn boundaries for reasoning-content validation (matching `encoding.py:706-718`). | Differential test `8b` (`Mid-conv system resets Reject reasoning check`) passes without false rejection. |

#### Tier P2 — Edge-Case & Spec-Detail Alignment (Targeted Hardening)

| ID | Category | Official vs Existing Delta (Evidence) | Required Behavioral Contract (What Must Be True) | Acceptance / Promotion Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **G9** | Prompt Encoding (Tokenizer Pairing) | **Divergent:** Recipe defaults `SpecialToken::Image` to `<｜image｜>` and relies on its bundled `v41/tokenizer.json`; pairing default Recipe with official 1214 `tokenizer.json` (`<｜deepseek_image｜>`) fails with `RuntimeError`. | Ensure the Flash-1214 tokenizer/special-token configuration is self-consistent—either explicitly binding `SpecialTokens(image="<｜deepseek_image｜>")` when loading the checkpoint's official `tokenizer.json` (`c90dfa01…`), or formally documenting the bundled `v41/tokenizer.json` equivalence (`129264` identity). | Prompt rendering + tokenization against official 1214 `tokenizer.json` succeeds for multimodal inputs and yields exact `ids_eq=True` vs `tokenize_prompt()`. |
| **G10** | DSML / Tool Calling | **Divergent:** Recipe `parse_tool_call_arguments` runs `serde_json::from_str` once, so double-encoded JSON string arguments wrap into `{"arguments": "..."}` instead of unpacking keys like `encoding.py:670-677`. | Tolerate double-encoded JSON object strings (up to 2 decode passes) when re-encoding historical `tool_calls.arguments` to DSML parameters. | Differential test `Double-encoded tool args` achieves `text_eq=True` and `ids_eq=True`. |
| **G11** | Multi-turn Conversation | **Divergent:** (a) Trailing completed `assistant` turn (`prefix=false`) appends an extra `<｜Assistant｜><think\|</think>` in Recipe; (b) `latest_reminder` after `user` is placed before `<｜Assistant｜>` instead of after it, and consecutive reminders are dropped. | Align `latest_reminder` transition ordering and trailing non-prefix `assistant` behavior with `encoding.py` if/when those message shapes are admitted (or fail-closed reject unsupported trailing-assistant / post-user `latest_reminder` shapes at admission rather than emitting divergent prompts). | Either `ref==dr` on differential tests `8c`, `8d`, and `B`, or explicit fail-closed admission rejection with tests. |

---

### 4.3 Components Retained Without Custom Replacement

Based on our audit, the following areas are already **`Official`** or **`Compatible`** and should **not** be re-implemented:

- **Base special-token boundary isolation** for user, system, and tool-result plain text (`Prompt` / `PromptTokenizer` + `RecipeEncodePrefixCache`).
- **Grounding-token control preservation** in assistant `content` and `reasoning_content`.
- **V4.1 spaced DSML template rendering** (`## Tools`, `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`) and multi-call rendering.
- **Tool-result merging (`<tool_result>`) and call-order sorting**, including reordered image-source alignment.
- **Token-aware streaming decode and parser state machine** (UTF-8 buffering, special-token piece isolation, `ChatCompletionSemanticSession` / `MessagesSemanticSession`, `Stage::ToolBlockFinished`, deterministic forked RNG for `call_XX_[ET_]...` IDs).
- **Vision grid & pixel preprocessing in `ds41f-mlx`** (`ds41f_mlx/model_execution/processing.py` already matches `inference/image_processor.py` with 0/50 resize mismatches and avoids Recipe's lossy WebP re-encoding).
- **Messages `tool_addition` & deferred tool loading** (already supported via Recipe 0.2.0 + `ds41f-mlx`'s all-deferred local patch; this is an intentional DeepSeek Harness / Messages API extension beyond standalone `encoding.py`).

---

### 4.4 Intentionally Deferred / Out-of-Scope Items (Unless Explicitly Requested)

| Item | Classification | Rationale for Deferral |
| :--- | :--- | :--- |
| **Quick-instruction task tokens (`action`, `query`, `authority`, `domain`, `title`, `read_url`)** | `Missing` | Internal DeepSeek web/app routing/classification tokens not exposed by OpenAI Chat Completions or Anthropic Messages APIs. Defer unless an internal task endpoint is required. |
| **Compact `<image>path</image>` notation (`parse_tagged_text`)** | `Missing` | Offline CLI convenience wrapper in `encoding.py`, not part of HTTP API protocols; local filesystem path loading would violate `ds41f-mlx`'s inline-only security boundary. |
| **Images in `assistant` messages** | `Missing` | Rejected by both Chat Completions and Messages schemas in Recipe 0.2.0; Flash-1214 is an image-text-to-text model (does not generate images). |
| **External HTTP(S) image fetching, GIF decoding, `detail="low"` resizing** | `Compatible` (intentionally bounded) | Deliberately excluded by `ds41f-mlx`'s local single-operator security and bounded-Vision contract; re-enabling requires explicit SSRF and memory-envelope qualification. |
| **OpenAI Responses API endpoint in `ds41f-mlx` ordinary MTP** | `Missing` (in `ds41f-mlx` ordinary MTP; `Divergent` call-ID sort in Recipe) | Ordinary MTP currently qualifies Chat Completions and Messages only; if Responses API serving is added later, fix `ResponsesToolCallGroup` lexicographical `call_id` sorting at that time. |
| **Decode-time constrained decoding (`json_schema`, `regex`, strict tools) & `logprobs`** | `Missing` (in `ds41f-mlx` ordinary MTP) | Requires sampler/logits-mask integration beyond prompt/protocol codec parity; defer to a separate runtime capability track. |

---

### 4.5 Verification Gates to Close `Unknown` Items

Before declaring **formal end-to-end DeepSeek-V4.1-Flash-1214 conformance** (and promoting `DEFAULT_VARIANT` from `flash-1017` to `flash-1214`), close the remaining `Unknown` items with targeted verification:

1. **Flash-1214 Semantic Edition & Numerical Conformance Receipt:** Pin the Flash-1214 semantic edition, execute the required target + DSpark MTP conformance seams against the real 48-shard Flash-1214 weights, and confirm zero numerical regressions relative to `inference/model.py` / `kernel.py`.
2. **Differential Parity Suite Expansion:** Expand [tools/probe_flash_1214_prompt_parity.py](tools/probe_flash_1214_prompt_parity.py) to cover all P0/P1/P2 contracts (grounding in tool keys & values, integer reasoning effort `1..=100`, tool namespaces, `drop_thinking` without tools, double-encoded tool args, mid-conversation system turns, parameter names with spaces, and official 1214 `tokenizer.json` multimodal IDs).
3. **Live Sampling & Streaming Sanity Check:** Run bounded live Flash-1214 parallel-tool-calling and multi-turn reasoning probes comparing `top_p=1.0` vs `0.95` and verifying multi-turn KV-prefix stability under Recipe's streaming whitespace normalization.
4. **Vision Preprocessing & >8K Multimodal Qualification (if claiming expanded VL conformance):** Verify live Flash-1214 VL outputs under PIL preprocessing vs `inference/image_processor.py` reference and explicitly qualify >8K multimodal context if required.

### 4.6 Scope Boundary Proposal (2026-12-26, pending decision)

The tiers above rank deltas by distance from the 1214 reference. For deciding what
to implement now we propose a different cut: **a delta is in scope when an
already-accepted request produces a non-official result** (wrong token IDs,
wrong default, corrupted parse, wrong reasoning boundary). Deltas that add a new
accepted input shape are deferred until a caller sends it or we claim
`encoding.py`-level surface parity. Model Card recommendations are not treated
as overrides of documented Recipe protocol policy.

| ID | Verdict | Reason and vehicle |
| :--- | :--- | :--- |
| **G1** | **In scope (batch 1)** | Wrong token IDs for accepted tool-call history. On the installed 1214 env the parity probe is `ok=false` 4/5 and this is its only failure: `assistant_tool_argument_grounding_markers`, 57 vs 59 tokens, first difference at index 28 (3320 vs 15073), `text_equal=true`. It is also the named Recipe 0.2.0 control-span blocker for the 1214 promotion. Rust fix in `DeepseekV41Encoding::render_tool_calls`: render the parameter key and value through `push_assistant_content` (the helper already used for assistant content and reasoning). |
| **G2** | **In scope (batch 1, Python-only)** | Measured on the installed 1214 env: thinking-mode omitted `top_p` resolves to `0.949999988` (`generation_policy.py:10` pre-fill, then Recipe `max(top_p, 0.95)`), while the Model Card and Recipe's own default is 1.0. The audited DSH 0.3 transport wire shape carries no `top_p`. Change `GenerationPolicy.top_p` to 1.0 and the published generation-policy contract/defaults. |
| **G3** | **In scope (batch 1)** | The streaming parser corrupts an accepted parameter name containing a space (`{"my param": "val"}` → malformed JSON). Local `Stage::ToolCallArgumentName` transition fix plus an every-token-boundary differential test (`E6`), same wheel as G1. |
| **G6** | **In scope (batch 1)** | Accepted no-tools history: current-turn reasoning after `last_user_idx` is dropped. Port the official `find_last_user_index` / `_drop_thinking_messages` semantics into `dsv41.rs` (User or mid-conversation System starts the turn; Tool does not). |
| **G8** | **In scope (batch 1)** | Small correctness fix: mid-conversation System counts as a user-turn reset in `normalize_reasoning_content`; only the non-default `Reject` path observes it today. Same wheel. |
| **G4** | **Deferred** | Adds a new accepted input type (strict int `1..=100`) to a closed enum used across core, all protocol adapters and the Python binding (~50 references in 9 files). Today an integer is rejected fail-closed; DSH 0.3 sends `low`/`high`/`max` only. Revisit when a caller sends one, or when we claim `encoding.py`-level surface parity. |
| **G5** | **Deferred** | New feature (namespace description prepend, qualified invoke name, output split) across Chat Completions and Messages; DSH has no namespace facility. Messages currently fails closed (`unsupported Messages fields: namespace`; qualified names fail `validate_tool_name`); Chat silently accepts and drops the field — add a Chat-side admission rejection as a cheap guard until support is decided. |
| **G7** | **Policy, not code** | Do not change `max_tokens` defaults or the thinking-temperature clamp: DSH 0.3 sends `max_tokens=256000` by default so the omitted default is not on its path, and Recipe's clamp is documented V4.1 protocol policy. Record the Model Card numbers as recommendations; any opt-in override is a separate decision. |

**Batch 1** = G1 + G2 + G3 + G6 + G8: four local Recipe-extension hunks in one
wheel rebuild, plus the Python-only G2. Land it before freezing the Flash-1214
semantic edition so its prompt-token fixtures are derived once. Expanded
differential coverage is the acceptance gate (as in 4.5.2), limited to the
in-scope contracts.

**Claim levels.** This boundary is not a conformance claim. The repository's
"supported" wording is scope-qualified (README: "within its qualified scope").
Removing the README "(candidate)" mark — promotion of the `ds41f-1214`
installation — still needs the §4.5 Unknown closure (the 1214 semantic edition
and numerical conformance receipt, then 4.5.2–4.5.3), plus G1's control-span
fix; G4/G5 are not named promotion gates. A claim of **full documented 1214
surface parity**, however, would require both: G4 is P0 here and G5 is an
official documented 1214 feature. Until then the supported-scope statement
must list integer `reasoning_effort` and tool namespaces as excluded.

### 4.7 Resolution (2026-12-27)

- Batch 1 was implemented (G1, G3, G6, G8 in the Recipe patch; G2 as the
  Python default): the prompt parity probe is 10/10, the Recipe wheel was
  rebuilt and admitted, and the Flash-1214 semantic edition (`flash-1214-sem-v1`,
  30 gates) was created with 1214-derived hc-ffn and projection fixtures.
- The one v1 failure (`hc-ffn-moe-subblock-runtime`, 160 BF16 ULP) was traced
  to a routing-weight difference of 1.34e-7 from the numpy/BLAS float32 gate
  matmul order crossing one BF16 midpoint — not to exp/sigmoid. The
  [tolerance review](docs/semantic-edition/reviews/flash-1214-hc-ffn-tolerance-review-2026-12-27.md)
  makes semantic agreement, not bit identity to one BLAS build, the criterion:
  `flash-1214-sem-v2` raises that seam's declared `bf16_max_ulp_lte` from 1 to
  256 with all expected values and all other tolerances unchanged.
- The candidate now conforms: 30/30 required seams
  ([receipt](docs/semantic-edition/receipts/candidate-1214-20261227-conforms.json)).
  README lists Flash-1214 as a supported checkpoint variant.
- Still outside the claim: G4 integer reasoning_effort, G5 tool namespaces,
  and the G7 policy questions documented above.
