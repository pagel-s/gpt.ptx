# Python Runtime Migration Plan

This plan tracks the Python-backed pieces that still sit on the runtime side of
the local nanochat path and should move into x86-64 assembly plus PTX.

The scope here is the local 4080-compatible nanochat-style path. It explicitly
does not cover scaling the model back up toward the leaderboard configuration.

## Rule

Python may remain for:

- offline manifest generation;
- offline dataset/token file preparation;
- reference/golden checkers;
- debug/status/reporting CLIs;
- one-time fixture generation for tests.

Python should not remain in the production runtime path for:

- per-step dataloader advancement;
- checkpoint/frontier promotion;
- generation-token loops;
- sampling/token selection;
- runtime table rewriting;
- bounded seed materialization that substitutes for a real model operation.

## Current Python-backed runtime responsibilities

### 1. Frontier post-step apply

Status: done (2026-07-02).

- `tests/test_d24_frontier_promotion.asm` (built by
  `build/build_d24_frontier_promotion.sh`, prefix-independent) reads the Muon
  and AdamW optimizer checkpoints plus plan tables and writes the next
  suffixed frontier source, the next frontier stream manifest, and the
  bounded AdamW runtime seed files. Paths arrive through
  `d24_frontier_promotion_manifest.bin` written by
  `tools/gen_d24_frontier_promotion_manifest.py`;
  `tools/check_nanochat_frontier_step.py` verifies the promoted artifacts and
  writes the report but creates no state. Output is byte-identical to the
  retired Python apply path.

Current file (retired from the runtime path, kept for reference):

- `tools/apply_nanochat_frontier_step.py`

Current behavior:

- reads Muon and AdamW optimizer checkpoints;
- creates the next suffixed frontier parameter source;
- writes the next frontier stream manifest;
- writes bounded AdamW runtime seed files for WTE, LM-head, scalar rows, and
  per-layer value-stream slices.

Why it should move:

- this is checkpoint/runtime state transition, not offline fixture generation;
- the train loop depends on it every step;
- it creates extra suffixed files to bridge around runtime ABI gaps.

Target behavior:

- assembly consumes optimizer checkpoints directly, or an assembly/PTX
  checkpoint-promotion executable writes the next frontier source;
- carried runtime seeds are replaced by direct checkpoint-backed runtime reads
  where practical;
- Python checker verifies the promoted source but does not create it.

Success gate:

```bash
./.venv/bin/python tools/asm_tiny_cli.py nanochat-train-loop \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --steps 2 \
  --adamw-check \
  --train-token-file examples/nanochat_local_train_gpt2_tokens.txt \
  --train-token-window-stride 8 \
  --train-token-window-size 32 \
  --dataloader-state-file tests/benchmark_schedule/nanochat_4080_local_gpt2_ctx8_train_state.txt \
  --tokenizer gpt2
```

This must complete without calling `tools/apply_nanochat_frontier_step.py`.

## 2. Dataloader and microbatch token rotation

Status: done (2026-07-03).

- The CLI writes the token stream once as a binary i32 shard
  (`{prefix}_train_token_shard_i32.bin`) plus a dataloader manifest
  (`{prefix}_dataloader_manifest.bin`, written by
  `tools/gen_d24_dataloader_manifest.py`: vocab, window, stride, initial
  cursor, shard path).
- `tests/test_d24_runtime_plan_skeleton.asm` materializes the microbatch
  slice itself (procedural corpus with the shard window overlaid at the
  runtime-owned cursor, wrap-around semantics) and commits the advanced
  cursor to `{prefix}_dataloader_cursor_i64.bin` only after a successful
  step. `D24_MICROBATCH_PROMPT_TOKENS` is no longer set on the windowed
  train path; prompt/infer invocations keep the legacy corpus path.
- `tools/check_d24_runtime_plan_skeleton.py` recomputes the expected token
  window from the shard plus the committed cursor and verifies the cursor
  advance.

Current files:

- `tools/asm_tiny_cli.py`
- `tools/gen_d24_microbatch_materialization.py`
- `build/build_test_d24_runtime_plan_skeleton.sh`

Current behavior:

- Python parses text/token rows;
- Python tracks persistent token offset in a key/value state file;
- Python injects prompt/train tokens through environment variables;
- the build/runtime harness rematerializes bounded microbatch corpus files.

Why it should move:

- per-step token offset advancement is part of training runtime behavior;
- repeated Python materialization makes the runtime depend on host-side control;
- production training should consume token shards through a stable binary ABI.

Target behavior:

- offline Python may tokenize text into binary token shards;
- assembly reads a dataloader manifest: shard path, token count, split offsets,
  current cursor, batch/window size, stride;
- assembly materializes token/target rows for the current step;
- assembly updates the cursor state atomically after a successful step.

Success gate:

```bash
./.venv/bin/python tools/asm_tiny_cli.py nanochat-train-loop \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --steps 3 \
  --adamw-check \
  --train-token-file examples/nanochat_local_train_gpt2_tokens.txt \
  --train-token-window-stride 8 \
  --train-token-window-size 32 \
  --tokenizer gpt2
```

The runtime must advance training windows without Python rewriting the
microbatch corpus between steps. Python may still verify the emitted token
checksums.

## 3. Autoregressive generation loop

Status: done (2026-07-03), with a named ceiling.

- `nanochat-generate --kv-cache` runs the whole multi-token loop inside one
  assembly/PTX process invocation: the runtime reads
  `{prefix}_generation_manifest.bin` (written by
  `tools/gen_d24_generation_manifest.py`), selects each token in-runtime,
  slides the bounded window, and replays microbatch → embedding → frontier
  forward → LM head without re-launching or rebuilding. Generated IDs land in
  `{prefix}_generated_tokens_i64.bin`, per-step final-row logits in
  `{prefix}_generation_logits_f32.bin`, verified by
  `tools/check_nanochat_generation.py`.
- Ceiling: each step replays the bounded-window forward (for the bounded
  window this is mathematically the prefill+decode result, and the per-layer
  KV sidecar caches are rebuilt and decoded every pass); incremental
  single-token KV decode becomes worthwhile once a long-context profile
  exists. Replayed forwards were verified bitwise-identical to standalone
  single-pass inference.

Current file:

- `tools/asm_tiny_cli.py`

Current behavior:

- `nanochat-generate` appends generated tokens in Python;
- each token launches a bounded assembly/PTX forward pass;
- `reuse_build` avoids rebuilding but does not preserve CUDA state;
- logits are read back to Python each token.

Why it should move:

- token-by-token control is inference runtime behavior;
- relaunching the bounded forward pass prevents persistent KV-cache use;
- it is not representative of the eventual prompt/inference path.

Target behavior:

- add a sibling assembly/PTX generation executable or a decode mode in the
  runtime;
- prefill prompt tokens once;
- allocate per-layer K/V cache buffers once;
- loop over generated tokens inside the assembly runtime;
- emit generated token IDs and optional logits/debug summaries.

Success gate:

```bash
./.venv/bin/python tools/asm_tiny_cli.py nanochat-generate \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --frontier-source-suffix statereg2 \
  --tokenizer gpt2 \
  --prompt ok \
  --max-new-tokens 4 \
  --kv-cache
```

The command may be wrapped by Python, but the multi-token loop must run inside
one assembly/PTX executable invocation.

## 4. Sampling and token selection

Status: greedy done (2026-07-03); stochastic sampling still Python-side.

- Greedy argmax over the real (unpadded) vocab runs inside the runtime
  (`generation_step` in `tests/test_d24_runtime_plan_skeleton.asm`); the
  generated token IDs are produced by the executable and only verified by
  Python. `--kv-cache --top-k 1` passes with runtime-selected IDs.
- Stochastic sampling now also runs in the runtime (2026-07-03):
  `--kv-cache --sample --top-k K --temperature T --seed S` selects tokens via
  top-k + softmax + xorshift64* inside `generation_step`
  (deterministic per seed; checker verifies top-k membership). The legacy
  Python sampling path remains only for non-`--kv-cache` invocations.

Current file:

- `tools/asm_tiny_cli.py`

Current behavior:

- Python reads logits;
- Python applies greedy, top-k, temperature, and sampling;
- Python appends selected tokens.

Why it should move:

- generation cannot be fully runtime-owned while Python chooses every next
  token;
- top-k/greedy selection is small compared to the rest of inference and is
  practical to implement as a PTX/assembly utility.

Target behavior:

- greedy argmax in PTX first;
- bounded top-k in PTX or assembly second;
- optional random sampling after deterministic generation is stable.

Success gate:

```bash
./.venv/bin/python tools/asm_tiny_cli.py nanochat-generate \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --frontier-source-suffix statereg2 \
  --tokenizer gpt2 \
  --prompt ok \
  --max-new-tokens 4 \
  --top-k 1 \
  --kv-cache
```

The generated token IDs must be produced by the assembly/PTX executable, not by
Python post-processing logits.

## 5. Runtime table rewriting and suffixed incbin materialization

Status: done (2026-07-02).

- `tests/test_d24_runtime_plan_skeleton.asm` builds once per benchmark prefix
  (`-DBENCHMARK_PREFIX` + `%strcat` incbin paths) and reads
  `{prefix}_runtime_manifest.bin` at startup (written by
  `tools/gen_d24_runtime_manifest.py`) to select suffixed frontier
  stream/source and carried seed state at runtime; no per-suffix asm
  materialization or rebuild remains.
- `tests/test_d24_adamw_optimizer.asm` selects the optimizer schedule step at
  runtime from the full schedule table via `d24_adamw_step_i64.bin`; the
  per-step sliced schedule files are gone.

Current files:

- `build/build_test_d24_runtime_plan_skeleton.sh`
- `build/build_test_d24_adamw_optimizer.sh`

Current behavior:

- embedded Python rewrites or materializes suffixed runtime artifacts;
- per-layer value-stream seed tables are generated into temporary assembly
  sources;
- schedule-step rows are sliced into step-specific files.

Why it should move:

- runtime behavior should be selected by binary manifests and arguments, not by
  source rewriting;
- rebuilding assembly to change runtime state blocks persistent sessions;
- suffixed incbins hide which state is truly dynamic.

Target behavior:

- assembly receives paths/suffix metadata through a stable manifest;
- dynamic state lives in binary tables loaded at runtime;
- schedule row selection happens in assembly from the full schedule table;
- no rebuild is needed to switch frontier suffixes or optimizer steps.

Success gate:

```bash
D24_RUNTIME_PLAN_REUSE_BUILD=1 \
./.venv/bin/python tools/asm_tiny_cli.py nanochat-infer \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --frontier-source-suffix statereg2 \
  --tokenizer gpt2 \
  --prompt ok
```

Switching suffixes or steps must not require rewriting assembly sources.

## 6. Full value-embedding lookup

Status: done (2026-07-03), host-gather variant.

- With a frontier suffix and a live AdamW checkpoint, the runtime performs
  the real token-indexed value-embedding lookup: runtime-manifest entries 7/8
  name the checkpoint parameter image and a per-layer lookup plan
  (`{prefix}_value_embed_lookup_i64.bin`, derived from the AdamW plan), and
  `gather_value_embedding_rows` reads each bounded-window token's table row
  per layer before every forward pass (including generation replays),
  repointing the value-stream seed table at the gathered rows.
- The promotion no longer writes `*_value_stream_seed_layer*_<suffix>_f32.bin`
  or the suffixed layer3 seed; the checker gathers its expectations from the
  checkpoint tables using the runtime-emitted bounded window
  (`d24_bounded_window_tokens_i32.bin`).
- ponytail: the gather is host-side pread + htod (24KB per layer per pass);
  a device-side PTX lookup kernel becomes worthwhile once the tables are
  GPU-resident. Note the table read reflects the live checkpoint, so re-running
  an old suffix after further training uses the newer AdamW-owned tables.

Current files:

- `tests/test_d24_runtime_plan_skeleton.asm`
- `tools/apply_nanochat_frontier_step.py`
- `tools/check_d24_runtime_plan_skeleton.py`

Current behavior:

- runtime consumes bounded per-layer value-stream seed slices;
- carried seed files are extracted from AdamW value-embedding checkpoint rows;
- this preserves chained behavior locally but does not perform full table lookup.

Why it should move:

- value embedding is a model operation;
- bounded seed slices are an ABI bridge, not the final runtime behavior;
- production training/inference needs token-indexed lookup from the real table.

Target behavior:

- PTX lookup kernel reads token IDs and value-embedding table rows;
- output feeds the existing value-stream/value-residual path;
- per-layer table pointer comes from the layer plan/frontier stream;
- carried seed files are removed.

Success gate:

```bash
BENCHMARK_PREFIX=nanochat_4080_local_gpt2_ctx8 \
bash build/build_test_d24_runtime_plan_skeleton.sh
```

The checked runtime must pass without any
`*_value_stream_seed_layer*_<suffix>_f32.bin` inputs.

## 7. Persistent checkpoint/state files

Status: done (2026-07-03).

- The assembly promotion executable commits
  `{prefix}_train_state_i64.bin` (magic `D24TRNST`: version, completed step,
  next step, dataloader cursor, stream length, frontier suffix) as the last
  action of a successful step; the step/suffix arrive through the promotion
  manifest header and the cursor is folded in from the runtime-committed
  cursor file. `tools/check_nanochat_train_state.py` verifies and prints the
  record but authors nothing.
- The CLI's `--dataloader-state-file` text file remains as a legacy
  convenience view; the binary record is the runtime-owned commit marker.

Current file:

- `tools/asm_tiny_cli.py`

Current behavior:

- Python writes the dataloader state file;
- Python records `frontier_suffix`, `next_step`, and `token_offset`;
- the next invocation interprets this state and chooses runtime inputs.

Why it should move:

- step state is part of training runtime control;
- Python-controlled state can diverge from checkpoint artifacts;
- a failed step needs runtime-owned commit semantics.

Target behavior:

- assembly writes a compact binary training-state record after successful step
  completion;
- state records include step, optimizer step, dataloader cursor, active
  checkpoint/frontier generation, and validation counters;
- Python status commands may read and print the state but not author it.

Success gate:

```bash
./.venv/bin/python tools/asm_tiny_cli.py nanochat-train-loop \
  --benchmark-prefix nanochat_4080_local_gpt2_ctx8 \
  --steps 2 \
  --adamw-check \
  --tokenizer gpt2
```

The final state must be emitted by assembly and verified by a Python checker.

## Suggested migration order

1. Move runtime table selection out of source rewriting.
   - This reduces friction for all later work.
   - Verification: suffix/step changes reuse one built executable.

2. Move frontier post-step apply.
   - This removes the largest Python-owned training state transition.
   - Verification: two-step train loop without `apply_nanochat_frontier_step.py`.

3. Move dataloader cursor and microbatch materialization.
   - This makes repeated training less dependent on Python.
   - Verification: multi-step token windows advance inside assembly.

4. Add persistent KV generation executable.
   - Start with greedy argmax only.
   - Verification: one prompt, four generated tokens, one process invocation.

5. Move top-k and sampling.
   - Do deterministic greedy first; add stochastic sampling only after the
     persistent decode path is stable.

6. Replace bounded value-stream seed files with real value-embedding lookup.
   - This removes the largest remaining bounded model-operation bridge.

7. Move training-state commits into assembly.
   - This should be last, after the state shape is stable.

## Non-goals for this plan

- scaling from local 4080 profile to full leaderboard profile;
- multi-GPU orchestration;
- replacing Python reference checkers;
- removing Python from offline manifest generation;
- removing Python from documentation/status/debug tooling.

## Completion definition

For the local path, this migration is complete when:

- `nanochat-train-loop` can run multiple bounded steps without Python creating
  per-step runtime state artifacts;
- `nanochat-generate --kv-cache` generates multiple tokens in one assembly/PTX
  process invocation;
- Python may launch commands and verify outputs, but does not decide runtime
  data, checkpoint, token, or generation state transitions.

Status: complete for the local path (2026-07-03). All seven items are done
(item 4's stochastic sampling intentionally remains Python-side per the
migration order; greedy runtime selection covers both success gates). Python
now only writes launch manifests, tokenizes offline, and verifies runtime
outputs.
