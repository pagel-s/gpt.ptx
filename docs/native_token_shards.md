# Native token-shard input

The training runtime's `D24DLMF2` dataloader mode reads each complete microbatch
and next-token target directly from the concatenation of flat little-endian
int32 shards. The start is `(step_cursor + plan_row_offset) % stream_length`;
reads cross shard boundaries and wrap across the whole stream. The legacy
generated-corpus fixture path remains available when no dataloader manifest exists.

`asm/token_shards.inc` supplies the shared syscall-only reader. It keeps shard
descriptors open, bounds each contiguous read to 1 MiB, completes short reads,
retries interrupted syscalls, and rejects empty/malformed shards and consumed
token IDs outside `0..vocab-1`. It never folds IDs into the vocabulary. The
manifest vocabulary must match the runtime's model vocabulary.

The V2 manifest is exactly 4144 bytes: `D24DLMF2`, then five little-endian int64
fields (`vocab`, `window`, `stride`, `initial_cursor`, `shard_count`), followed
by sixteen 256-byte NUL-padded path slots. `window` remains diagnostic metadata;
it does not limit the real tokens read into a microbatch. There are 1–16 shards.

In a fused K-step training run, successful intermediate optimizer steps advance
only the in-memory cursor by `stride`. Muon's final checkpoint-close success
calls the runtime completion hook after AdamW has completed its final checkpoint.
Only then is the cursor record written to a temporary file and atomically renamed
over the previous commit. A failed intermediate step does not advance the saved
cursor. The saved record's `cursor_used` describes the last step; `cursor_next`
is the initial cursor plus `K * stride`, modulo the concatenated stream length.
This cursor protocol does not make optimizer checkpoint files transactional.

CPU acceptance, using the same assembly reader as the runtime:

```bash
bash build/build_test_token_shards.sh
```

The tests cover independent cross-shard expectations, row offsets, many wraps,
reads larger than the per-call bound, overflow-safe cursor arithmetic, invalid
IDs and malformed files. GPU training tests separately verify the runtime and
optimizer callback integration.
