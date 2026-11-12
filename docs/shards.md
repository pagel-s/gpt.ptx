# Token shards

The training runtime's `D24DLMF2` dataloader reads each microbatch and next-token
target from the concatenation of flat little-endian int32 shards. Reads begin at
`(step_cursor + plan_row_offset) % stream_length`, cross shard boundaries and
wrap across the stream.

`asm/token_shards.inc` supplies the syscall reader. It keeps shard descriptors
open, bounds each contiguous read to 1 MiB, completes short reads and retries
interrupted syscalls. Shards must be nonempty, contain complete int32 values
and use token IDs in `0..vocab-1`. The manifest vocabulary must match the model.

## Manifest

The V2 manifest is exactly 4144 bytes:

| Field | Size |
|---|---:|
| `D24DLMF2` magic | 8 bytes |
| `vocab`, `window`, `stride`, `initial_cursor`, `shard_count` | Five int64 values |
| Shard paths | Sixteen 256-byte NUL-padded slots |

There are 1–16 shards. `window` records metadata; the model's microbatch plan
determines how many tokens are read.

## Cursor commits

Intermediate optimizer steps advance the in-memory cursor by `stride`. After
both final optimizer checkpoints close successfully, the runtime writes a
temporary cursor record and atomically renames it over the previous record.
The saved `cursor_used` describes the final step; `cursor_next` is the initial
cursor plus `K * stride`, modulo stream length. A failed step leaves the saved
cursor at its previous commit. Shared optimizer checkpoint file writes can be
partial; promotion validates completion receipts and file extents.

The last successfully published full training bundle is authoritative for
`--resume` across processes. It restores parameters, optimizer state, schedule
position and the next data cursor after validating its recorded model, schedule
and corpus identity. Resume that complete bundle after a failed invocation;
the standalone cursor record does not establish that partial shared checkpoint
images form a complete training state. See [state and recovery](workflow.md#state-and-recovery).

## Verification

Exercise the same assembly reader used by training:

```bash
bash build/build_test_token_shards.sh
```

The tests cover cross-shard reads, row offsets, repeated wraps, reads larger than
the per-call bound, overflow-safe cursor arithmetic, invalid IDs and malformed
files. GPU workflow tests verify optimizer callback integration.
