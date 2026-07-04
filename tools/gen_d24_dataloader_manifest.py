"""Write (or remove) the runtime dataloader manifest.

When D24_DATALOADER_SHARD (single path) or D24_DATALOADER_SHARDS (comma-
separated list) names binary i32 token shards, this writes
{prefix}_dataloader_manifest.bin so the runtime plan skeleton owns train
dataloading: it synthesizes the microbatch slice, overlays the shard window at
the runtime-owned cursor, and commits the advanced cursor to
{prefix}_dataloader_cursor_i64.bin after a successful step. The cursor is a
global position over the concatenation of all shards, so windows straddle
shard boundaries and wrap at the total token count. Without the env var the
manifest (and any stale cursor) is removed so prompt/infer invocations keep
the legacy corpus path.

Manifest layout: magic b"D24DLMF2", then vocab_size, window_size, stride,
init_cursor, shard_count as little-endian qwords, then shard_count 256-byte
NUL-padded shard paths.
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from gen_benchmark_schedule import I64_FIELDS

ROOT = Path("tests/benchmark_schedule")
MAGIC = b"D24DLMF2"
PATH_BYTES = 256
MAX_SHARDS = 16


def main() -> None:
    prefix = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
    manifest = ROOT / f"{prefix}_dataloader_manifest.bin"
    cursor = ROOT / f"{prefix}_dataloader_cursor_i64.bin"
    shards_env = os.environ.get("D24_DATALOADER_SHARDS", "").strip()
    single = os.environ.get("D24_DATALOADER_SHARD", "").strip()
    shards = [s for s in shards_env.split(",") if s] if shards_env else (
        [single] if single else []
    )
    if not shards:
        manifest.unlink(missing_ok=True)
        cursor.unlink(missing_ok=True)
        print(f"dataloader_manifest=removed prefix={prefix}")
        return
    if len(shards) > MAX_SHARDS:
        raise SystemExit(f"too many dataloader shards: {len(shards)} > {MAX_SHARDS}")

    total_tokens = 0
    for shard in shards:
        p = Path(shard)
        if not p.exists() or p.stat().st_size < 4 or p.stat().st_size % 4:
            raise SystemExit(f"invalid dataloader token shard: {shard}")
        total_tokens += p.stat().st_size // 4
    window = int(os.environ.get("D24_DATALOADER_WINDOW", "0"))
    stride = int(os.environ.get("D24_DATALOADER_STRIDE", "0"))
    init_cursor = int(os.environ.get("D24_DATALOADER_INIT_CURSOR", "0"))
    if window <= 0 or stride <= 0 or init_cursor < 0:
        raise SystemExit(
            f"invalid dataloader config: window={window} stride={stride} init_cursor={init_cursor}"
        )
    if window > total_tokens:
        raise SystemExit(
            f"dataloader window {window} exceeds total shard tokens {total_tokens}"
        )
    schedule = np.fromfile(ROOT / f"{prefix}_schedule_i64.bin", dtype=np.int64)
    vocab_size = int(schedule[I64_FIELDS.index("vocab_size")])

    blob = MAGIC + struct.pack(
        "<qqqqq", vocab_size, window, stride, init_cursor, len(shards)
    )
    # the runtime reads a fixed-size manifest (MAX_SHARDS path slots); pad the
    # unused slots with NUL so the on-disk size matches its read buffer
    for i in range(MAX_SHARDS):
        raw = shards[i].encode("utf-8") if i < len(shards) else b""
        if len(raw) >= PATH_BYTES:
            raise SystemExit(f"dataloader shard path too long: {shards[i]}")
        blob += raw.ljust(PATH_BYTES, b"\0")
    manifest.write_bytes(blob)
    if os.environ.get("D24_DATALOADER_RESET", "0") == "1":
        cursor.unlink(missing_ok=True)
    print(
        f"dataloader_manifest={manifest} shards={len(shards)} "
        f"total_tokens={total_tokens} vocab={vocab_size} "
        f"window={window} stride={stride} init_cursor={init_cursor} "
        f"reset={os.environ.get('D24_DATALOADER_RESET', '0')}"
    )


if __name__ == "__main__":
    main()
