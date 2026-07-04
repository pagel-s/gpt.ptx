"""Write the D24 runtime plan skeleton manifest.

The manifest tells the prebuilt runtime binary which frontier-suffix state to
load at startup, so switching suffixes never rewrites or rebuilds assembly.
Binary layout consumed by tests/test_d24_runtime_plan_skeleton.asm:

  8 bytes  magic b"D24RTMF1"
  8 bytes  little-endian entry count (7 + depth)
  256-byte NUL-padded path entries (empty entry = keep the incbin default):
    0 frontier parameter stream (i64)
    1 frontier parameter source (f32)
    2 carried WTE seed
    3 carried LM-head seed
    4 carried resid-lambda seed
    5 carried x0-lambda seed
    6 layer3 value-stream seed
    7 value-embedding table (AdamW checkpoint parameter image)
    8 value-embedding lookup plan (written here from the AdamW plan)
    9+i per-layer carried value-stream seed for layer i (legacy fallback)

With a suffix and a live AdamW checkpoint, the runtime performs the real
token-indexed value-embedding lookup from the checkpoint tables (entries 7/8)
and no carried per-layer value-stream seed files are listed or required.
"""

import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from gen_benchmark_schedule import D24_ADAMW_PLAN_FIELDS
from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS

MAGIC = b"D24RTMF1"
ENTRY_BYTES = 256
FIXED_ENTRIES = 9
ADAMW_KIND_VALUE_EMBED = 9


def main() -> None:
    prefix = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
    suffix = os.environ.get("D24_FRONTIER_SOURCE_SUFFIX", "").strip()
    root = Path("tests/benchmark_schedule")

    depth = None
    fields = root / f"{prefix}_schedule_fields.txt"
    for line in fields.read_text(encoding="utf-8").splitlines():
        if line.startswith("depth="):
            depth = int(line.split("=", 1)[1])
    if depth is None:
        raise SystemExit(f"missing depth in {fields}")

    entries = [""] * (FIXED_ENTRIES + depth)
    if suffix:
        stream = root / f"{prefix}_frontier_parameter_stream_{suffix}_i64.bin"
        source = root / f"{prefix}_frontier_parameter_source_{suffix}_f32.bin"
        if not stream.exists():
            raise SystemExit(f"missing suffixed frontier stream: {stream}")
        if not source.exists():
            raise SystemExit(f"missing suffixed frontier source: {source}")
        entries[0] = str(stream)
        entries[1] = str(source)

        for slot, stem in enumerate(
            ("wte_seed", "lm_head_seed", "resid_lambda_seed", "x0_lambda_seed", "layer3_value_stream_seed"),
            start=2,
        ):
            carried = root / f"{prefix}_{stem}_{suffix}_f32.bin"
            if carried.exists():
                entries[slot] = str(carried)

        ve_table = root / "d24_adamw_optimizer_checkpoint_f32.bin"
        if ve_table.exists():
            adamw = np.fromfile(
                root / f"{prefix}_adamw_plan_i64.bin", dtype=np.int64
            ).reshape(-1, len(D24_ADAMW_PLAN_FIELDS))
            kind_col = D24_ADAMW_PLAN_FIELDS.index("kind_id")
            layer_col = D24_ADAMW_PLAN_FIELDS.index("layer_idx")
            off_col = D24_ADAMW_PLAN_FIELDS.index("parameter_checkpoint_byte_offset")
            dim0_col = D24_ADAMW_PLAN_FIELDS.index("dim0")
            dim1_col = D24_ADAMW_PLAN_FIELDS.index("dim1")
            layer_forward = np.fromfile(
                root / f"{prefix}_layer_forward_plan_i64.bin", dtype=np.int64
            ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
            fwd_layer_col = LAYER_FORWARD_PLAN_FIELDS.index("layer_idx")
            token_rows_col = LAYER_FORWARD_PLAN_FIELDS.index("token_rows")
            head_count_col = LAYER_FORWARD_PLAN_FIELDS.index("head_count")
            head_dim_col = LAYER_FORWARD_PLAN_FIELDS.index("head_dim")
            fwd_by_layer = {int(r[fwd_layer_col]): r for r in layer_forward}
            lookup_rows = []
            for row in adamw[adamw[:, kind_col] == ADAMW_KIND_VALUE_EMBED]:
                layer_idx = int(row[layer_col])
                byte_offset = int(row[off_col])
                if byte_offset % 4:
                    raise SystemExit(f"unaligned value-embed table offset for layer {layer_idx}")
                fwd = fwd_by_layer[layer_idx]
                stream_values = (
                    int(fwd[token_rows_col]) * int(fwd[head_count_col]) * int(fwd[head_dim_col])
                )
                lookup_rows.append(
                    (layer_idx, byte_offset // 4, int(row[dim0_col]), int(row[dim1_col]), stream_values)
                )
            lookup = root / f"{prefix}_value_embed_lookup_i64.bin"
            lookup.write_bytes(
                b"".join(struct.pack("<qqqqq", *values) for values in sorted(lookup_rows))
            )
            entries[7] = str(ve_table)
            entries[8] = str(lookup)

        per_layer = (
            []
            if entries[7]
            else sorted(root.glob(f"{prefix}_value_stream_seed_layer*_{suffix}_f32.bin"))
        )
        if per_layer:
            layer_forward = np.fromfile(
                root / f"{prefix}_layer_forward_plan_i64.bin", dtype=np.int64
            ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
            layer_col = LAYER_FORWARD_PLAN_FIELDS.index("layer_idx")
            has_ve_col = LAYER_FORWARD_PLAN_FIELDS.index("has_value_embed")
            active_value_layers = {
                int(row[layer_col]) for row in layer_forward if int(row[has_ve_col]) != 0
            }
            found = set()
            for path in per_layer:
                match = re.fullmatch(
                    re.escape(prefix)
                    + r"_value_stream_seed_layer(\d+)_"
                    + re.escape(suffix)
                    + r"_f32\.bin",
                    path.name,
                )
                if match is None:
                    continue
                layer_idx = int(match.group(1))
                if layer_idx not in active_value_layers or layer_idx >= depth:
                    continue
                entries[FIXED_ENTRIES + layer_idx] = str(path)
                found.add(layer_idx)
            missing = sorted(active_value_layers - found)
            if missing:
                raise SystemExit(
                    "missing carried value-stream seed files for value-embedding layers: "
                    + ",".join(str(layer) for layer in missing)
                )

    blob = bytearray(MAGIC)
    blob += len(entries).to_bytes(8, "little")
    for entry in entries:
        raw = entry.encode("utf-8")
        if len(raw) >= ENTRY_BYTES:
            raise SystemExit(f"manifest path too long: {entry}")
        blob += raw.ljust(ENTRY_BYTES, b"\0")
    output = root / f"{prefix}_runtime_manifest.bin"
    output.write_bytes(blob)
    print(f"runtime_manifest={output} suffix={suffix or '<base>'}")


if __name__ == "__main__":
    main()
