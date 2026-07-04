"""Write the frontier promotion manifest for the assembly promotion executable.

The manifest only carries file paths; all promoted state values are read from
plan tables and optimizer checkpoints by tests/test_d24_frontier_promotion.asm.
Binary layout (tests/benchmark_schedule/d24_frontier_promotion_manifest.bin):

  8 bytes  magic b"D24PROM2"
  8 bytes  little-endian entry count (17 + depth)
  8 bytes  completed step number, 64 bytes NUL-padded output suffix
  256-byte NUL-padded path entries:
    0 input frontier parameter source      1 input frontier parameter stream
    2 muon matrix plan                     3 muon optimizer checkpoint
    4 output frontier parameter source     5 output frontier parameter stream
    6 adamw plan (empty = no carried seeds) 7 adamw optimizer checkpoint
    8 layer forward plan                   9 layer3 value residual table
   10 wte seed out                        11 lm-head seed out
   12 resid-lambda seed out               13 x0-lambda seed out
   14 layer3 value-stream seed out        15 training-state record out
   16 dataloader cursor in (optional)     17+i per-layer value-stream seed out
"""

import argparse
import struct
from pathlib import Path

ROOT = Path("tests/benchmark_schedule")
MAGIC = b"D24PROM2"
ENTRY_BYTES = 256
SUFFIX_BYTES = 64
FIXED_ENTRIES = 17


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    parser.add_argument("--suffix", default="step1")
    parser.add_argument("--input-suffix", default="")
    parser.add_argument("--carry-adamw", action="store_true")
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

    prefix = args.benchmark_prefix
    depth = None
    fields = ROOT / f"{prefix}_schedule_fields.txt"
    for line in fields.read_text(encoding="utf-8").splitlines():
        if line.startswith("depth="):
            depth = int(line.split("=", 1)[1])
    if depth is None:
        raise SystemExit(f"missing depth in {fields}")

    if args.input_suffix:
        source = ROOT / f"{prefix}_frontier_parameter_source_{args.input_suffix}_f32.bin"
        stream = ROOT / f"{prefix}_frontier_parameter_stream_{args.input_suffix}_i64.bin"
    else:
        source = ROOT / f"{prefix}_frontier_parameter_source_f32.bin"
        stream = ROOT / f"{prefix}_frontier_parameter_stream_i64.bin"

    entries = [""] * (FIXED_ENTRIES + depth)
    entries[0] = str(source)
    entries[1] = str(stream)
    entries[2] = str(ROOT / f"{prefix}_muon_matrix_plan_i64.bin")
    entries[3] = str(ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin")
    entries[4] = str(ROOT / f"{prefix}_frontier_parameter_source_{args.suffix}_f32.bin")
    entries[5] = str(ROOT / f"{prefix}_frontier_parameter_stream_{args.suffix}_i64.bin")
    entries[15] = str(ROOT / f"{prefix}_train_state_i64.bin")
    entries[16] = str(ROOT / f"{prefix}_dataloader_cursor_i64.bin")
    for slot in range(4):
        if not Path(entries[slot]).exists():
            raise SystemExit(f"missing promotion input artifact: {entries[slot]}")

    if args.carry_adamw:
        entries[6] = str(ROOT / f"{prefix}_adamw_plan_i64.bin")
        entries[7] = str(ROOT / "d24_adamw_optimizer_checkpoint_f32.bin")
        entries[8] = str(ROOT / f"{prefix}_layer_forward_plan_i64.bin")
        for slot in (6, 7, 8):
            if not Path(entries[slot]).exists():
                raise SystemExit(f"missing AdamW carry artifact: {entries[slot]}")
        for slot, stem in enumerate(
            ("wte_seed", "lm_head_seed", "resid_lambda_seed", "x0_lambda_seed"), start=10
        ):
            entries[slot] = str(ROOT / f"{prefix}_{stem}_{args.suffix}_f32.bin")
        # per-layer and layer3 value-stream seed slots stay empty: the runtime
        # performs the real value-embedding lookup from the AdamW checkpoint
        # tables, so no carried bounded slices are produced; stale slices from
        # older promotions of the same suffix are removed
        for stale in ROOT.glob(f"{prefix}_value_stream_seed_layer*_{args.suffix}_f32.bin"):
            stale.unlink()
        (ROOT / f"{prefix}_layer3_value_stream_seed_{args.suffix}_f32.bin").unlink(
            missing_ok=True
        )

    suffix_raw = args.suffix.encode("utf-8")
    if len(suffix_raw) >= SUFFIX_BYTES:
        raise SystemExit(f"promotion suffix too long: {args.suffix}")
    blob = bytearray(MAGIC)
    blob += len(entries).to_bytes(8, "little")
    blob += struct.pack("<q", args.step)
    blob += suffix_raw.ljust(SUFFIX_BYTES, b"\0")
    for entry in entries:
        raw = entry.encode("utf-8")
        if len(raw) >= ENTRY_BYTES:
            raise SystemExit(f"manifest path too long: {entry}")
        blob += raw.ljust(ENTRY_BYTES, b"\0")
    output = ROOT / "d24_frontier_promotion_manifest.bin"
    output.write_bytes(blob)
    print(
        f"promotion_manifest={output} input_suffix={args.input_suffix or '<base>'} "
        f"output_suffix={args.suffix} carry_adamw={'1' if args.carry_adamw else '0'}"
    )


if __name__ == "__main__":
    main()
