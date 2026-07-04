"""Verify (and print) the runtime-committed training-state record.

The assembly promotion executable writes {prefix}_train_state_i64.bin after a
successful step; this checker validates it against the expected step/suffix
and the runtime dataloader cursor, and prints it. It creates no state.
"""

import argparse
import struct
from pathlib import Path

ROOT = Path("tests/benchmark_schedule")
SUFFIX_BYTES = 64


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--suffix", required=True)
    args = parser.parse_args()
    prefix = args.benchmark_prefix

    path = ROOT / f"{prefix}_train_state_i64.bin"
    data = path.read_bytes()
    if len(data) != 48 + SUFFIX_BYTES or data[:8] != b"D24TRNST":
        raise SystemExit(f"invalid training-state record: {path}")
    version, step_completed, next_step, cursor_next, stream_len = struct.unpack(
        "<qqqqq", data[8:48]
    )
    suffix = data[48:].split(b"\0", 1)[0].decode("utf-8")
    if version != 1:
        raise SystemExit(f"unexpected training-state version: {version}")
    if step_completed != args.step or next_step != args.step + 1:
        raise SystemExit(
            f"training-state step mismatch: completed={step_completed} "
            f"next={next_step} expected={args.step}"
        )
    if suffix != args.suffix:
        raise SystemExit(f"training-state suffix mismatch: {suffix!r} != {args.suffix!r}")
    cursor_path = ROOT / f"{prefix}_dataloader_cursor_i64.bin"
    if cursor_path.exists():
        cursor_blob = cursor_path.read_bytes()
        if len(cursor_blob) != 40 or cursor_blob[:8] != b"D24DLCUR":
            raise SystemExit(f"invalid dataloader cursor file: {cursor_path}")
        cursor_next_file, _, _, stream_len_file = struct.unpack("<qqqq", cursor_blob[8:40])
        if cursor_next != cursor_next_file or stream_len != stream_len_file:
            raise SystemExit(
                "training-state cursor mismatch: "
                f"state=({cursor_next},{stream_len}) cursor_file=({cursor_next_file},{stream_len_file})"
            )
    elif cursor_next != -1:
        raise SystemExit(
            f"training-state has cursor {cursor_next} but no dataloader cursor file exists"
        )
    print(
        f"train_state={path} step_completed={step_completed} next_step={next_step} "
        f"frontier_suffix={suffix} cursor_next={cursor_next} stream_len={stream_len}"
    )


if __name__ == "__main__":
    main()
