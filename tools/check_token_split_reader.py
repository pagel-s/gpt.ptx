from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import split_meta


ROOT = Path("tests/token_splits")


def read_i32(name):
    return np.fromfile(ROOT / name, dtype=np.int32)


def check_exact(name):
    ref = read_i32(f"{name}_ref.bin")
    got = read_i32(f"{name}_out.bin")
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    if not np.array_equal(ref, got):
        mismatch = int(np.nonzero(ref != got)[0][0])
        raise SystemExit(
            f"{name}: mismatch at {mismatch}: ref={ref[mismatch]} got={got[mismatch]}"
        )
    print(f"{name}: PASS count={ref.size}")


def main():
    meta = read_i32("split_meta_i32.bin")
    if not np.array_equal(meta, split_meta()):
        raise SystemExit(f"split metadata mismatch: got={meta.tolist()}")

    check_exact("train_shard")
    check_exact("val_shard")
    check_exact("train_tokens")
    check_exact("train_targets")
    check_exact("val_tokens")
    check_exact("val_targets")


if __name__ == "__main__":
    main()
