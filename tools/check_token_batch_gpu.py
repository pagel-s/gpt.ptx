from pathlib import Path

import numpy as np


ROOT = Path("tests/token_batches")
STEPS = 3


def read_i32(name):
    return np.fromfile(ROOT / name, dtype=np.int32)


def check(name):
    ref = read_i32(f"{name}_ref.bin")
    got = read_i32(f"{name}_gpu.bin")
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    if not np.array_equal(ref, got):
        mismatch = int(np.nonzero(ref != got)[0][0])
        raise SystemExit(
            f"{name}: mismatch at {mismatch}: ref={ref[mismatch]} got={got[mismatch]}"
        )
    print(f"{name}: PASS count={ref.size}")


def main():
    check("tokens")
    check("targets")
    for step in range(STEPS):
        check(f"tokens_step{step}")
        check(f"targets_step{step}")


if __name__ == "__main__":
    main()
