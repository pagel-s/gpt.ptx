from pathlib import Path

import numpy as np


ROOT = Path("tests/transformer_block_training")


def read(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def check(name, threshold):
    ref = read(f"{name}_updated_ref.bin")
    got = read(f"{name}_updated_gpu.bin")
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= threshold else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={threshold:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    for name in [
        "ln1_w",
        "ln1_b",
        "qkv_w",
        "qkv_b",
        "proj_w",
        "proj_b",
        "ln2_w",
        "ln2_b",
        "fc_w",
        "fc_b",
        "mlp_w",
        "mlp_b",
        "head_w",
        "head_b",
    ]:
        check(name, 4e-3)

    before, after = read("loss_ref.bin")
    status = "PASS" if after < before else "FAIL"
    print(f"loss_decrease: {status} before={before:.6f} after={after:.6f}")
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
