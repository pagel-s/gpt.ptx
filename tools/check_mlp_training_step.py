import sys
from pathlib import Path

import numpy as np


ROOT = Path("tests/mlp_training")


def gelu(x):
    return np.float32(0.5) * x * (
        np.float32(1.0)
        + np.tanh(
            np.float32(np.sqrt(2.0 / np.pi))
            * (x + np.float32(0.044715) * x * x * x)
        ).astype(np.float32)
    )


def loss(x, w1, b1, w2, b2, targets):
    z1 = x @ w1 + b1.reshape(1, -1)
    a1 = gelu(z1)
    logits = a1 @ w2 + b2.reshape(1, -1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted, dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    return float(-np.log(probs[np.arange(targets.shape[0]), targets]).mean())


def diff(name, ref_name, gpu_name, threshold):
    ref = np.fromfile(ROOT / ref_name, dtype=np.float32)
    gpu = np.fromfile(ROOT / gpu_name, dtype=np.float32)
    if ref.shape != gpu.shape:
        print(f"{name}: FAIL shape {ref.shape} vs {gpu.shape}")
        return False
    max_abs = float(np.max(np.abs(ref - gpu)))
    status = "PASS" if max_abs <= threshold else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={threshold:.6e}")
    return status == "PASS"


def main():
    ok = True
    ok = diff("w1", "w1_updated_ref.bin", "w1_updated_gpu.bin", 2e-3) and ok
    ok = diff("b1", "b1_updated_ref.bin", "b1_updated_gpu.bin", 2e-3) and ok
    ok = diff("w2", "w2_updated_ref.bin", "w2_updated_gpu.bin", 2e-4) and ok
    ok = diff("b2", "b2_updated_ref.bin", "b2_updated_gpu.bin", 2e-4) and ok

    x = np.fromfile(ROOT / "x.bin", dtype=np.float32).reshape(3, 4)
    w1 = np.fromfile(ROOT / "w1.bin", dtype=np.float32).reshape(4, 5)
    b1 = np.fromfile(ROOT / "b1.bin", dtype=np.float32)
    w2 = np.fromfile(ROOT / "w2.bin", dtype=np.float32).reshape(5, 6)
    b2 = np.fromfile(ROOT / "b2.bin", dtype=np.float32)
    targets = np.fromfile(ROOT / "targets.bin", dtype=np.int32)

    w1_gpu = np.fromfile(ROOT / "w1_updated_gpu.bin", dtype=np.float32).reshape(4, 5)
    b1_gpu = np.fromfile(ROOT / "b1_updated_gpu.bin", dtype=np.float32)
    w2_gpu = np.fromfile(ROOT / "w2_updated_gpu.bin", dtype=np.float32).reshape(5, 6)
    b2_gpu = np.fromfile(ROOT / "b2_updated_gpu.bin", dtype=np.float32)

    before = loss(x, w1, b1, w2, b2, targets)
    after = loss(x, w1_gpu, b1_gpu, w2_gpu, b2_gpu, targets)
    status = "PASS" if after < before else "FAIL"
    print(f"loss_decrease: {status} before={before:.6f} after={after:.6f}")
    ok = ok and after < before
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
