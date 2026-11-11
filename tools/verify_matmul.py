"""Fixtures and independent checks for tiled matrix multiplication."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path("tests/golden")
FORWARD_SHAPE = (37, 70, 45)
BACKWARD_SHAPE = (37, 45, 70)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    m, k, n = FORWARD_SHAPE
    rng = np.random.default_rng(20260709)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((n, k)).astype(np.float32)
    a.tofile(ROOT / "mtb64_A.bin")
    b.tofile(ROOT / "mtb64_B.bin")
    (a @ b.T).astype(np.float32).tofile(ROOT / "mtb64_ref.bin")

    m, k, n = BACKWARD_SHAPE
    rng = np.random.default_rng(20260710)
    for name, shape in (("dC", (m, n)), ("B", (n, k)), ("A", (m, k))):
        rng.standard_normal(shape, dtype=np.float32).tofile(ROOT / f"mtbbwd_{name}.bin")
    print("Prepared tiled matmul fixtures, including partial tiles and reduction tails.")


def check():
    m, _, n = FORWARD_SHAPE
    arrays = []
    for name in ("naive", "tiled", "ref"):
        path = ROOT / f"mtb64_{name}.bin"
        if path.stat().st_size != m * n * 4:
            raise SystemExit(f"invalid matmul extent: {path}")
        values = np.fromfile(path, dtype=np.float32)
        if not np.isfinite(values).all():
            raise SystemExit(f"nonfinite matmul values: {path}")
        arrays.append(values)
    naive, tiled, reference = arrays
    if naive.tobytes() != tiled.tobytes():
        bad = np.flatnonzero(naive.view(np.uint32) != tiled.view(np.uint32))
        raise SystemExit(f"tiled matmul differs at {bad.size} values, first at {bad[0]}")
    if not np.allclose(naive, reference, rtol=2e-5, atol=2e-5):
        raise SystemExit(f"matmul reference mismatch: max_abs={np.max(np.abs(naive-reference)):g}")
    print("Tiled matmul matches the scalar kernel exactly and the NumPy reference within tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    args = parser.parse_args()
    {"prepare": prepare, "check": check}[args.action]()
