"""Verify the tensor-core (wmma) bf16 matmul output against the fp32 reference."""

from pathlib import Path

import numpy as np

ROOT = Path("tests/golden")


def main() -> None:
    m, k, n = (int(x) for x in (ROOT / "mma_dims.txt").read_text().split())
    ref = np.fromfile(ROOT / "mma_ref.bin", dtype=np.float32).reshape(m, n)
    gpu = np.fromfile(ROOT / "mma_gpu.bin", dtype=np.float32).reshape(m, n)
    # tensor cores accumulate in fp32 but in a hardware-defined order, so allow
    # a small tolerance versus numpy's fp32 sum
    diff = float(np.max(np.abs(gpu - ref)))
    scale = max(1.0, float(np.abs(ref).max()))
    if not np.isfinite(gpu).all():
        raise SystemExit("wmma matmul produced non-finite values")
    if diff > 5e-3 * scale:
        idx = np.unravel_index(int(np.argmax(np.abs(gpu - ref))), (m, n))
        raise SystemExit(
            f"wmma matmul mismatch: max_abs_diff={diff} scale={scale} "
            f"at {idx} gpu={gpu[idx]} ref={ref[idx]}"
        )
    print(f"wmma matmul verified: M={m} K={k} N={n} max_abs_diff={diff:.3e} scale={scale:.3f}")


if __name__ == "__main__":
    main()
