"""Verify the tensor-core (wmma) bf16 matmul output against the fp32 reference."""

from pathlib import Path

import numpy as np

ROOT = Path("tests/golden")


def main() -> None:
    m, k, n = (int(x) for x in (ROOT / "mma_dims.txt").read_text().split())
    ref = np.fromfile(ROOT / "mma_ref.bin", dtype=np.float32).reshape(m, n)
    scale = max(1.0, float(np.abs(ref).max()))
    # both wmma kernels accumulate in fp32 but in a hardware-defined order, so
    # allow a small tolerance versus numpy's fp32 sum
    for name, out in (("wmma", "mma_gpu.bin"), ("wmma_strip", "mma_strip_gpu.bin")):
        gpu = np.fromfile(ROOT / out, dtype=np.float32).reshape(m, n)
        if not np.isfinite(gpu).all():
            raise SystemExit(f"{name} matmul produced non-finite values")
        diff = float(np.max(np.abs(gpu - ref)))
        if diff > 5e-3 * scale:
            idx = np.unravel_index(int(np.argmax(np.abs(gpu - ref))), (m, n))
            raise SystemExit(
                f"{name} matmul mismatch: max_abs_diff={diff} scale={scale} "
                f"at {idx} gpu={gpu[idx]} ref={ref[idx]}"
            )
        print(f"{name} matmul verified: M={m} K={k} N={n} max_abs_diff={diff:.3e} scale={scale:.3f}")


if __name__ == "__main__":
    main()
