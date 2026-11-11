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
    for name, out in (("wmma", "mma_gpu.bin"), ("wmma_strip", "mma_strip_gpu.bin"), ("wmma_tiled", "mma_tiled_gpu.bin")):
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

    # backward kernels: dA[M,K]=dC@B (backward_a), dB[N,K]=dC^T@A (backward_b)
    for name, out, ref_file, shape in (
        ("wmma_backward_a (dA=dC@B)", "mma_bwd_a_gpu.bin", "mma_bwd_a_ref.bin", (m, k)),
        ("wmma_backward_a_tiled (dA=dC@B)", "mma_bwd_a_tiled_gpu.bin", "mma_bwd_a_ref.bin", (m, k)),
        ("wmma_backward_b (dB=dC^T@A)", "mma_bwd_b_gpu.bin", "mma_bwd_b_ref.bin", (n, k)),
        ("wmma_backward_b_tiled (dB=dC^T@A)", "mma_bwd_b_tiled_gpu.bin", "mma_bwd_b_ref.bin", (n, k)),
    ):
        bref = np.fromfile(ROOT / ref_file, dtype=np.float32).reshape(shape)
        bscale = max(1.0, float(np.abs(bref).max()))
        gpu = np.fromfile(ROOT / out, dtype=np.float32).reshape(shape)
        if not np.isfinite(gpu).all():
            raise SystemExit(f"{name} produced non-finite values")
        diff = float(np.max(np.abs(gpu - bref)))
        if diff > 5e-3 * bscale:
            idx = np.unravel_index(int(np.argmax(np.abs(gpu - bref))), shape)
            raise SystemExit(
                f"{name} mismatch: max_abs_diff={diff} scale={bscale} "
                f"at {idx} gpu={gpu[idx]} ref={bref[idx]}"
            )
        print(f"{name} verified: shape={shape} max_abs_diff={diff:.3e} scale={bscale:.3f}")


if __name__ == "__main__":
    main()
