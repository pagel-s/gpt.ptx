"""Generate a bf16 matmul fixture for the tensor-core (wmma) kernel test.

Writes A[M,K] and B[N,K] as bf16 (packed uint16) plus an fp32 reference
C[M,N] = bf16(A) @ bf16(B)^T computed with fp32 accumulation, so the kernel
output can be checked against a numerically matched reference.
"""

import struct
from pathlib import Path

import numpy as np

ROOT = Path("tests/golden")
M, K, N = 32, 64, 48  # all multiples of 16, the wmma tile size


def to_bf16(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def pack_bf16(values: np.ndarray) -> np.ndarray:
    return (to_bf16(values).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def main() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((N, K)).astype(np.float32)
    a_bf16, b_bf16 = to_bf16(a), to_bf16(b)
    # fp32 accumulation over the K dimension, matching the tensor core
    c = (a_bf16.astype(np.float32) @ b_bf16.astype(np.float32).T).astype(np.float32)
    pack_bf16(a).tofile(ROOT / "mma_A_bf16.bin")
    pack_bf16(b).tofile(ROOT / "mma_B_bf16.bin")
    c.tofile(ROOT / "mma_ref.bin")
    (ROOT / "mma_dims.txt").write_text(f"{M} {K} {N}\n")

    # backward fixtures: given forward C[M,N]=A@B^T, an upstream grad dC[M,N] and
    # dA[M,K]=dC@B (backward_a), dB[N,K]=dC^T@A (backward_b), fp32-accumulated.
    dc = rng.standard_normal((M, N)).astype(np.float32)
    dc_bf16 = to_bf16(dc)
    da = (dc_bf16.astype(np.float32) @ b_bf16.astype(np.float32)).astype(np.float32)
    db = (dc_bf16.astype(np.float32).T @ a_bf16.astype(np.float32)).astype(np.float32)
    pack_bf16(dc).tofile(ROOT / "mma_dC_bf16.bin")
    da.tofile(ROOT / "mma_bwd_a_ref.bin")
    db.tofile(ROOT / "mma_bwd_b_ref.bin")
    print(
        f"mma fixture: M={M} K={K} N={N} ref_max={float(np.abs(c).max()):.4f} "
        f"dA_max={float(np.abs(da).max()):.4f} dB_max={float(np.abs(db).max()):.4f}"
    )


if __name__ == "__main__":
    main()
