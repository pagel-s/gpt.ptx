"""Fixture for matmul_transb_tiled64: C[M,N] = A[M,K] @ B[N,K]^T.

M, K, N are all off the 16/64 tile boundaries, and K = 4*16 + 6 leaves a short
final k chunk, so every guard in the kernel runs.
"""

import os

import numpy as np

M, K, N = 37, 70, 45

os.makedirs("tests/golden", exist_ok=True)
rng = np.random.default_rng(20260709)

a = rng.standard_normal((M, K)).astype(np.float32)
b = rng.standard_normal((N, K)).astype(np.float32)
a.tofile("tests/golden/mtb64_A.bin")
b.tofile("tests/golden/mtb64_B.bin")
(a @ b.T).astype(np.float32).tofile("tests/golden/mtb64_ref.bin")

print(f"matmul_transb_tiled64 fixture: M={M} K={K} N={N}")
