"""Random f32 operands for the LM-head backward matmul bit-exactness test.

Dims sit off the 16/64 tile boundaries so the staging tails and the bounded
reduction tail are both exercised.
"""
import pathlib
import numpy as np

M, K, N = 37, 45, 70

rng = np.random.default_rng(20260710)
out = pathlib.Path("tests/golden")
out.mkdir(parents=True, exist_ok=True)

# dC[M,N], B[N,K], A[M,K]
(out / "mtbbwd_dC.bin").write_bytes(rng.standard_normal((M, N), dtype=np.float32).tobytes())
(out / "mtbbwd_B.bin").write_bytes(rng.standard_normal((N, K), dtype=np.float32).tobytes())
(out / "mtbbwd_A.bin").write_bytes(rng.standard_normal((M, K), dtype=np.float32).tobytes())

print(f"matmul backward fixture: M={M} K={K} N={N}")
