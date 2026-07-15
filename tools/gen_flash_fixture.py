"""Q/K/V + reference flash-attention output, token-major [rows, heads, head_dim].

Reference O = softmax(scale * Q@K^T + causal/window mask) @ V, computed in f32.
The flash kernel runs the same math with bf16 wmma for both matmuls, so it is
compared at the frontier bf16 tolerance (rtol 5e-3 / atol 5e-2), like the other
bf16 attention kernels.
"""
import pathlib
import numpy as np

ROWS, HEADS, HEAD_DIM = 256, 4, 128
WINDOW = 96                     # sliding window (< ROWS so both mask paths exercise)
SCALE = 1.0 / np.sqrt(HEAD_DIM)
rng = np.random.default_rng(20260715)
out = pathlib.Path("tests/golden"); out.mkdir(parents=True, exist_ok=True)

Q = rng.standard_normal((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
K = rng.standard_normal((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
V = rng.standard_normal((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
for name, a in (("Q", Q), ("K", K), ("V", V)):
    (out / f"flash_{name}.bin").write_bytes(a.tobytes())

O = np.zeros((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
i_idx = np.arange(ROWS)[:, None]
j_idx = np.arange(ROWS)[None, :]
mask = (j_idx <= i_idx) & (i_idx - j_idx < WINDOW)     # causal + left window
for h in range(HEADS):
    s = SCALE * (Q[:, h, :] @ K[:, h, :].T)            # [rows, rows]
    s = np.where(mask, s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=1, keepdims=True)
    O[:, h, :] = (p @ V[:, h, :]).astype(np.float32)
(out / "flash_ref.bin").write_bytes(O.tobytes())
print(f"flash fixture: rows={ROWS} heads={HEADS} head_dim={HEAD_DIM} window={WINDOW}")
print(f"scale 1/sqrt({HEAD_DIM}) -> 0x{np.float32(SCALE).view(np.uint32):08X}")
