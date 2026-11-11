"""Fixture for the tiled attention kernels.

Deliberately awkward dims: rows/head_dim are not multiples of the 32/64 tile
sizes and the window is short, so partial tiles, partial k-chunks, causal-masked
tiles and window-masked tiles are all exercised.
"""

import os

import numpy as np

ROWS = 37
HEADS = 3
HEAD_DIM = 40
WINDOW = 13

os.makedirs("tests/golden", exist_ok=True)
rng = np.random.default_rng(20260709)


def emit(name, arr):
    arr.astype(np.float32).tofile(f"tests/golden/{name}.bin")


i_idx = np.arange(ROWS)[:, None]
j_idx = np.arange(ROWS)[None, :]
masked = (j_idx > i_idx) | ((i_idx - j_idx) > WINDOW)

q = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
k = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
v = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
# probs as softmax leaves them: exactly zero wherever the mask applied
probs = np.where(masked, 0.0, rng.random((HEADS, ROWS, ROWS)))

emit("attn_tiled_Q", q)
emit("attn_tiled_K", k)
emit("attn_tiled_V", v)
emit("attn_tiled_P", probs)

# Reference scores: the exact semantics of attention_scores_f32.
scale = np.float32(1.0 / np.sqrt(HEAD_DIM))
qf = q.astype(np.float32)
kf = k.astype(np.float32)
scores = np.empty((HEADS, ROWS, ROWS), dtype=np.float32)
for h in range(HEADS):
    dot = qf[:, h, :] @ kf[:, h, :].T
    scores[h] = np.where(masked, np.float32(-np.inf), dot * scale)
emit("attn_tiled_scores_ref", scores)

# Reference probs @ V: attention_value_f32 semantics.
pf = probs.astype(np.float32)
vf = v.astype(np.float32)
out = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
for h in range(HEADS):
    out[:, h, :] = pf[h] @ vf[:, h, :]
emit("attn_tiled_value_ref", out)

# Reference dProbs: attention_value_backward_probs_f32 semantics, reusing q as
# the incoming d_out. The tiled kernel stores 0 wherever the mask applies.
dout = q.astype(np.float32)
dprobs = np.empty((HEADS, ROWS, ROWS), dtype=np.float32)
for h in range(HEADS):
    dprobs[h] = dout[:, h, :] @ vf[:, h, :].T
emit("attn_tiled_dprobs_ref", dprobs)
np.save("tests/golden/attn_tiled_mask.npy", masked)

# Backward reductions. `probs` doubles as d_scores: both are exactly 0 outside
# the causal/window band, which is the only property the tiled kernels rely on.
#   dQ[row,h,d] = sum_col W[h][row][col] * K[col,h,d]      (reduce 2nd index)
#   dK[col,h,d] = sum_row W[h][row][col] * Q[row,h,d]      (reduce 1st index)
dq = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
dk = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
dv = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
kf = k.astype(np.float32)
for h in range(HEADS):
    dq[:, h, :] = pf[h] @ kf[:, h, :]
    dk[:, h, :] = pf[h].T @ qf[:, h, :]
    dv[:, h, :] = pf[h].T @ vf[:, h, :]
emit("attn_tiled_dq_ref", dq)
emit("attn_tiled_dk_ref", dk)
emit("attn_tiled_dv_ref", dv)

print(f"attention tiled fixture: rows={ROWS} heads={HEADS} dim={HEAD_DIM} window={WINDOW}")
