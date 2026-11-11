"""Random Q/K for the bf16 attention-scores kernel test, token-major [rows, heads, head_dim]."""
import pathlib
import numpy as np

ROWS, HEADS, HEAD_DIM = 256, 4, 128
rng = np.random.default_rng(20260710)
out = pathlib.Path("tests/golden")
out.mkdir(parents=True, exist_ok=True)
for name in ("Q", "K"):
    a = rng.standard_normal((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
    (out / f"attn_mma_{name}.bin").write_bytes(a.tobytes())
print(f"attention scores fixture: rows={ROWS} heads={HEADS} head_dim={HEAD_DIM}")
print(f"scale 1/sqrt({HEAD_DIM}) = {1/np.sqrt(HEAD_DIM):.8f} -> 0x{np.float32(1/np.sqrt(HEAD_DIM)).view(np.uint32):08X}")
