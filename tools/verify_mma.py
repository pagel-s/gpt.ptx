"""Independent BF16 tensor-core matmul references and output checks."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path("tests/golden")
M, K, N = 32, 64, 48  # multiples of the 16-element tensor-core tile
def to_bf16(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def pack_bf16(values: np.ndarray) -> np.ndarray:
    return (to_bf16(values).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def prepare(root=ROOT) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((N, K)).astype(np.float32)
    a_bf16, b_bf16 = to_bf16(a), to_bf16(b)
    # fp32 accumulation over the K dimension, matching the tensor core
    c = (a_bf16.astype(np.float32) @ b_bf16.astype(np.float32).T).astype(np.float32)
    pack_bf16(a).tofile(root / "mma_A_bf16.bin")
    pack_bf16(b).tofile(root / "mma_B_bf16.bin")
    c.tofile(root / "mma_ref.bin")
    (root / "mma_dims.txt").write_text(f"{M} {K} {N}\n")

    # backward fixtures: given forward C[M,N]=A@B^T, an upstream grad dC[M,N] and
    # dA[M,K]=dC@B (backward_a), dB[N,K]=dC^T@A (backward_b), fp32-accumulated.
    dc = rng.standard_normal((M, N)).astype(np.float32)
    dc_bf16 = to_bf16(dc)
    da = (dc_bf16.astype(np.float32) @ b_bf16.astype(np.float32)).astype(np.float32)
    db = (dc_bf16.astype(np.float32).T @ a_bf16.astype(np.float32)).astype(np.float32)
    pack_bf16(dc).tofile(root / "mma_dC_bf16.bin")
    da.tofile(root / "mma_bwd_a_ref.bin")
    db.tofile(root / "mma_bwd_b_ref.bin")
    print(
        f"mma fixture: M={M} K={K} N={N} ref_max={float(np.abs(c).max()):.4f} "
        f"dA_max={float(np.abs(da).max()):.4f} dB_max={float(np.abs(db).max()):.4f}"
    )


CHECKS = (
    ("wmma", "mma_gpu.bin", "mma_ref.bin", (M, N)),
    ("wmma_strip", "mma_strip_gpu.bin", "mma_ref.bin", (M, N)),
    ("wmma_tiled", "mma_tiled_gpu.bin", "mma_ref.bin", (M, N)),
    ("wmma_backward_a (dA=dC@B)", "mma_bwd_a_gpu.bin", "mma_bwd_a_ref.bin", (M, K)),
    ("wmma_backward_a_tiled (dA=dC@B)", "mma_bwd_a_tiled_gpu.bin", "mma_bwd_a_ref.bin", (M, K)),
    ("wmma_backward_b (dB=dC^T@A)", "mma_bwd_b_gpu.bin", "mma_bwd_b_ref.bin", (N, K)),
    ("wmma_backward_b_tiled (dB=dC^T@A)", "mma_bwd_b_tiled_gpu.bin", "mma_bwd_b_ref.bin", (N, K)),
)


def read_tensor(path, shape):
    expected = int(np.prod(shape)) * 4
    if path.stat().st_size != expected:
        raise SystemExit(f"{path}: expected {shape} ({expected} bytes)")
    values = np.fromfile(path, dtype=np.float32).reshape(shape)
    if not np.isfinite(values).all():
        raise SystemExit(f"{path}: non-finite values")
    return values


def check(root=ROOT):
    root = Path(root)
    dimensions = tuple(int(value) for value in (root / "mma_dims.txt").read_text().split())
    if dimensions != (M, K, N):
        raise SystemExit(f"MMA fixture dimensions {dimensions}; expected {(M, K, N)}")
    # Tensor cores and NumPy accumulate in different orders. Keep the original
    # tolerance, scaled by the largest absolute reference value.
    for name, output, reference, shape in CHECKS:
        ref = read_tensor(root / reference, shape)
        gpu = read_tensor(root / output, shape)
        scale = max(1.0, float(np.abs(ref).max()))
        diff = float(np.max(np.abs(gpu - ref)))
        if diff > 5e-3 * scale:
            index = np.unravel_index(int(np.argmax(np.abs(gpu - ref))), shape)
            raise SystemExit(
                f"{name} mismatch: max_abs_diff={diff} scale={scale} "
                f"at {index} gpu={gpu[index]} ref={ref[index]}"
            )
        print(f"{name} verified: shape={shape} max_abs_diff={diff:.3e} scale={scale:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    {"prepare": prepare, "check": check}[args.command](args.output_dir)


if __name__ == "__main__":
    main()
