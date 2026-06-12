from pathlib import Path

import numpy as np


ROOT = Path("tests/batched_attention_backward")
THRESHOLD = 5e-4


def read(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def check(name, ref_name, got_name, threshold=THRESHOLD):
    ref = read(ref_name)
    got = read(got_name)
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= threshold else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={threshold:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    meta = np.fromfile(ROOT / "meta_i32.bin", dtype=np.int32)
    expected = np.array([2, 3, 2, 4], dtype=np.int32)
    if not np.array_equal(meta, expected):
        raise SystemExit(f"meta mismatch ref={expected.tolist()} got={meta.tolist()}")

    check("d_probs", "d_probs_ref.bin", "d_probs_gpu.bin")
    check("d_v", "d_v_ref.bin", "d_v_gpu.bin")
    check("d_masked", "d_masked_ref.bin", "d_masked_gpu.bin")
    check("d_scores", "d_scores_ref.bin", "d_scores_gpu.bin")
    check("d_q", "d_q_ref.bin", "d_q_gpu.bin")
    check("d_k", "d_k_ref.bin", "d_k_gpu.bin")
    check("d_attn", "d_attn_ref.bin", "d_attn_gpu.bin")
    check("d_qkv", "d_qkv_ref.bin", "d_qkv_gpu.bin")
    print("Batched attention backward GPU test passed.")


if __name__ == "__main__":
    main()
