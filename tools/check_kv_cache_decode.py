from pathlib import Path

import numpy as np


ROOT = Path("tests/kv_cache_decode")
THRESHOLD = 1e-4


def read(name: str) -> np.ndarray:
    return np.fromfile(ROOT / name, dtype=np.float32)


def check(name: str, ref_name: str, got_name: str) -> None:
    ref = read(ref_name)
    got = read(got_name)
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={THRESHOLD:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main() -> None:
    meta = np.fromfile(ROOT / "meta_i32.bin", dtype=np.int32)
    expected = np.array([12, 128, 2, 1], dtype=np.int32)
    if not np.array_equal(meta, expected):
        raise SystemExit(f"meta mismatch ref={expected.tolist()} got={meta.tolist()}")

    check("k_cache", "k_cache_ref.bin", "k_cache_gpu.bin")
    check("v_cache", "v_cache_ref.bin", "v_cache_gpu.bin")
    check("decode_out", "out_ref.bin", "out_gpu.bin")
    print("KV cache decode GPU test passed.")


if __name__ == "__main__":
    main()
