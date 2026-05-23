import sys
from pathlib import Path

import numpy as np


ROOT = Path("tests/model")
THRESHOLD = 1e-4


def compare(name: str, golden_name: str, actual_name: str) -> bool:
    golden_path = ROOT / golden_name
    actual_path = ROOT / actual_name

    golden = np.fromfile(golden_path, dtype=np.float32)
    actual = np.fromfile(actual_path, dtype=np.float32)

    if golden.shape != actual.shape:
        print(f"{name}: FAIL shape {golden.shape} vs {actual.shape}")
        return False

    finite = np.isfinite(golden) & np.isfinite(actual)
    abs_err = np.zeros_like(golden)
    rel_err = np.zeros_like(golden)
    abs_err[finite] = np.abs(golden[finite] - actual[finite])
    rel_err[finite] = abs_err[finite] / (np.abs(golden[finite]) + 1e-9)

    inf_mismatch = np.isinf(golden) ^ np.isinf(actual)
    sign_mismatch = np.isinf(golden) & np.isinf(actual) & (np.sign(golden) != np.sign(actual))
    abs_err[inf_mismatch | sign_mismatch] = np.inf

    max_abs = float(np.max(abs_err)) if abs_err.size else 0.0
    max_rel = float(np.max(rel_err)) if rel_err.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} max_rel={max_rel:.6e}")
    return status == "PASS"


def main() -> int:
    checks = [
        ("embedding", "debug_emb.bin", "out_debug_emb.bin"),
        ("ln1", "debug_ln1.bin", "out_debug_ln1.bin"),
        ("qkv", "debug_qkv.bin", "out_debug_qkv.bin"),
        ("layer0", "debug_layer0.bin", "out_debug_layer0.bin"),
        ("logits", "golden_logits.bin", "out_logits.bin"),
    ]

    ok = True
    for check in checks:
        ok = compare(*check) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
