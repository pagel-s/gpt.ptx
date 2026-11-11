"""matmul_transb vs matmul_transb_tiled64: bit-exact, both sane against numpy."""

import sys

import numpy as np

naive = np.fromfile("tests/golden/mtb64_naive.bin", dtype=np.float32)
tiled = np.fromfile("tests/golden/mtb64_tiled.bin", dtype=np.float32)
ref = np.fromfile("tests/golden/mtb64_ref.bin", dtype=np.float32)

if naive.tobytes() != tiled.tobytes():
    bad = np.flatnonzero(naive.view(np.uint32) != tiled.view(np.uint32))
    print(
        f"FAIL {bad.size} of {naive.size} values differ, first at {bad[0]} "
        f"(naive={naive[bad[0]]!r} tiled={tiled[bad[0]]!r})",
        file=sys.stderr,
    )
    sys.exit(1)

if not np.allclose(naive, ref, rtol=2e-5, atol=2e-5):
    print(f"FAIL naive kernel disagrees with numpy (max abs {np.max(np.abs(naive - ref)):g})", file=sys.stderr)
    sys.exit(1)

print("matmul_transb_tiled64: bit-exact vs matmul_transb, both match numpy reference")
