from pathlib import Path

import numpy as np


ROOT = Path("tests/muon_training_step")
SHAPES = {"tall": (5, 3), "wide": (3, 5), "square": (4, 4)}


def check(case, name, shape, atol=3e-6, rtol=3e-5):
    gpu = np.fromfile(ROOT / f"{case}_{name}_gpu_f32.bin", dtype=np.float32)
    ref = np.fromfile(ROOT / f"{case}_{name}_ref_f32.bin", dtype=np.float32)
    expected = int(np.prod(shape))
    if gpu.shape != (expected,) or ref.shape != (expected,):
        raise SystemExit(
            f"{case} {name} shape mismatch: gpu={gpu.shape} ref={ref.shape} expected={shape}"
        )
    if not np.all(np.isfinite(gpu)):
        raise SystemExit(f"{case} {name} contains non-finite GPU values")
    if not np.allclose(gpu, ref, atol=atol, rtol=rtol):
        index = int(np.argmax(np.abs(gpu - ref)))
        raise SystemExit(
            f"{case} {name} mismatch at {index}: gpu={gpu[index]} ref={ref[index]} "
            f"max_abs={np.max(np.abs(gpu - ref))}"
        )
    print(f"{case} {name}: max_abs={np.max(np.abs(gpu - ref)):.3e}")


def main():
    for case, matrix_shape in SHAPES.items():
        factor_shape = (matrix_shape[0], 1) if matrix_shape[0] >= matrix_shape[1] else (1, matrix_shape[1])
        check(case, "param", matrix_shape)
        check(case, "momentum", matrix_shape)
        check(case, "second", factor_shape)
        check(case, "update", matrix_shape)
    print("Muon tall/wide/square training step checks passed")


if __name__ == "__main__":
    main()
