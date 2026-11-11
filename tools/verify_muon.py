"""Independent Muon references for tall, wide and square update checks."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path("tests/muon_training_step")
SHAPES = {"tall": (5, 3), "wide": (3, 5), "square": (4, 4)}
SEED = 20260620
COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]
MOMENTUM = np.float32(0.85)
BETA2 = np.float32(0.9)
LR = np.float32(0.02)
WEIGHT_DECAY = np.float32(0.04)


def save(root, name, value):
    np.asarray(value, dtype=np.float32).tofile(root / name)


def reference(
    param,
    grad,
    momentum_buffer,
    second_moment,
    momentum=MOMENTUM,
    beta2=BETA2,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
):
    momentum = np.float32(momentum)
    beta2 = np.float32(beta2)
    lr = np.float32(lr)
    weight_decay = np.float32(weight_decay)
    momentum_new = momentum * momentum_buffer + (np.float32(1) - momentum) * grad
    g = (np.float32(1) - momentum) * grad + momentum * momentum_new
    x = g / (np.linalg.norm(g).astype(np.float32) * np.float32(1.01) + np.float32(1e-6))
    polar_tall = x.shape[0] > x.shape[1]
    for a, b, c in COEFFS:
        a, b, c = np.float32(a), np.float32(b), np.float32(c)
        gram = x.T @ x if polar_tall else x @ x.T
        polynomial = b * gram + c * (gram @ gram)
        x = a * x + (x @ polynomial if polar_tall else polynomial @ x)
        x = x.astype(np.float32)

    variance_tall = x.shape[0] >= x.shape[1]
    reduced_axis = 1 if variance_tall else 0
    reduced_size = x.shape[reduced_axis]
    v_mean = np.mean(x * x, axis=reduced_axis, keepdims=True, dtype=np.float32)
    v_norm = np.sqrt(np.sum(v_mean, dtype=np.float32) * np.float32(reduced_size)).astype(np.float32)
    second_new = beta2 * second_moment + (np.float32(1) - beta2) * v_mean
    step_size = np.float32(1) / np.sqrt(np.maximum(second_new, np.float32(1e-10))).astype(np.float32)
    scaled_sq_sum = (v_mean * np.float32(reduced_size)) * step_size * step_size
    v_norm_new = np.sqrt(np.sum(scaled_sq_sum, dtype=np.float32)).astype(np.float32)
    final_scale = step_size * (v_norm / np.maximum(v_norm_new, np.float32(1e-10)))
    update = x * final_scale
    mask = (update * param) >= np.float32(0)
    param_new = param - lr * update - lr * weight_decay * param * mask
    return param_new, momentum_new, second_new, update


def make_case(root, name, rows, cols, seed):
    rng = np.random.default_rng(seed)
    param = rng.normal(0, 0.3, (rows, cols)).astype(np.float32)
    grad = rng.normal(0, 0.2, (rows, cols)).astype(np.float32)
    momentum = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    factor_shape = (rows, 1) if rows >= cols else (1, cols)
    second = rng.uniform(0.01, 0.08, factor_shape).astype(np.float32)
    param_ref, momentum_ref, second_ref, update_ref = reference(
        param, grad, momentum, second
    )
    for suffix, value in (
        ("param", param),
        ("grad", grad),
        ("momentum", momentum),
        ("second", second),
        ("param_ref", param_ref),
        ("momentum_ref", momentum_ref),
        ("second_ref", second_ref),
        ("update_ref", update_ref),
    ):
        save(root, f"{name}_{suffix}_f32.bin", value)



def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for offset, (name, shape) in enumerate(SHAPES.items()):
        make_case(root, name, *shape, SEED + offset)
    print("generated tall, wide, and square Muon training fixtures")


def read_tensor(path, shape):
    expected = int(np.prod(shape))
    if path.stat().st_size != expected * 4:
        raise SystemExit(f"{path}: expected {shape} ({expected * 4} bytes)")
    values = np.fromfile(path, dtype=np.float32)
    if not np.isfinite(values).all():
        raise SystemExit(f"{path}: non-finite values")
    return values


def check_case(root, case, name, shape, atol=3e-6, rtol=3e-5):
    gpu = read_tensor(root / f"{case}_{name}_gpu_f32.bin", shape)
    ref = read_tensor(root / f"{case}_{name}_ref_f32.bin", shape)
    if not np.allclose(gpu, ref, atol=atol, rtol=rtol):
        index = int(np.argmax(np.abs(gpu - ref)))
        raise SystemExit(
            f"{case} {name} mismatch at {index}: gpu={gpu[index]} ref={ref[index]} "
            f"max_abs={np.max(np.abs(gpu - ref))}"
        )
    print(f"{case} {name}: max_abs={np.max(np.abs(gpu - ref)):.3e}")


def check(root=ROOT):
    root = Path(root)
    for case, matrix_shape in SHAPES.items():
        factor_shape = (matrix_shape[0], 1) if matrix_shape[0] >= matrix_shape[1] else (1, matrix_shape[1])
        for name in ("param", "momentum", "second", "update"):
            check_case(root, case, name, factor_shape if name == "second" else matrix_shape)
    print("Muon tall/wide/square training step checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    {"prepare": prepare, "check": check}[args.command](args.output_dir)


if __name__ == "__main__":
    main()
