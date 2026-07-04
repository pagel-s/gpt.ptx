from pathlib import Path
import os
import time

import numpy as np
import torch


ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
FRONTIER_SOURCE_SUFFIX = os.environ.get("D24_FRONTIER_SOURCE_SUFFIX", "").strip()
PLAN_FIELDS = 15
COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def read_slice(path, offset, count):
    return np.fromfile(path, dtype=np.float32, count=int(count), offset=int(offset))


def frontier_source_path():
    if FRONTIER_SOURCE_SUFFIX:
        return ROOT / f"{BENCHMARK_PREFIX}_frontier_parameter_source_{FRONTIER_SOURCE_SUFFIX}_f32.bin"
    return ROOT / f"{BENCHMARK_PREFIX}_frontier_parameter_source_f32.bin"


def require_close(name, actual, expected, atol, rtol):
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)):
        raise SystemExit(f"{name} invalid output shape or non-finite values")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        index = np.unravel_index(np.argmax(np.abs(actual - expected)), actual.shape)
        raise SystemExit(
            f"{name} mismatch at {index}: actual={actual[index]} "
            f"expected={expected[index]} max_abs={np.max(np.abs(actual - expected))}"
        )
    print(f"{name}: max_abs={np.max(np.abs(actual - expected)):.3e}")


def reference(row, schedule, source_path, gradient_path):
    m, n = map(int, row[10:12])
    count = m * n
    lr, momentum, beta2, _, weight_decay, _, _ = map(
        float, schedule[0, int(row[12])]
    )
    param_np = read_slice(source_path, row[4], count).reshape(m, n)
    grad_np = read_slice(gradient_path, row[5], count).reshape(m, n)
    param = torch.from_numpy(param_np.copy()).cuda()
    grad = torch.from_numpy(grad_np.copy()).cuda()
    momentum_buffer = torch.zeros_like(param)
    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    update = update / (update.norm() * 1.01 + 1e-6)
    for a, b, c in COEFFS:
        if row[13]:
            gram = update.T @ update
            polynomial = b * gram + c * (gram @ gram)
            update = a * update + update @ polynomial
        else:
            gram = update @ update.T
            polynomial = b * gram + c * (gram @ gram)
            update = a * update + polynomial @ update
    if row[14]:
        v_mean = update.float().square().mean(dim=-1, keepdim=True)
        broadcast = m
        reduced = n
    else:
        v_mean = update.float().square().mean(dim=0, keepdim=True)
        broadcast = n
        reduced = m
    v_norm = (v_mean.sum() * reduced).sqrt()
    second = torch.zeros((broadcast, 1), dtype=torch.float32, device="cuda")
    second.lerp_(v_mean.reshape(broadcast, 1), 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean.reshape(broadcast, 1) * reduced) * step_size.square()).sum().sqrt()
    scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    if row[14]:
        update = update * scale
    else:
        update = update * scale.T
    updated = param - lr * update - lr * weight_decay * param * ((update * param) >= 0)
    torch.cuda.synchronize()
    return (
        updated.cpu().numpy(),
        momentum_buffer.cpu().numpy(),
        second.cpu().numpy().reshape(-1),
    )


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA PyTorch is required for Muon all-row verification")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    plan = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_muon_matrix_plan_i64.bin", np.int64
    ).reshape(-1, PLAN_FIELDS)
    topology_meta = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_topology_meta_i64.bin", np.int64
    )
    depth = int(topology_meta[0])
    dim = int(topology_meta[1])
    gate_rows = (depth + 1) // 2
    expected_shapes = {
        (gate_rows, 12): gate_rows,
        (dim, dim): 4 * depth,
        (dim, 4 * dim): depth,
        (4 * dim, dim): depth,
    }
    schedule = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_optimizer_schedule_f32.bin", np.float32
    ).reshape(-1, 10, 7)
    source_path = frontier_source_path()
    gradient_path = ROOT / "d24_frontier_reduced_parameter_grads_f32.bin"
    checkpoint_path = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    shape_counts = {
        shape: sum(tuple(map(int, row[10:12])) == shape for row in plan)
        for shape in expected_shapes
    }
    if shape_counts != expected_shapes:
        raise SystemExit(
            f"unexpected {BENCHMARK_PREFIX} Muon shape counts: "
            f"{shape_counts} != {expected_shapes}"
        )
    expected_size = int(plan[-1, 7] + plan[-1, 9] * 4)
    if checkpoint_path.stat().st_size != expected_size:
        raise SystemExit(
            f"{BENCHMARK_PREFIX} all-row checkpoint size mismatch: "
            f"{checkpoint_path.stat().st_size} != {expected_size}"
        )

    for ordinal, row in enumerate(plan):
        count = int(row[8])
        if int(row[0]) != ordinal or count != int(row[10] * row[11]):
            raise SystemExit(f"invalid {BENCHMARK_PREFIX} matrix plan row {ordinal}")
        sample_count = min(16, count)
        param_before = read_slice(source_path, row[4], sample_count)
        grad = read_slice(gradient_path, row[5], sample_count)
        param_after = read_slice(checkpoint_path, row[5], sample_count)
        momentum_after = read_slice(checkpoint_path, row[6], sample_count)
        factor_after = read_slice(checkpoint_path, row[7], row[9])
        momentum = float(schedule[0, int(row[12]), 1])
        if not np.all(np.isfinite(param_after)):
            raise SystemExit(f"{BENCHMARK_PREFIX} matrix parameter row {ordinal} contains non-finite values")
        if not np.allclose(momentum_after, grad * (1 - momentum), atol=0, rtol=2e-7):
            raise SystemExit(f"{BENCHMARK_PREFIX} matrix momentum sample mismatch at row {ordinal}")
        if factor_after.size != row[9] or not np.all(np.isfinite(factor_after)) or np.any(factor_after < 0):
            raise SystemExit(f"{BENCHMARK_PREFIX} matrix second moment invalid at row {ordinal}")

    started = time.monotonic()
    for shape, label in (((4 * dim, dim), "tall"), ((dim, 4 * dim), "wide")):
        ordinal = next(i for i, row in enumerate(plan) if tuple(row[10:12]) == shape)
        row = plan[ordinal]
        refs = reference(row, schedule, source_path, gradient_path)
        count = int(row[8])
        actual = (
            read_slice(checkpoint_path, row[5], count).reshape(shape),
            read_slice(checkpoint_path, row[6], count).reshape(shape),
            read_slice(checkpoint_path, row[7], row[9]),
        )
        require_close(f"{BENCHMARK_PREFIX} {label} parameter", actual[0], refs[0], 5e-8, 4e-3)
        require_close(f"{BENCHMARK_PREFIX} {label} momentum", actual[1], refs[1], 0, 0)
        require_close(f"{BENCHMARK_PREFIX} {label} factored second", actual[2], refs[2], 2e-10, 3e-5)
    print(
        f"{BENCHMARK_PREFIX} all-row Muon checks passed; rows={len(plan)} shapes={shape_counts} "
        f"reference_seconds={time.monotonic() - started:.3f}"
    )


if __name__ == "__main__":
    main()
