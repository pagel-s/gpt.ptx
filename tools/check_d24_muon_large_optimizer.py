from pathlib import Path
import os
import time

import numpy as np
import torch


ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
FRONTIER_SOURCE_SUFFIX = os.environ.get("D24_FRONTIER_SOURCE_SUFFIX", "").strip()
COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def read_slice(path, offset, count):
    return np.fromfile(path, dtype=np.float32, count=count, offset=int(offset))


def frontier_source_path():
    if FRONTIER_SOURCE_SUFFIX:
        return ROOT / f"{BENCHMARK_PREFIX}_frontier_parameter_source_{FRONTIER_SOURCE_SUFFIX}_f32.bin"
    return ROOT / f"{BENCHMARK_PREFIX}_frontier_parameter_source_f32.bin"


def require_close(name, gpu, ref, atol, rtol):
    if gpu.shape != ref.shape or not np.all(np.isfinite(gpu)):
        raise SystemExit(f"{name} invalid output shape or non-finite values")
    if not np.allclose(gpu, ref, atol=atol, rtol=rtol):
        index = np.unravel_index(np.argmax(np.abs(gpu - ref)), gpu.shape)
        raise SystemExit(
            f"{name} mismatch at {index}: gpu={gpu[index]} ref={ref[index]} "
            f"max_abs={np.max(np.abs(gpu - ref))}"
        )
    print(f"{name}: max_abs={np.max(np.abs(gpu - ref)):.3e}")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA PyTorch is required for the representative Muon reference")
    plan = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_muon_matrix_plan_i64.bin", np.int64
    ).reshape(-1, 15)[0]
    dim = int(plan[10])
    if tuple(map(int, plan[10:12])) != (dim, dim) or tuple(map(int, plan[13:15])) != (0, 1):
        raise SystemExit(f"unexpected first {BENCHMARK_PREFIX} Muon matrix row: {plan.tolist()}")
    schedule = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_optimizer_schedule_f32.bin", np.float32
    ).reshape(-1, 10, 7)
    lr, momentum, beta2, _, weight_decay, _, _ = map(float, schedule[0, int(plan[12])])
    param_np = read_slice(
        frontier_source_path(),
        plan[4],
        dim * dim,
    ).reshape(dim, dim)
    grad_np = read_slice(
        ROOT / "d24_frontier_reduced_parameter_grads_f32.bin",
        plan[5],
        dim * dim,
    ).reshape(dim, dim)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    param = torch.from_numpy(param_np.copy()).cuda()
    grad = torch.from_numpy(grad_np.copy()).cuda()
    momentum_buffer = torch.zeros_like(param)
    second = torch.zeros((dim, 1), dtype=torch.float32, device="cuda")
    started = time.monotonic()
    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    update = update / (update.norm() * 1.01 + 1e-6)
    for a, b, c in COEFFS:
        gram = update @ update.T
        polynomial = b * gram + c * (gram @ gram)
        update = a * update + polynomial @ update
    v_mean = update.float().square().mean(dim=-1, keepdim=True)
    v_norm = (v_mean.sum() * dim).sqrt()
    second.lerp_(v_mean, 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * dim) * step_size.float().square()).sum().sqrt()
    update = update * (step_size * (v_norm / v_norm_new.clamp_min(1e-10)))
    param_updated = param - lr * update - lr * weight_decay * param * ((update * param) >= 0)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started

    refs = {
        "param": param_updated.cpu().numpy(),
        "momentum": momentum_buffer.cpu().numpy(),
        "second": second.cpu().numpy(),
        "update": update.cpu().numpy(),
    }
    gpu = {
        "param": np.fromfile(ROOT / "d24_muon_large_param_gpu_f32.bin", np.float32).reshape(dim, dim),
        "momentum": np.fromfile(ROOT / "d24_muon_large_momentum_gpu_f32.bin", np.float32).reshape(dim, dim),
        "second": np.fromfile(ROOT / "d24_muon_large_second_gpu_f32.bin", np.float32).reshape(dim, 1),
        "update": np.fromfile(ROOT / "d24_muon_large_update_gpu_f32.bin", np.float32).reshape(dim, dim),
    }
    require_close(f"{BENCHMARK_PREFIX} large parameter", gpu["param"], refs["param"], 4e-8, 3e-3)
    require_close(f"{BENCHMARK_PREFIX} large momentum", gpu["momentum"], refs["momentum"], 0, 0)
    require_close(f"{BENCHMARK_PREFIX} large factored second moment", gpu["second"], refs["second"], 2e-9, 3e-4)
    require_close(f"{BENCHMARK_PREFIX} large normalized update", gpu["update"], refs["update"], 3e-6, 3e-3)

    checkpoint = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    for name, offset, count in (
        ("param", plan[5], dim * dim),
        ("momentum", plan[6], dim * dim),
        ("second", plan[7], dim),
    ):
        persisted = read_slice(checkpoint, offset, count).reshape(gpu[name].shape)
        if not np.array_equal(persisted, gpu[name]):
            raise SystemExit(f"persisted {BENCHMARK_PREFIX} large {name} mismatch")
    print(
        f"{BENCHMARK_PREFIX} representative Muon reference passed; "
        f"dim={dim} reference_seconds={elapsed:.3f}"
    )


if __name__ == "__main__":
    main()
