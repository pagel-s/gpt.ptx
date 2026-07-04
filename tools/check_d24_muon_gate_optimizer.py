from pathlib import Path
import os
import sys

import numpy as np

sys.path.insert(0, "tools")
from gen_muon_training_step import reference


ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
FRONTIER_SOURCE_SUFFIX = os.environ.get("D24_FRONTIER_SOURCE_SUFFIX", "").strip()
MANIFEST_ONLY = os.environ.get("D24_MUON_MANIFEST_ONLY", "0") not in {
    "",
    "0",
    "false",
    "False",
}
ROWS = 12
DIM = 12


def bench_path(suffix):
    return ROOT / f"{BENCHMARK_PREFIX}_{suffix}"


def frontier_source_path():
    if FRONTIER_SOURCE_SUFFIX:
        return bench_path(f"frontier_parameter_source_{FRONTIER_SOURCE_SUFFIX}_f32.bin")
    return bench_path("frontier_parameter_source_f32.bin")


def read_slice(path, offset, count):
    return np.fromfile(path, dtype=np.float32, count=count, offset=int(offset))


def check(name, gpu, ref, atol=4e-6, rtol=4e-5):
    if gpu.shape != ref.shape:
        raise SystemExit(f"{name} shape mismatch: gpu={gpu.shape} ref={ref.shape}")
    if not np.all(np.isfinite(gpu)):
        raise SystemExit(f"{name} contains non-finite values")
    if not np.allclose(gpu, ref, atol=atol, rtol=rtol):
        index = np.unravel_index(np.argmax(np.abs(gpu - ref)), gpu.shape)
        raise SystemExit(
            f"{name} mismatch at {index}: gpu={gpu[index]} ref={ref[index]} "
            f"max_abs={np.max(np.abs(gpu - ref))}"
        )
    print(f"{name}: max_abs={np.max(np.abs(gpu - ref)):.3e}")


def main():
    if MANIFEST_ONLY:
        gate_plan = np.fromfile(
            bench_path("muon_gate_plan_i64.bin"), dtype=np.int64
        ).reshape(-1, 15)
        matrix_plan = np.fromfile(
            bench_path("muon_matrix_plan_i64.bin"), dtype=np.int64
        ).reshape(-1, 15)
        topology_meta = np.fromfile(
            bench_path("topology_meta_i64.bin"), dtype=np.int64
        )
        depth = int(topology_meta[0])
        dim = int(topology_meta[1])
        gate_shape_counts = {
            shape: sum(tuple(map(int, row[10:12])) == shape for row in gate_plan)
            for shape in sorted(set(tuple(map(int, row[10:12])) for row in gate_plan))
        }
        matrix_shape_counts = {
            shape: sum(tuple(map(int, row[10:12])) == shape for row in matrix_plan)
            for shape in sorted(set(tuple(map(int, row[10:12])) for row in matrix_plan))
        }
        expected_gate_rows = (depth + 1) // 2
        expected_shapes = {
            (expected_gate_rows, 12): expected_gate_rows,
            (dim, dim): 4 * depth,
            (dim, 4 * dim): depth,
            (4 * dim, dim): depth,
        }
        if gate_plan.shape[0] != expected_gate_rows:
            raise SystemExit(
                f"{BENCHMARK_PREFIX} Muon gate row count mismatch: "
                f"{gate_plan.shape[0]} != {expected_gate_rows}"
            )
        if matrix_shape_counts != expected_shapes:
            raise SystemExit(
                f"{BENCHMARK_PREFIX} Muon matrix shape counts mismatch: "
                f"{matrix_shape_counts} != {expected_shapes}"
            )
        if not np.array_equal(matrix_plan[:, 0], np.arange(matrix_plan.shape[0])):
            raise SystemExit(f"{BENCHMARK_PREFIX} Muon matrix ordinals mismatch")
        print(
            f"{BENCHMARK_PREFIX} Muon manifest checks passed; "
            f"gate_rows={gate_plan.shape[0]} matrix_rows={matrix_plan.shape[0]} "
            f"gate_shapes={gate_shape_counts} matrix_shapes={matrix_shape_counts}"
        )
        return
    plan = np.fromfile(bench_path("muon_gate_plan_i64.bin"), dtype=np.int64).reshape(-1, 15)
    schedule = np.fromfile(
        bench_path("optimizer_schedule_f32.bin"), dtype=np.float32
    ).reshape(-1, 10, 7)
    rows = int(plan.shape[0])
    dim0 = int(plan[0, 10])
    dim1 = int(plan[0, 11])
    count = dim0 * dim1
    factor_count = int(plan[0, 9])
    if not np.all(plan[:, 10] == dim0) or not np.all(plan[:, 11] == dim1):
        raise SystemExit(f"{BENCHMARK_PREFIX} Muon gate plan has mixed dimensions")
    if not np.all(plan[:, 8] == count) or not np.all(plan[:, 9] == factor_count):
        raise SystemExit(f"{BENCHMARK_PREFIX} Muon gate plan has mixed counts")

    params_ref = []
    momentum_ref = []
    second_ref = []
    updates_ref = []
    for row in plan:
        lr, momentum, beta2, _, weight_decay, _, _ = schedule[0, int(row[12])]
        param = read_slice(
            frontier_source_path(),
            row[4],
            count,
        ).reshape(dim0, dim1)
        grad = read_slice(
            ROOT / "d24_frontier_reduced_parameter_grads_f32.bin",
            row[5],
            count,
        ).reshape(dim0, dim1)
        second_shape = (dim0, 1) if int(row[14]) else (1, dim1)
        result = reference(
            param,
            grad,
            np.zeros_like(param),
            np.zeros(second_shape, dtype=np.float32),
            momentum=momentum,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
        )
        params_ref.append(result[0])
        momentum_ref.append(result[1])
        second_ref.append(result[2].reshape(factor_count))
        updates_ref.append(result[3])

    gpu_param = np.fromfile(ROOT / "d24_muon_gate_param_gpu_f32.bin", np.float32).reshape(rows, dim0, dim1)
    gpu_momentum = np.fromfile(ROOT / "d24_muon_gate_momentum_gpu_f32.bin", np.float32).reshape(rows, dim0, dim1)
    gpu_second = np.fromfile(ROOT / "d24_muon_gate_second_gpu_f32.bin", np.float32).reshape(rows, factor_count)
    gpu_update = np.fromfile(ROOT / "d24_muon_gate_update_gpu_f32.bin", np.float32).reshape(rows, dim0, dim1)

    check(f"{BENCHMARK_PREFIX} gate parameters", gpu_param, np.stack(params_ref))
    check(f"{BENCHMARK_PREFIX} gate momentum", gpu_momentum, np.stack(momentum_ref))
    check(f"{BENCHMARK_PREFIX} gate factored second moment", gpu_second, np.stack(second_ref))
    check(
        f"{BENCHMARK_PREFIX} gate normalized update",
        gpu_update,
        np.stack(updates_ref),
        atol=4e-5,
        rtol=3e-4,
    )
    checkpoint_path = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    matrix_plan = np.fromfile(bench_path("muon_matrix_plan_i64.bin"), dtype=np.int64).reshape(-1, 15)
    expected_size = int(
        matrix_plan[-1, 7]
        + matrix_plan[-1, 9] * np.dtype(np.float32).itemsize
    )
    if checkpoint_path.stat().st_size != expected_size:
        raise SystemExit(
            f"D24 Muon checkpoint size mismatch: got={checkpoint_path.stat().st_size} "
            f"expected={expected_size}"
        )
    for ordinal, row in enumerate(plan):
        persisted_param = read_slice(checkpoint_path, row[5], count).reshape(dim0, dim1)
        persisted_momentum = read_slice(checkpoint_path, row[6], count).reshape(dim0, dim1)
        persisted_second = read_slice(checkpoint_path, row[7], factor_count).reshape(factor_count)
        if not np.array_equal(persisted_param, gpu_param[ordinal]):
            raise SystemExit(f"{BENCHMARK_PREFIX} persisted gate parameter mismatch at ordinal {ordinal}")
        if not np.array_equal(persisted_momentum, gpu_momentum[ordinal]):
            raise SystemExit(f"{BENCHMARK_PREFIX} persisted gate momentum mismatch at ordinal {ordinal}")
        if not np.array_equal(persisted_second, gpu_second[ordinal]):
            raise SystemExit(f"{BENCHMARK_PREFIX} persisted gate second moment mismatch at ordinal {ordinal}")
    if not np.any(np.diff(gpu_param, axis=0)):
        raise SystemExit(f"{BENCHMARK_PREFIX} gate updates unexpectedly identical across all layers")
    print(
        f"{BENCHMARK_PREFIX} Muon gate optimizer checks passed; "
        f"rows={rows} dims=({dim0},{dim1}) checkpoint_bytes={expected_size}"
    )


if __name__ == "__main__":
    main()
