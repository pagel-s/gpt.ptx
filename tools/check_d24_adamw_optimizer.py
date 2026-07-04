import os
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ADAMW_BOUNDED_SAMPLE_VALUES,
    ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES,
    ADAMW_MAX_BOUNDED_SAMPLE_VALUES,
    ADAMW_COVERAGE_TRANSITION_SCALAR,
    ADAMW_COVERAGE_LM_HEAD_SAMPLE,
    ADAMW_COVERAGE_VALUE_STREAM_SAMPLE,
    ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE,
    ADAMW_SOURCE_BACKWARD_LM_HEAD,
    ADAMW_SOURCE_BACKWARD_X0,
    ADAMW_SOURCE_BACKWARD_VALUE_STREAM,
    ADAMW_SOURCE_TRANSITION_SCALARS,
    D24_ADAMW_GRADIENT_COVERAGE_FIELDS,
    D24_ADAMW_CHUNK_PLAN_FIELDS,
    D24_ADAMW_CHUNK_COVERAGE_FIELDS,
    D24_ADAMW_KIND_COVERAGE_FIELDS,
    D24_ADAMW_PLAN_FIELDS,
    LAYER_FORWARD_PLAN_FIELDS,
    OPTIMIZER_SCHEDULE_FIELDS,
)

ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
MANIFEST_ONLY = os.environ.get("D24_ADAMW_MANIFEST_ONLY", "0") not in {
    "",
    "0",
    "false",
    "False",
}
CARRIED_CHECKPOINT = os.environ.get("D24_ADAMW_CARRIED_CHECKPOINT", "").strip()
CHECKPOINT_OUTPUT = os.environ.get("D24_ADAMW_CHECKPOINT_PATH", "").strip()
ADAMW_STEP = int(os.environ.get("D24_ADAMW_STEP", "1"))
SAMPLES = ADAMW_MAX_BOUNDED_SAMPLE_VALUES
SUMMARY_FIELDS = 7
GROUPS = 10
KIND_RESID_LAMBDAS = 10
KIND_X0_LAMBDAS = 11
KIND_WTE = 0
KIND_LM_HEAD = 1
KIND_VALUE_EMBED = 9


def bench_path(suffix):
    return ROOT / f"{BENCHMARK_PREFIX}_{suffix}"


def require_close(name, actual, expected, atol=2e-7, rtol=2e-6, verbose=True):
    delta = np.abs(actual - expected)
    max_abs = float(delta.max(initial=0.0))
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        idx = int(np.argmax(delta))
        raise SystemExit(
            f"{name} mismatch: max_abs={max_abs:.3e} "
            f"idx={idx} actual={float(actual.reshape(-1)[idx]):.9g} "
            f"expected={float(expected.reshape(-1)[idx]):.9g}"
        )
    if verbose:
        print(f"{name}: max_abs={max_abs:.3e}")
    return max_abs


def read_slice(path, byte_offset, count):
    with path.open("rb") as handle:
        handle.seek(int(byte_offset))
        data = handle.read(int(count) * 4)
    if len(data) != int(count) * 4:
        raise SystemExit(
            f"short checkpoint read: path={path} offset={byte_offset} count={count}"
        )
    return np.frombuffer(data, dtype=np.float32).copy()


def require_zero_samples(path, byte_offset, count, name):
    count = int(count)
    if count <= 0:
        return
    sample_count = min(16, count)
    head = read_slice(path, byte_offset, sample_count)
    if not np.all(head == np.float32(0.0)):
        raise SystemExit(f"{name} head is not zero-backed")
    if count > sample_count:
        tail_offset = int(byte_offset) + (count - sample_count) * 4
        tail = read_slice(path, tail_offset, sample_count)
        if not np.all(tail == np.float32(0.0)):
            raise SystemExit(f"{name} tail is not zero-backed")


def reduced_reference(values, scales):
    result = np.zeros_like(values)
    divisor = np.float32(len(scales))
    for scale in scales:
        contribution = np.float32(values * scale)
        result = np.float32(result + np.float32(contribution / divisor))
    return result


def gradient_source(
    coverage_row,
    seed_grad,
    transition_scalars,
    x0_gradient,
    value_stream_gradient,
    lm_head_gradient,
    model_dim,
    value_offset=0,
    sample_count=None,
):
    if sample_count is None:
        sample_count = seed_grad.shape[0]
    value_offset = int(value_offset)
    sample_count = int(sample_count)
    if int(coverage_row[6]) > 0 and int(coverage_row[7]) == 0:
        source = np.zeros(sample_count, dtype=np.float32)
    else:
        source = seed_grad[:sample_count].copy()

    def overlay_source(source_values, row_offset, count):
        source_start = int(row_offset)
        source_stop = source_start + int(count)
        chunk_start = value_offset
        chunk_stop = value_offset + sample_count
        overlap_start = max(chunk_start, source_start)
        overlap_stop = min(chunk_stop, source_stop)
        if overlap_stop <= overlap_start:
            return
        local_start = overlap_start - chunk_start
        source_local_start = overlap_start - source_start
        source[local_start : local_start + (overlap_stop - overlap_start)] = (
            source_values[source_local_start : source_local_start + (overlap_stop - overlap_start)]
        )

    if int(coverage_row[8]) == ADAMW_COVERAGE_TRANSITION_SCALAR:
        offset = int(coverage_row[11])
        count = int(coverage_row[12])
        column = int(coverage_row[10])
        source.fill(np.float32(0.0))
        overlay_source(transition_scalars[:count, column], offset, count)
    elif int(coverage_row[8]) == ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE:
        offset = int(coverage_row[11])
        count = int(coverage_row[12])
        token_row = int(coverage_row[10])
        overlay_source(
            x0_gradient.reshape(-1)[token_row * model_dim : token_row * model_dim + count],
            offset,
            count,
        )
    elif int(coverage_row[8]) == ADAMW_COVERAGE_VALUE_STREAM_SAMPLE:
        offset = int(coverage_row[11])
        count = int(coverage_row[12])
        layer_idx = int(coverage_row[10])
        overlay_source(value_stream_gradient[layer_idx, :count], offset, count)
    elif int(coverage_row[8]) == ADAMW_COVERAGE_LM_HEAD_SAMPLE:
        offset = int(coverage_row[11])
        count = int(coverage_row[12])
        overlay_source(lm_head_gradient[:count], offset, count)
    return source


def adamw_reference(param, grad, schedule_row, first_in=None, second_in=None):
    lr, beta1, beta2, eps, weight_decay, bias1, bias2 = [
        np.float32(x) for x in schedule_row
    ]
    expected_param = param.copy()
    expected_first = (
        np.zeros_like(param) if first_in is None else first_in.astype(np.float32).copy()
    )
    expected_second = (
        np.zeros_like(param) if second_in is None else second_in.astype(np.float32).copy()
    )

    active_param = expected_param
    active_grad = grad
    first = beta1 * expected_first + np.float32(1.0 - beta1) * active_grad
    second = beta2 * expected_second + np.float32(1.0 - beta2) * active_grad * active_grad
    first_hat = first / bias1
    second_hat = second / bias2
    update = first_hat / (np.sqrt(second_hat).astype(np.float32) + eps)
    expected_param[:] = active_param - lr * (
        update + weight_decay * active_param
    )
    expected_first[:] = first
    expected_second[:] = second
    return expected_param, expected_first, expected_second


def main():
    if ADAMW_STEP < 1:
        raise SystemExit(f"D24_ADAMW_STEP must be >= 1; got {ADAMW_STEP}")
    topology_meta = np.fromfile(
        bench_path("topology_meta_i64.bin"), dtype=np.int64
    )
    depth = int(topology_meta[0])
    model_dim = int(topology_meta[1])
    layer_forward_plan = np.fromfile(
        bench_path("layer_forward_plan_i64.bin"), dtype=np.int64
    ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
    token_rows = int(
        layer_forward_plan[0, LAYER_FORWARD_PLAN_FIELDS.index("token_rows")]
    )
    bounded_sample_values = token_rows * model_dim
    transition_count = depth - 1
    plan = np.fromfile(
        bench_path("adamw_plan_i64.bin"), dtype=np.int64
    ).reshape(-1, len(D24_ADAMW_PLAN_FIELDS))
    coverage = np.fromfile(
        bench_path("adamw_gradient_coverage_i64.bin"),
        dtype=np.int64,
    ).reshape(-1, len(D24_ADAMW_GRADIENT_COVERAGE_FIELDS))
    chunks = np.fromfile(
        bench_path("adamw_chunk_plan_i64.bin"),
        dtype=np.int64,
    ).reshape(-1, len(D24_ADAMW_CHUNK_PLAN_FIELDS))
    chunk_coverage = np.fromfile(
        bench_path("adamw_chunk_coverage_i64.bin"),
        dtype=np.int64,
    ).reshape(-1, len(D24_ADAMW_CHUNK_COVERAGE_FIELDS))
    kind_coverage = np.fromfile(
        bench_path("adamw_kind_coverage_i64.bin"),
        dtype=np.int64,
    ).reshape(-1, len(D24_ADAMW_KIND_COVERAGE_FIELDS))
    schedule = np.fromfile(
        bench_path("optimizer_schedule_f32.bin"), dtype=np.float32
    ).reshape(-1, GROUPS, len(OPTIMIZER_SCHEDULE_FIELDS))
    if ADAMW_STEP > schedule.shape[0]:
        raise SystemExit(
            f"D24_ADAMW_STEP={ADAMW_STEP} outside optimizer schedule range 1..{schedule.shape[0]}"
        )
    schedule_row = schedule[ADAMW_STEP - 1]
    seed_param = np.fromfile(
        bench_path("adamw_seed_param_f32.bin"), dtype=np.float32
    )
    seed_grad = np.fromfile(
        bench_path("adamw_seed_grad_f32.bin"), dtype=np.float32
    )
    contribution_scales = np.fromfile(
        bench_path("gradient_contribution_scales_f32.bin"),
        dtype=np.float32,
    )
    # with gradient accumulation the optimizer consumed the runtime's
    # per-step mean gradients; mirror that choice
    accum = contribution_scales.size > 1 and bool(
        np.all(contribution_scales == np.float32(1.0))
    )
    grad_suffix = "_mean" if accum else ""
    lm_head_grad_name = (
        "d24_lm_head_weight_grad_mean_f32.bin"
        if accum
        else "d24_lm_head_weight_grad_sample_f32.bin"
    )
    transition_scalars = np.fromfile(
        ROOT / f"d24_frontier_backward_all_transition_scalars{grad_suffix}_f32.bin",
        dtype=np.float32,
    ).reshape(transition_count, 2)
    x0_gradient = np.fromfile(
        ROOT / f"d24_frontier_backward_x0{grad_suffix}_f32.bin",
        dtype=np.float32,
    ).reshape(token_rows, model_dim)
    value_stream_gradient = np.fromfile(
        ROOT / f"d24_frontier_backward_all_value_stream_samples{grad_suffix}_f32.bin",
        dtype=np.float32,
    ).reshape(depth, token_rows * model_dim)
    lm_head_gradient = np.fromfile(
        ROOT / lm_head_grad_name,
        dtype=np.float32,
    )

    def read_output_vector(filename, expected):
        values = np.fromfile(ROOT / filename, dtype=np.float32)
        if values.size != expected:
            raise SystemExit(
                f"{filename} shape mismatch: ({values.size},) != ({expected},); "
                "rerun build/build_test_d24_adamw_optimizer.sh after regenerating the schedule"
            )
        return values

    parameter_path = ROOT / "d24_adamw_parameter_source_f32.bin"
    gradient_path = ROOT / "d24_adamw_reduced_parameter_grads_f32.bin"
    checkpoint_path = (
        Path(CHECKPOINT_OUTPUT)
        if CHECKPOINT_OUTPUT
        else ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
    )
    carried_checkpoint_path = Path(CARRIED_CHECKPOINT) if CARRIED_CHECKPOINT else None
    if carried_checkpoint_path is not None and not carried_checkpoint_path.exists():
        raise SystemExit(f"missing carried AdamW checkpoint: {carried_checkpoint_path}")

    if plan.shape[0] <= 0:
        raise SystemExit(f"unexpected {BENCHMARK_PREFIX} AdamW row count: {plan.shape[0]}")
    if coverage.shape[0] != plan.shape[0]:
        raise SystemExit("D24 AdamW coverage manifest row count mismatch")
    if chunks.shape[0] < plan.shape[0]:
        raise SystemExit("D24 AdamW chunk plan does not cover every row")
    if chunk_coverage.shape[0] != chunks.shape[0]:
        raise SystemExit("D24 AdamW chunk coverage row count mismatch")
    if not np.array_equal(coverage[:, 0], plan[:, 0]):
        raise SystemExit("D24 AdamW coverage manifest ordinal mismatch")
    if not np.array_equal(coverage[:, 1], plan[:, 1]):
        raise SystemExit("D24 AdamW coverage manifest topology mismatch")
    if not np.array_equal(coverage[:, 2], plan[:, 3]):
        raise SystemExit("D24 AdamW coverage manifest kind mismatch")
    if not np.array_equal(coverage[:, 4], plan[:, 9]):
        raise SystemExit("D24 AdamW coverage manifest value count mismatch")
    if not np.all(coverage[:, 5] + coverage[:, 6] + coverage[:, 7] == coverage[:, 4]):
        raise SystemExit("D24 AdamW coverage manifest accounting mismatch")
    if not np.array_equal(chunks[:, 0], np.arange(chunks.shape[0])):
        raise SystemExit("D24 AdamW chunk ordinals mismatch")
    if not np.all(chunks[:, 1] >= 0) or not np.all(chunks[:, 1] < plan.shape[0]):
        raise SystemExit("D24 AdamW chunk row index out of range")
    if not np.array_equal(chunks[:, 2], plan[chunks[:, 1], 1]):
        raise SystemExit("D24 AdamW chunk topology mismatch")
    if not np.array_equal(chunks[:, 3], plan[chunks[:, 1], 3]):
        raise SystemExit("D24 AdamW chunk kind mismatch")
    if not np.array_equal(chunks[:, 4], plan[chunks[:, 1], 4]):
        raise SystemExit("D24 AdamW chunk layer mismatch")
    if not np.array_equal(chunks[:, 12], plan[chunks[:, 1], 12]):
        raise SystemExit("D24 AdamW chunk optimizer group mismatch")
    if not np.all(chunks[:, 6] > 0):
        raise SystemExit("D24 AdamW chunk value counts must be positive")
    if not np.all(chunks[:, 5] + chunks[:, 6] <= plan[chunks[:, 1], 9]):
        raise SystemExit("D24 AdamW chunk range exceeds row")
    if not np.array_equal(chunk_coverage[:, 0], chunks[:, 0]):
        raise SystemExit("D24 AdamW chunk coverage ordinal mismatch")
    if not np.array_equal(chunk_coverage[:, 1], chunks[:, 1]):
        raise SystemExit("D24 AdamW chunk coverage AdamW row mismatch")
    if not np.array_equal(chunk_coverage[:, 2], chunks[:, 2]):
        raise SystemExit("D24 AdamW chunk coverage topology mismatch")
    if not np.array_equal(chunk_coverage[:, 3], chunks[:, 3]):
        raise SystemExit("D24 AdamW chunk coverage kind mismatch")
    if not np.array_equal(chunk_coverage[:, 4], chunks[:, 4]):
        raise SystemExit("D24 AdamW chunk coverage layer mismatch")
    if not np.array_equal(chunk_coverage[:, 5], chunks[:, 5]):
        raise SystemExit("D24 AdamW chunk coverage value offset mismatch")
    if not np.array_equal(chunk_coverage[:, 6], chunks[:, 6]):
        raise SystemExit("D24 AdamW chunk coverage value count mismatch")
    if not np.all(
        chunk_coverage[:, 7] + chunk_coverage[:, 8] + chunk_coverage[:, 9]
        == chunk_coverage[:, 6]
    ):
        raise SystemExit("D24 AdamW chunk coverage accounting mismatch")
    row_real = np.bincount(
        chunk_coverage[:, 1],
        weights=chunk_coverage[:, 7],
        minlength=plan.shape[0],
    ).astype(np.int64)
    row_zero = np.bincount(
        chunk_coverage[:, 1],
        weights=chunk_coverage[:, 8],
        minlength=plan.shape[0],
    ).astype(np.int64)
    row_fixture = np.bincount(
        chunk_coverage[:, 1],
        weights=chunk_coverage[:, 9],
        minlength=plan.shape[0],
    ).astype(np.int64)
    if not np.array_equal(row_real, coverage[:, 5]):
        raise SystemExit("D24 AdamW chunk coverage real totals mismatch")
    if not np.array_equal(row_zero, coverage[:, 6]):
        raise SystemExit("D24 AdamW chunk coverage zero totals mismatch")
    if not np.array_equal(row_fixture, coverage[:, 7]):
        raise SystemExit("D24 AdamW chunk coverage fixture totals mismatch")
    if int(coverage[:, 7].sum()) != 0:
        raise SystemExit("D24 AdamW coverage still contains fixture-backed values")
    if int(np.count_nonzero(chunk_coverage[:, 9] == chunk_coverage[:, 6])) != 0:
        raise SystemExit("D24 AdamW chunk coverage still contains fixture-only chunks")
    expected_kind_coverage = []
    for kind_id in sorted(set(int(row[2]) for row in coverage)):
        row_subset = coverage[coverage[:, 2] == kind_id]
        chunk_subset = chunk_coverage[chunk_coverage[:, 3] == kind_id]
        expected_kind_coverage.append(
            [
                kind_id,
                int(row_subset.shape[0]),
                int(row_subset[:, 4].sum()),
                int(row_subset[:, 5].sum()),
                int(row_subset[:, 6].sum()),
                int(row_subset[:, 7].sum()),
                int(np.count_nonzero(row_subset[:, 5])),
                int(np.count_nonzero(row_subset[:, 6])),
                int(np.count_nonzero(row_subset[:, 7])),
                int(chunk_subset.shape[0]),
                int(np.count_nonzero(chunk_subset[:, 7])),
                int(np.count_nonzero(chunk_subset[:, 8])),
                int(np.count_nonzero(chunk_subset[:, 9])),
            ]
        )
    expected_kind_coverage = np.asarray(expected_kind_coverage, dtype=np.int64)
    if not np.array_equal(kind_coverage, expected_kind_coverage):
        raise SystemExit("D24 AdamW by-kind coverage summary mismatch")
    for byte_col, plan_col in ((7, 5), (8, 6), (9, 7), (10, 8)):
        expected_byte_offsets = plan[chunks[:, 1], plan_col] + chunks[:, 5] * 4
        if not np.array_equal(chunks[:, byte_col], expected_byte_offsets):
            raise SystemExit("D24 AdamW chunk byte offset mismatch")
    expected_summary = np.column_stack(
        [
            chunks[:, 0],
            chunks[:, 1],
            chunks[:, 2],
            chunks[:, 12],
            chunks[:, 5],
            chunks[:, 6],
            chunks[:, 11],
        ]
    )
    if MANIFEST_ONLY:
        print(
            f"{BENCHMARK_PREFIX} AdamW manifest checks passed; "
            f"rows={plan.shape[0]} chunks={chunks.shape[0]} "
            f"kind_rows={kind_coverage.shape[0]} depth={depth} "
            f"model_dim={model_dim} contributions={contribution_scales.shape[0]}"
        )
        return
    summary = np.fromfile(
        ROOT / "d24_adamw_summary_i64.bin", dtype=np.int64
    ).reshape(-1, SUMMARY_FIELDS)
    if summary.shape[0] != chunks.shape[0]:
        raise SystemExit("D24 AdamW summary chunk count mismatch")
    if not np.array_equal(summary, expected_summary):
        raise SystemExit(
            f"D24 AdamW summary mismatch: got={summary.tolist()} "
            f"expected={expected_summary.tolist()}"
        )
    expected_output_values = int(np.max(chunks[:, 11] + chunks[:, 6]))
    actual_param = read_output_vector(
        "d24_adamw_param_gpu_f32.bin", expected_output_values
    )
    actual_first = read_output_vector(
        "d24_adamw_first_gpu_f32.bin", expected_output_values
    )
    actual_second = read_output_vector(
        "d24_adamw_second_gpu_f32.bin", expected_output_values
    )
    expected_parameter_size = int(np.max(plan[:, 5] + plan[:, 9] * 4))
    if parameter_path.stat().st_size != expected_parameter_size:
        raise SystemExit(
            f"D24 AdamW parameter source size mismatch: "
            f"{parameter_path.stat().st_size} != {expected_parameter_size}"
        )
    expected_gradient_size = int(np.max(plan[:, 6] + plan[:, 9] * 4))
    if gradient_path.stat().st_size != expected_gradient_size:
        raise SystemExit(
            f"D24 AdamW gradient size mismatch: "
            f"{gradient_path.stat().st_size} != {expected_gradient_size}"
        )

    expected_param = []
    expected_first = []
    expected_second = []
    expected_grad = []
    real_scalar_rows = 0
    real_wte_rows = 0
    real_lm_head_rows = 0
    real_value_embed_rows = 0
    zero_sampled_chunks = 0
    for ordinal, row in enumerate(plan):
        coverage_row = coverage[ordinal]
        source_grad = gradient_source(
            coverage_row,
            seed_grad,
            transition_scalars,
            x0_gradient,
            value_stream_gradient,
            lm_head_gradient,
            model_dim,
        )
        if int(coverage_row[8]) == ADAMW_COVERAGE_TRANSITION_SCALAR:
            if int(coverage_row[9]) != ADAMW_SOURCE_TRANSITION_SCALARS:
                raise SystemExit("D24 AdamW transition coverage source mismatch")
            expected_column = 0 if int(row[3]) == KIND_RESID_LAMBDAS else 1
            if int(coverage_row[10]) != expected_column:
                raise SystemExit("D24 AdamW transition coverage column mismatch")
            if int(coverage_row[11]) != 1 or int(coverage_row[12]) != transition_count:
                raise SystemExit("D24 AdamW transition coverage range mismatch")
            if int(coverage_row[5]) != transition_count or int(coverage_row[6]) != 1:
                raise SystemExit("D24 AdamW transition coverage counts mismatch")
            if source_grad[0] != np.float32(0.0):
                raise SystemExit("D24 AdamW scalar row did not zero unused lambda slot 0")
            if np.array_equal(
                source_grad[1 : transition_count + 1],
                seed_grad[1 : transition_count + 1],
            ):
                raise SystemExit("D24 AdamW scalar row did not consume real transition gradients")
            real_scalar_rows += 1
        elif int(coverage_row[8]) == ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE:
            if int(row[3]) != KIND_WTE:
                raise SystemExit("D24 AdamW x0 embedding coverage kind mismatch")
            if int(coverage_row[9]) != ADAMW_SOURCE_BACKWARD_X0:
                raise SystemExit("D24 AdamW x0 embedding coverage source mismatch")
            if int(coverage_row[10]) != 0 or int(coverage_row[11]) != 0:
                raise SystemExit("D24 AdamW x0 embedding coverage range mismatch")
            if (
                int(coverage_row[12]) != bounded_sample_values
                or int(coverage_row[5]) != bounded_sample_values
            ):
                raise SystemExit("D24 AdamW x0 embedding coverage count mismatch")
            if np.array_equal(
                source_grad[:bounded_sample_values],
                seed_grad[:bounded_sample_values],
            ):
                raise SystemExit("D24 AdamW WTE row did not consume x0 gradient")
            real_wte_rows += 1
        elif int(coverage_row[8]) == ADAMW_COVERAGE_LM_HEAD_SAMPLE:
            if int(row[3]) != KIND_LM_HEAD:
                raise SystemExit("D24 AdamW lm-head coverage kind mismatch")
            if int(coverage_row[9]) != ADAMW_SOURCE_BACKWARD_LM_HEAD:
                raise SystemExit("D24 AdamW lm-head coverage source mismatch")
            if int(coverage_row[10]) != 0 or int(coverage_row[11]) != 0:
                raise SystemExit("D24 AdamW lm-head coverage range mismatch")
            if (
                int(coverage_row[12]) != int(row[9])
                or int(coverage_row[5]) != int(row[9])
                or lm_head_gradient.size != int(row[9])
            ):
                raise SystemExit("D24 AdamW lm-head coverage count mismatch")
            sample_count = min(seed_grad.size, int(row[9]))
            if np.array_equal(
                source_grad[:sample_count],
                seed_grad[:sample_count],
            ):
                raise SystemExit("D24 AdamW lm-head row did not consume lm-head gradient")
            real_lm_head_rows += 1
        elif int(coverage_row[8]) == ADAMW_COVERAGE_VALUE_STREAM_SAMPLE:
            if int(row[3]) != KIND_VALUE_EMBED:
                raise SystemExit("D24 AdamW value-stream coverage kind mismatch")
            if int(coverage_row[10]) != int(row[4]):
                raise SystemExit("D24 AdamW value-stream coverage layer mismatch")
            if int(coverage_row[9]) != ADAMW_SOURCE_BACKWARD_VALUE_STREAM:
                raise SystemExit("D24 AdamW value-stream coverage source mismatch")
            if int(coverage_row[11]) != 0:
                raise SystemExit("D24 AdamW value-stream coverage range mismatch")
            if (
                int(coverage_row[12]) != bounded_sample_values
                or int(coverage_row[5]) != bounded_sample_values
            ):
                raise SystemExit("D24 AdamW value-stream coverage count mismatch")
            if np.array_equal(source_grad[:SAMPLES], seed_grad[:SAMPLES]):
                raise SystemExit("D24 AdamW value-embed row did not consume value stream gradient")
            real_value_embed_rows += 1
        elif not (
            int(coverage_row[7]) == int(coverage_row[4])
            or (
                int(coverage_row[6]) == int(coverage_row[4])
                and int(coverage_row[7]) == 0
            )
        ):
            raise SystemExit(
                "D24 AdamW non-transition row must be fixture- or zero-backed"
        )

    for chunk in chunks:
        adamw_ordinal = int(chunk[1])
        row = plan[adamw_ordinal]
        coverage_row = coverage[adamw_ordinal]
        chunk_coverage_row = chunk_coverage[int(chunk[0])]
        group_id = int(chunk[12])
        sample_count = int(chunk[6])
        source_grad = gradient_source(
            coverage_row,
            seed_grad,
            transition_scalars,
            x0_gradient,
            value_stream_gradient,
            lm_head_gradient,
            model_dim,
            value_offset=int(chunk[5]),
            sample_count=sample_count,
        )
        reduced_grad = reduced_reference(source_grad, contribution_scales)
        if carried_checkpoint_path is None:
            initial_param = seed_param[:sample_count]
            initial_first = None
            initial_second = None
        else:
            initial_param = read_slice(carried_checkpoint_path, chunk[7], sample_count)
            initial_first = read_slice(carried_checkpoint_path, chunk[9], sample_count)
            initial_second = read_slice(carried_checkpoint_path, chunk[10], sample_count)
        param, first, second = adamw_reference(
            initial_param,
            reduced_grad,
            schedule_row[group_id],
            first_in=initial_first,
            second_in=initial_second,
        )
        expected_param.append(param)
        expected_first.append(first)
        expected_second.append(second)
        expected_grad.append(reduced_grad)
        zero_count = int(chunk_coverage_row[8])
        if zero_count > 0:
            chunk_start = int(chunk[5])
            source_stop = int(coverage_row[11]) + int(coverage_row[12])
            zero_start = 0
            zero_stop = int(coverage_row[6])
            if int(coverage_row[8]) in (
                ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE,
                ADAMW_COVERAGE_VALUE_STREAM_SAMPLE,
            ):
                zero_start = source_stop
                zero_stop = zero_start + int(coverage_row[6])
            overlap_start = max(chunk_start, zero_start)
            overlap_stop = min(chunk_start + sample_count, zero_stop)
            if overlap_stop - overlap_start != zero_count:
                raise SystemExit("D24 AdamW chunk zero-backed range accounting mismatch")
            require_zero_samples(
                gradient_path,
                int(chunk[8]) + (overlap_start - chunk_start) * 4,
                zero_count,
                f"D24 AdamW zero-backed gradient chunk {int(chunk[0])}",
            )
            zero_sampled_chunks += 1

    param_max = 0.0
    first_max = 0.0
    second_max = 0.0
    for chunk in chunks:
        chunk_ordinal = int(chunk[0])
        sample_count = int(chunk[6])
        start = int(chunk[11])
        stop = start + sample_count
        param_max = max(
            param_max,
            require_close(
                f"D24 AdamW bounded parameter chunk {chunk_ordinal}",
                actual_param[start:stop],
                expected_param[chunk_ordinal],
                verbose=False,
            ),
        )
        first_max = max(
            first_max,
            require_close(
                f"D24 AdamW bounded first chunk {chunk_ordinal}",
                actual_first[start:stop],
                expected_first[chunk_ordinal],
                verbose=False,
            ),
        )
        second_max = max(
            second_max,
            require_close(
                f"D24 AdamW bounded second chunk {chunk_ordinal}",
                actual_second[start:stop],
                expected_second[chunk_ordinal],
                verbose=False,
            ),
        )
    print(f"D24 AdamW bounded parameters: max_abs={param_max:.3e}")
    print(f"D24 AdamW bounded first moment: max_abs={first_max:.3e}")
    print(f"D24 AdamW bounded second moment: max_abs={second_max:.3e}")
    expected_checkpoint_size = int(np.max(plan[:, 8] + plan[:, 9] * 4))
    if checkpoint_path.stat().st_size != expected_checkpoint_size:
        raise SystemExit(
            f"D24 AdamW checkpoint size mismatch: "
            f"{checkpoint_path.stat().st_size} != {expected_checkpoint_size}"
        )
    for chunk in chunks:
        chunk_ordinal = int(chunk[0])
        ordinal = int(chunk[1])
        sample_count = int(chunk[6])
        persisted_source = read_slice(parameter_path, chunk[7], sample_count)
        expected_source = (
            seed_param[:sample_count]
            if carried_checkpoint_path is None
            else read_slice(carried_checkpoint_path, chunk[7], sample_count)
        )
        require_close(
            f"D24 AdamW persisted source chunk {chunk_ordinal}",
            persisted_source,
            expected_source,
            verbose=False,
        )
        persisted_grad = read_slice(gradient_path, chunk[8], sample_count)
        require_close(
            f"D24 AdamW persisted gradient chunk {chunk_ordinal}",
            persisted_grad,
            expected_grad[chunk_ordinal],
            verbose=False,
        )
        persisted_param = read_slice(checkpoint_path, chunk[7], sample_count)
        persisted_first = read_slice(checkpoint_path, chunk[9], sample_count)
        persisted_second = read_slice(checkpoint_path, chunk[10], sample_count)
        require_close(
            f"D24 AdamW persisted parameter chunk {chunk_ordinal}",
            persisted_param,
            expected_param[chunk_ordinal],
            verbose=False,
        )
        require_close(
            f"D24 AdamW persisted first chunk {chunk_ordinal}",
            persisted_first,
            expected_first[chunk_ordinal],
            verbose=False,
        )
        require_close(
            f"D24 AdamW persisted second chunk {chunk_ordinal}",
            persisted_second,
            expected_second[chunk_ordinal],
            verbose=False,
        )
    if len(set(int(row[3]) for row in summary)) != 6:
        raise SystemExit("D24 AdamW dispatch did not cover all six AdamW groups")
    if real_scalar_rows != 2:
        raise SystemExit(f"unexpected real scalar AdamW rows: {real_scalar_rows}")
    if real_wte_rows != 1:
        raise SystemExit(f"unexpected real WTE AdamW rows: {real_wte_rows}")
    if real_lm_head_rows != 1:
        raise SystemExit(f"unexpected real lm-head AdamW rows: {real_lm_head_rows}")
    expected_value_embed_rows = int(np.sum(plan[:, 3] == KIND_VALUE_EMBED))
    if real_value_embed_rows != expected_value_embed_rows:
        raise SystemExit(
            f"unexpected real value-embed AdamW rows: {real_value_embed_rows}"
        )
    print(
        "D24 AdamW bounded optimizer checks passed; "
        f"profile={BENCHMARK_PREFIX} rows={plan.shape[0]} chunks={chunks.shape[0]} samples={SAMPLES} "
        f"kind_rows={kind_coverage.shape[0]} "
        f"output_values={expected_output_values} parameter_bytes={expected_parameter_size} "
        f"gradient_bytes={expected_gradient_size} "
        f"checkpoint_bytes={expected_checkpoint_size} "
        f"zero_sampled_chunks={zero_sampled_chunks} "
        f"real_scalar_rows={real_scalar_rows} real_wte_rows={real_wte_rows} "
        f"real_lm_head_rows={real_lm_head_rows} "
        f"real_value_embed_rows={real_value_embed_rows}"
    )


if __name__ == "__main__":
    main()
