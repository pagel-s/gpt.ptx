from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ADAMW_BOUNDED_SAMPLE_VALUES,
    ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES,
    ADAMW_COVERAGE_TRANSITION_SCALAR,
    ADAMW_COVERAGE_LM_HEAD_SAMPLE,
    ADAMW_COVERAGE_VALUE_STREAM_SAMPLE,
    ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE,
    ADAMW_SOURCE_BACKWARD_LM_HEAD,
    ADAMW_SOURCE_BACKWARD_X0,
    ADAMW_SOURCE_BACKWARD_VALUE_STREAM,
    ADAMW_SOURCE_TRANSITION_SCALARS,
    D24_ADAMW_CHUNK_COVERAGE_FIELDS,
    D24_ADAMW_CHUNK_PLAN_FIELDS,
    D24_ADAMW_GRADIENT_COVERAGE_FIELDS,
    D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS,
    D24_ADAMW_KIND_COVERAGE_FIELDS,
    D24_ADAMW_PLAN_FIELDS,
    D24_GRADIENT_REDUCTION_PLAN_FIELDS,
    D24_MUON_GATE_PLAN_FIELDS,
    OPTIMIZER_ADAMW,
    OPTIMIZER_GROUP_FIELDS,
    OPTIMIZER_MUON,
    OPTIMIZER_SCHEDULE_FIELDS,
    OPTIMIZER_STATE_INDEX_FIELDS,
    TOPOLOGY_ROW_FIELDS,
)
from gen_muon_training_step import reference as muon_reference


ROOT = Path("tests/benchmark_schedule")
GROUPS = 10
KIND_RESID_LAMBDAS = 10
KIND_X0_LAMBDAS = 11
KIND_WTE = 0
KIND_LM_HEAD = 1
KIND_VALUE_EMBED = 9
TRANSITION_COUNT = 23
MUON_GATE_ROWS = 12


def read_i64(name, fields):
    return np.fromfile(ROOT / name, dtype=np.int64).reshape(-1, len(fields))


def read_f32(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def expected_sparse_size(offsets, counts):
    return int(np.max(offsets + counts * 4))


def read_slice(path, byte_offset, count):
    with path.open("rb") as handle:
        handle.seek(int(byte_offset))
        data = handle.read(int(count) * 4)
    require(len(data) == int(count) * 4, f"short read from {path}")
    return np.frombuffer(data, dtype=np.float32).copy()


def require_zero_samples(path, byte_offset, count, name):
    count = int(count)
    if count <= 0:
        return
    sample_count = min(16, count)
    head = read_slice(path, byte_offset, sample_count)
    require(np.all(head == np.float32(0.0)), f"{name} head is not zero-backed")
    if count > sample_count:
        tail_offset = int(byte_offset) + (count - sample_count) * 4
        tail = read_slice(path, tail_offset, sample_count)
        require(np.all(tail == np.float32(0.0)), f"{name} tail is not zero-backed")


def reduced_reference(values, scales):
    result = np.zeros_like(values)
    divisor = np.float32(len(scales))
    for scale in scales:
        contribution = np.float32(values * scale)
        result = np.float32(result + np.float32(contribution / divisor))
    return result


def require_close(name, actual, expected, atol, rtol):
    require(actual.shape == expected.shape, f"{name} shape mismatch")
    require(np.all(np.isfinite(actual)), f"{name} contains non-finite values")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        index = np.unravel_index(np.argmax(np.abs(actual - expected)), actual.shape)
        raise SystemExit(
            f"{name} mismatch at {index}: "
            f"actual={actual[index]} expected={expected[index]} "
            f"max_abs={np.max(np.abs(actual - expected))}"
        )


def check_muon_gate_semantics(gate_plan, schedule, source_path, gradient_path, checkpoint_path):
    require(gate_plan.shape[0] == MUON_GATE_ROWS, "unexpected Muon gate row count")
    gpu_param = read_f32("d24_muon_gate_param_gpu_f32.bin").reshape(MUON_GATE_ROWS, 12, 12)
    gpu_momentum = read_f32("d24_muon_gate_momentum_gpu_f32.bin").reshape(MUON_GATE_ROWS, 12, 12)
    gpu_second = read_f32("d24_muon_gate_second_gpu_f32.bin").reshape(MUON_GATE_ROWS, 12, 1)
    gpu_update = read_f32("d24_muon_gate_update_gpu_f32.bin").reshape(MUON_GATE_ROWS, 12, 12)
    for ordinal, row in enumerate(gate_plan):
        m, n = int(row[10]), int(row[11])
        require((m, n) == (12, 12), f"unexpected Muon gate shape at row {ordinal}")
        lr, momentum, beta2, _, weight_decay, _, _ = schedule[0, int(row[12])]
        param = read_slice(source_path, row[4], m * n).reshape(m, n)
        grad = read_slice(gradient_path, row[5], m * n).reshape(m, n)
        expected_param, expected_momentum, expected_second, expected_update = muon_reference(
            param,
            grad,
            np.zeros_like(param),
            np.zeros((m, 1), dtype=np.float32),
            momentum=momentum,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
        )
        require_close(
            f"Muon gate parameter row {ordinal}",
            gpu_param[ordinal],
            expected_param,
            4e-6,
            4e-5,
        )
        require_close(
            f"Muon gate momentum row {ordinal}",
            gpu_momentum[ordinal],
            expected_momentum,
            0,
            0,
        )
        require_close(
            f"Muon gate factored second row {ordinal}",
            gpu_second[ordinal],
            expected_second,
            4e-6,
            4e-5,
        )
        require_close(
            f"Muon gate update row {ordinal}",
            gpu_update[ordinal],
            expected_update,
            4e-5,
            3e-4,
        )
        persisted_param = read_slice(checkpoint_path, row[5], m * n).reshape(m, n)
        persisted_momentum = read_slice(checkpoint_path, row[6], m * n).reshape(m, n)
        persisted_second = read_slice(checkpoint_path, row[7], m).reshape(m, 1)
        require(np.array_equal(persisted_param, gpu_param[ordinal]), f"Muon gate persisted parameter row {ordinal} mismatch")
        require(np.array_equal(persisted_momentum, gpu_momentum[ordinal]), f"Muon gate persisted momentum row {ordinal} mismatch")
        require(np.array_equal(persisted_second, gpu_second[ordinal]), f"Muon gate persisted second row {ordinal} mismatch")


def check_muon_checkpoint_samples(muon_plan, schedule, source_path, gradient_path, checkpoint_path):
    for ordinal, row in enumerate(muon_plan):
        count = int(row[8])
        factor_count = int(row[9])
        sample_count = min(16, count)
        param_before = read_slice(source_path, row[4], sample_count)
        grad = read_slice(gradient_path, row[5], sample_count)
        param_after = read_slice(checkpoint_path, row[5], sample_count)
        momentum_after = read_slice(checkpoint_path, row[6], sample_count)
        factor_after = read_slice(checkpoint_path, row[7], factor_count)
        momentum = np.float32(schedule[0, int(row[12]), 1])
        require(count == int(row[10] * row[11]), f"Muon matrix value count mismatch at row {ordinal}")
        require(np.all(np.isfinite(param_after)), f"Muon matrix parameter row {ordinal} contains non-finite values")
        require(
            not np.array_equal(param_after, param_before),
            f"Muon matrix parameter row {ordinal} was not updated",
        )
        require_close(
            f"Muon matrix momentum sample row {ordinal}",
            momentum_after,
            grad * (np.float32(1.0) - momentum),
            0,
            2e-7,
        )
        require(
            factor_after.size == factor_count
            and np.all(np.isfinite(factor_after))
            and np.all(factor_after >= 0),
            f"Muon matrix factored second row {ordinal} is invalid",
        )


def main():
    topology = read_i64("nanochat_d24_speedrun_topology_rows_i64.bin", TOPOLOGY_ROW_FIELDS)
    groups = read_i64(
        "nanochat_d24_speedrun_optimizer_group_index_i64.bin",
        OPTIMIZER_GROUP_FIELDS,
    )
    state = read_i64(
        "nanochat_d24_speedrun_optimizer_state_index_i64.bin",
        OPTIMIZER_STATE_INDEX_FIELDS,
    )
    muon = read_i64(
        "nanochat_d24_speedrun_muon_matrix_plan_i64.bin",
        D24_MUON_GATE_PLAN_FIELDS,
    )
    muon_gate = read_i64(
        "nanochat_d24_speedrun_muon_gate_plan_i64.bin",
        D24_MUON_GATE_PLAN_FIELDS,
    )
    adamw = read_i64(
        "nanochat_d24_speedrun_adamw_plan_i64.bin",
        D24_ADAMW_PLAN_FIELDS,
    )
    adamw_coverage = read_i64(
        "nanochat_d24_speedrun_adamw_gradient_coverage_i64.bin",
        D24_ADAMW_GRADIENT_COVERAGE_FIELDS,
    )
    adamw_chunks = read_i64(
        "nanochat_d24_speedrun_adamw_chunk_plan_i64.bin",
        D24_ADAMW_CHUNK_PLAN_FIELDS,
    )
    adamw_chunk_coverage = read_i64(
        "nanochat_d24_speedrun_adamw_chunk_coverage_i64.bin",
        D24_ADAMW_CHUNK_COVERAGE_FIELDS,
    )
    adamw_kind_coverage = read_i64(
        "nanochat_d24_speedrun_adamw_kind_coverage_i64.bin",
        D24_ADAMW_KIND_COVERAGE_FIELDS,
    )
    matrix_reduction = read_i64(
        "nanochat_d24_speedrun_gradient_reduction_plan_i64.bin",
        D24_GRADIENT_REDUCTION_PLAN_FIELDS,
    )
    adamw_reduction = read_i64(
        "nanochat_d24_speedrun_adamw_gradient_reduction_plan_i64.bin",
        D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS,
    )
    schedule = read_f32("nanochat_d24_speedrun_optimizer_schedule_f32.bin")

    require(groups.shape == (GROUPS, len(OPTIMIZER_GROUP_FIELDS)), "bad optimizer group shape")
    require(np.array_equal(groups[:, 0], np.arange(GROUPS)), "optimizer groups are not contiguous")
    require(np.all(groups[:6, 1] == OPTIMIZER_ADAMW), "first six optimizer groups must be AdamW")
    require(np.all(groups[6:, 1] == OPTIMIZER_MUON), "last four optimizer groups must be Muon")
    require(
        schedule.size % (GROUPS * len(OPTIMIZER_SCHEDULE_FIELDS)) == 0,
        "optimizer schedule has bad shape",
    )
    schedule = schedule.reshape(-1, GROUPS, len(OPTIMIZER_SCHEDULE_FIELDS))

    group_kind_by_id = {int(row[0]): int(row[1]) for row in groups}
    topology_groups = topology[:, 3].astype(np.int64)
    expected_adamw = {
        idx for idx, group_id in enumerate(topology_groups)
        if group_kind_by_id[int(group_id)] == OPTIMIZER_ADAMW
    }
    expected_muon = {
        idx for idx, group_id in enumerate(topology_groups)
        if group_kind_by_id[int(group_id)] == OPTIMIZER_MUON
    }
    adamw_topology = set(int(row[1]) for row in adamw)
    muon_topology = set(int(row[2]) for row in muon)

    require(adamw_topology == expected_adamw, "AdamW plan does not cover exactly the AdamW topology rows")
    require(muon_topology == expected_muon, "Muon plan does not cover exactly the Muon topology rows")
    require(adamw_topology.isdisjoint(muon_topology), "AdamW and Muon plans overlap")
    require(
        adamw_topology | muon_topology == set(range(topology.shape[0])),
        "mixed optimizer plans do not cover all topology rows",
    )

    require(adamw.shape[0] == 19, "unexpected D24 AdamW row count")
    require(adamw_coverage.shape[0] == adamw.shape[0], "unexpected D24 AdamW coverage row count")
    require(np.array_equal(adamw_coverage[:, 0], adamw[:, 0]), "AdamW coverage ordinal mismatch")
    require(np.array_equal(adamw_coverage[:, 1], adamw[:, 1]), "AdamW coverage topology mismatch")
    require(np.array_equal(adamw_coverage[:, 2], adamw[:, 3]), "AdamW coverage kind mismatch")
    require(np.array_equal(adamw_coverage[:, 4], adamw[:, 9]), "AdamW coverage value count mismatch")
    require(
        np.all(adamw_coverage[:, 5] + adamw_coverage[:, 6] + adamw_coverage[:, 7] == adamw_coverage[:, 4]),
        "AdamW coverage accounting mismatch",
    )
    require(adamw_chunks.shape[0] > adamw.shape[0], "AdamW chunk plan did not split bounded rows")
    require(
        adamw_chunk_coverage.shape[0] == adamw_chunks.shape[0],
        "AdamW chunk coverage row count mismatch",
    )
    require(np.array_equal(adamw_chunk_coverage[:, 0], adamw_chunks[:, 0]), "AdamW chunk coverage ordinal mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 1], adamw_chunks[:, 1]), "AdamW chunk coverage row mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 2], adamw_chunks[:, 2]), "AdamW chunk coverage topology mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 3], adamw_chunks[:, 3]), "AdamW chunk coverage kind mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 4], adamw_chunks[:, 4]), "AdamW chunk coverage layer mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 5], adamw_chunks[:, 5]), "AdamW chunk coverage offset mismatch")
    require(np.array_equal(adamw_chunk_coverage[:, 6], adamw_chunks[:, 6]), "AdamW chunk coverage value count mismatch")
    require(
        np.all(
            adamw_chunk_coverage[:, 7]
            + adamw_chunk_coverage[:, 8]
            + adamw_chunk_coverage[:, 9]
            == adamw_chunk_coverage[:, 6]
        ),
        "AdamW chunk coverage accounting mismatch",
    )
    chunk_real = np.zeros(adamw.shape[0], dtype=np.int64)
    chunk_zero = np.zeros(adamw.shape[0], dtype=np.int64)
    chunk_fixture = np.zeros(adamw.shape[0], dtype=np.int64)
    for chunk_row in adamw_chunk_coverage:
        row_idx = int(chunk_row[1])
        chunk_real[row_idx] += int(chunk_row[7])
        chunk_zero[row_idx] += int(chunk_row[8])
        chunk_fixture[row_idx] += int(chunk_row[9])
    require(np.array_equal(chunk_real, adamw_coverage[:, 5]), "AdamW chunk real totals mismatch")
    require(np.array_equal(chunk_zero, adamw_coverage[:, 6]), "AdamW chunk zero totals mismatch")
    require(np.array_equal(chunk_fixture, adamw_coverage[:, 7]), "AdamW chunk fixture totals mismatch")
    adamw_real_values = int(adamw_coverage[:, 5].sum())
    adamw_zero_values = int(adamw_coverage[:, 6].sum())
    adamw_fixture_values = int(adamw_coverage[:, 7].sum())
    adamw_output_values = int(np.max(adamw_chunks[:, 11] + adamw_chunks[:, 6]))
    real_chunks = int(np.count_nonzero(adamw_chunk_coverage[:, 7]))
    fixture_only_chunks = int(
        np.count_nonzero(adamw_chunk_coverage[:, 9] == adamw_chunk_coverage[:, 6])
    )
    require(adamw_output_values == int(np.sum(adamw[:, 9])), "AdamW chunk output coverage mismatch")
    require(
        adamw_real_values + adamw_zero_values + adamw_fixture_values == adamw_output_values,
        "AdamW value coverage totals do not span output values",
    )
    require(adamw_fixture_values == 0, "AdamW coverage still contains fixture-backed values")
    require(fixture_only_chunks == 0, "AdamW chunk coverage still contains fixture-only chunks")
    expected_kind_coverage = []
    for kind_id in sorted(set(int(row[2]) for row in adamw_coverage)):
        row_subset = adamw_coverage[adamw_coverage[:, 2] == kind_id]
        chunk_subset = adamw_chunk_coverage[adamw_chunk_coverage[:, 3] == kind_id]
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
    require(
        np.array_equal(adamw_kind_coverage, expected_kind_coverage),
        "AdamW by-kind coverage summary mismatch",
    )
    require(
        int(adamw_kind_coverage[:, 3].sum()) == adamw_real_values
        and int(adamw_kind_coverage[:, 4].sum()) == adamw_zero_values
        and int(adamw_kind_coverage[:, 5].sum()) == adamw_fixture_values,
        "AdamW by-kind coverage totals mismatch",
    )
    require(muon.shape[0] == 156, "unexpected D24 Muon row count")
    require(topology.shape[0] == adamw.shape[0] + muon.shape[0], "optimizer row total mismatch")
    require(set(int(row[12]) for row in adamw) == set(range(6)), "AdamW groups are not all covered")
    require(set(int(row[12]) for row in muon) == set(range(6, 10)), "Muon groups are not all covered")

    require(
        np.array_equal(matrix_reduction[:, 4], muon[:, 5])
        and np.array_equal(matrix_reduction[:, 5], muon[:, 8]),
        "matrix reduction plan is not aligned with Muon gradient inputs",
    )
    require(
        np.array_equal(adamw_reduction[:, 1], adamw[:, 0])
        and np.array_equal(adamw_reduction[:, 4], adamw[:, 6])
        and np.array_equal(adamw_reduction[:, 5], adamw[:, 9]),
        "AdamW reduction plan is not aligned with AdamW gradient inputs",
    )

    state_topology = state[:, 2].astype(np.int64)
    require(state.shape[0] == topology.shape[0] * 3, "optimizer state index row count mismatch")
    require(
        all(np.count_nonzero(state_topology == row_idx) == 3 for row_idx in range(topology.shape[0])),
        "each topology row must have three optimizer-state rows",
    )

    muon_checkpoint = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    adamw_checkpoint = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
    matrix_gradient = ROOT / "d24_frontier_reduced_parameter_grads_f32.bin"
    adamw_gradient = ROOT / "d24_adamw_reduced_parameter_grads_f32.bin"
    muon_parameter = ROOT / "nanochat_d24_speedrun_frontier_parameter_source_f32.bin"
    adamw_parameter = ROOT / "d24_adamw_parameter_source_f32.bin"
    contribution_scales = read_f32("nanochat_d24_speedrun_gradient_contribution_scales_f32.bin")
    transition_scalars = read_f32("d24_frontier_backward_all_transition_scalars_f32.bin").reshape(
        TRANSITION_COUNT, 2
    )
    x0_gradient = read_f32("d24_frontier_backward_x0_f32.bin").reshape(2, 1536)
    value_stream_gradient = read_f32(
        "d24_frontier_backward_all_value_stream_samples_f32.bin"
    ).reshape(24, 2 * 1536)
    lm_head_gradient = read_f32("d24_lm_head_weight_grad_sample_f32.bin")

    expected_matrix_gradient_size = expected_sparse_size(matrix_reduction[:, 4], matrix_reduction[:, 5])
    expected_adamw_gradient_size = expected_sparse_size(adamw[:, 6], adamw[:, 9])
    expected_adamw_parameter_size = expected_sparse_size(adamw[:, 5], adamw[:, 9])
    expected_adamw_checkpoint_size = int(np.max(adamw[:, 8] + adamw[:, 9] * 4))
    expected_muon_checkpoint_size = int(
        np.max(
            np.concatenate(
                [
                    muon[:, 5] + muon[:, 8] * 4,
                    muon[:, 6] + muon[:, 8] * 4,
                    muon[:, 7] + muon[:, 9] * 4,
                ]
            )
        )
    )

    require(matrix_gradient.stat().st_size == expected_matrix_gradient_size, "matrix reduced-gradient size mismatch")
    require(adamw_gradient.stat().st_size == expected_adamw_gradient_size, "AdamW reduced-gradient size mismatch")
    require(adamw_parameter.stat().st_size == expected_adamw_parameter_size, "AdamW parameter source size mismatch")
    require(muon_checkpoint.stat().st_size == expected_muon_checkpoint_size, "Muon optimizer checkpoint size mismatch")
    require(adamw_checkpoint.stat().st_size == expected_adamw_checkpoint_size, "AdamW optimizer checkpoint size mismatch")

    zero_sampled_chunks = 0
    for chunk_row, chunk_coverage_row in zip(adamw_chunks, adamw_chunk_coverage):
        zero_count = int(chunk_coverage_row[8])
        if zero_count == 0:
            continue
        coverage_row = adamw_coverage[int(chunk_row[1])]
        chunk_start = int(chunk_row[5])
        chunk_stop = chunk_start + int(chunk_row[6])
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
        overlap_stop = min(chunk_stop, zero_stop)
        require(
            overlap_stop - overlap_start == zero_count,
            "AdamW chunk zero-backed range accounting mismatch",
        )
        require_zero_samples(
            adamw_gradient,
            int(chunk_row[8]) + (overlap_start - chunk_start) * 4,
            zero_count,
            f"AdamW zero-backed gradient chunk {int(chunk_row[0])}",
        )
        zero_sampled_chunks += 1

    check_muon_checkpoint_samples(
        muon,
        schedule,
        muon_parameter,
        matrix_gradient,
        muon_checkpoint,
    )
    check_muon_gate_semantics(
        muon_gate,
        schedule,
        muon_parameter,
        matrix_gradient,
        muon_checkpoint,
    )

    real_scalar_rows = 0
    real_wte_rows = 0
    real_lm_head_rows = 0
    real_value_embed_rows = 0
    for ordinal, row in enumerate(adamw):
        kind_id = int(row[3])
        coverage_row = adamw_coverage[ordinal]
        if int(coverage_row[8]) != ADAMW_COVERAGE_TRANSITION_SCALAR:
            if int(coverage_row[8]) == ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE:
                require(kind_id == KIND_WTE, "AdamW x0 embedding coverage kind mismatch")
                require(
                    int(coverage_row[9]) == ADAMW_SOURCE_BACKWARD_X0,
                    "AdamW x0 embedding coverage source mismatch",
                )
                require(int(coverage_row[10]) == 0, "AdamW x0 embedding token row mismatch")
                require(int(coverage_row[11]) == 0, "AdamW x0 embedding offset mismatch")
                source_count = int(coverage_row[12])
                require(
                    source_count == ADAMW_BOUNDED_SAMPLE_VALUES,
                    "AdamW x0 embedding sample count mismatch",
                )
                source = read_f32("nanochat_d24_speedrun_adamw_seed_grad_f32.bin")
                source[:source_count] = x0_gradient.reshape(-1)[:source_count]
                expected = reduced_reference(source, contribution_scales)
                observed = read_slice(adamw_gradient, row[6], source_count)
                require(
                    np.allclose(
                        observed,
                        expected[:source_count],
                        atol=2e-7,
                        rtol=2e-6,
                    ),
                    "AdamW WTE x0 reduced-gradient semantics mismatch",
                )
                real_wte_rows += 1
                continue
            if int(coverage_row[8]) == ADAMW_COVERAGE_LM_HEAD_SAMPLE:
                require(kind_id == KIND_LM_HEAD, "AdamW lm-head coverage kind mismatch")
                require(
                    int(coverage_row[9]) == ADAMW_SOURCE_BACKWARD_LM_HEAD,
                    "AdamW lm-head coverage source mismatch",
                )
                require(int(coverage_row[10]) == 0, "AdamW lm-head source column mismatch")
                require(int(coverage_row[11]) == 0, "AdamW lm-head offset mismatch")
                source_count = int(coverage_row[12])
                require(
                    source_count == int(row[9]) and lm_head_gradient.size == source_count,
                    "AdamW lm-head sample count mismatch",
                )
                source = read_f32("nanochat_d24_speedrun_adamw_seed_grad_f32.bin")
                sample_count = min(source_count, source.size)
                source[:sample_count] = lm_head_gradient[:sample_count]
                expected = reduced_reference(source, contribution_scales)
                observed = read_slice(adamw_gradient, row[6], sample_count)
                require(
                    np.allclose(
                        observed,
                        expected[:sample_count],
                        atol=2e-7,
                        rtol=2e-6,
                    ),
                    "AdamW lm-head reduced-gradient semantics mismatch",
                )
                real_lm_head_rows += 1
                continue
            if int(coverage_row[8]) == ADAMW_COVERAGE_VALUE_STREAM_SAMPLE:
                require(kind_id == KIND_VALUE_EMBED, "AdamW value-stream coverage kind mismatch")
                require(
                    int(coverage_row[10]) == int(row[4]),
                    "AdamW value-stream coverage layer mismatch",
                )
                require(
                    int(coverage_row[9]) == ADAMW_SOURCE_BACKWARD_VALUE_STREAM,
                    "AdamW value-stream coverage source mismatch",
                )
                require(int(coverage_row[11]) == 0, "AdamW value-stream offset mismatch")
                source_count = int(coverage_row[12])
                require(
                    source_count == ADAMW_BOUNDED_SAMPLE_VALUES,
                    "AdamW value-stream sample count mismatch",
                )
                source = read_f32("nanochat_d24_speedrun_adamw_seed_grad_f32.bin")
                source[:source_count] = value_stream_gradient[int(row[4]), :source_count]
                expected = reduced_reference(source, contribution_scales)
                observed = read_slice(adamw_gradient, row[6], source_count)
                require(
                    np.allclose(
                        observed,
                        expected[:source_count],
                        atol=2e-7,
                        rtol=2e-6,
                    ),
                    "AdamW value-stream reduced-gradient semantics mismatch",
                )
                real_value_embed_rows += 1
                continue
            require(
                int(coverage_row[7]) == int(coverage_row[4])
                or (
                    int(coverage_row[6]) == int(coverage_row[4])
                    and int(coverage_row[7]) == 0
                ),
                "AdamW non-transition row must be fixture- or zero-backed",
            )
            continue
        require(kind_id in (KIND_RESID_LAMBDAS, KIND_X0_LAMBDAS), "AdamW transition coverage kind mismatch")
        require(int(coverage_row[9]) == ADAMW_SOURCE_TRANSITION_SCALARS, "AdamW transition coverage source mismatch")
        require(
            int(coverage_row[10]) == (0 if kind_id == KIND_RESID_LAMBDAS else 1),
            "AdamW transition coverage column mismatch",
        )
        require(int(coverage_row[11]) == 1, "AdamW transition coverage offset mismatch")
        require(int(coverage_row[12]) == TRANSITION_COUNT, "AdamW transition coverage count mismatch")
        source_column = int(coverage_row[10])
        source_offset = int(coverage_row[11])
        source_count = int(coverage_row[12])
        source = np.zeros(int(row[9]), dtype=np.float32)
        source[source_offset : source_offset + source_count] = transition_scalars[
            :source_count, source_column
        ]
        expected = reduced_reference(source, contribution_scales)
        observed = read_slice(adamw_gradient, row[6], int(row[9]))
        require(observed[0] == np.float32(0.0), "AdamW scalar lambda slot 0 is not zero")
        require(
            np.allclose(observed, expected, atol=2e-7, rtol=2e-6),
            "AdamW scalar reduced-gradient semantics mismatch",
        )
        real_scalar_rows += 1
    require(real_scalar_rows == 2, f"unexpected AdamW real scalar row count: {real_scalar_rows}")
    require(real_wte_rows == 1, f"unexpected AdamW real WTE row count: {real_wte_rows}")
    require(real_lm_head_rows == 1, f"unexpected AdamW real lm-head row count: {real_lm_head_rows}")
    expected_value_embed_rows = int(np.sum(adamw[:, 3] == KIND_VALUE_EMBED))
    require(
        real_value_embed_rows == expected_value_embed_rows,
        f"unexpected AdamW real value-embed row count: {real_value_embed_rows}",
    )

    print(
        "D24 mixed optimizer dispatch checks passed; "
        f"topology_rows={topology.shape[0]} muon_rows={muon.shape[0]} "
        f"adamw_rows={adamw.shape[0]} adamw_chunks={adamw_chunks.shape[0]} "
        f"adamw_kind_rows={adamw_kind_coverage.shape[0]} "
        f"schedule_steps={schedule.shape[0]} "
        f"matrix_gradient_bytes={expected_matrix_gradient_size} "
        f"adamw_gradient_bytes={expected_adamw_gradient_size} "
        f"adamw_output_values={adamw_output_values} "
        f"adamw_real_values={adamw_real_values} "
        f"adamw_zero_values={adamw_zero_values} "
        f"adamw_fixture_values={adamw_fixture_values} "
        f"adamw_real_chunks={real_chunks} "
        f"adamw_zero_sampled_chunks={zero_sampled_chunks} "
        f"adamw_fixture_only_chunks={fixture_only_chunks} "
        f"real_scalar_rows={real_scalar_rows} real_wte_rows={real_wte_rows} "
        f"real_lm_head_rows={real_lm_head_rows} "
        f"real_value_embed_rows={real_value_embed_rows}"
    )


if __name__ == "__main__":
    main()
