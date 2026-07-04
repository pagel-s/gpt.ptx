import os
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    D24_GRADIENT_SOURCE_KIND_FIXTURE,
    D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
    D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS,
    d24_gradient_contribution_materialization_plan,
)

ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
PLAN_FIELDS = 11
CONTRIBUTION_FIELDS = 8


def bench_file(suffix):
    return ROOT / f"{BENCHMARK_PREFIX}_{suffix}"


def read_slice(path, offset, count):
    return np.fromfile(path, np.float32, count=int(count), offset=int(offset))


def reduced_reference(source_values, contribution_rows, divisor):
    result = np.zeros_like(source_values[0])
    for values, contribution_row in zip(source_values, contribution_rows):
        scale = np.array([np.uint32(contribution_row[6])], dtype=np.uint32).view(
            np.float32
        )[0]
        contribution = np.float32(values * scale)
        result = np.float32(result + np.float32(contribution / np.float32(divisor)))
    return result


def main():
    plan = np.fromfile(
        bench_file("gradient_reduction_plan_i64.bin"), np.int64
    ).reshape(-1, PLAN_FIELDS)
    scales = np.fromfile(
        bench_file("gradient_contribution_scales_f32.bin"), np.float32
    )
    contribution_plan = np.fromfile(
        bench_file("gradient_contribution_plan_i64.bin"), np.int64
    ).reshape(-1, CONTRIBUTION_FIELDS)
    materialization_plan = np.fromfile(
        bench_file("gradient_contribution_materialization_i64.bin"),
        np.int64,
    ).reshape(-1, len(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS))
    source = ROOT / "d24_frontier_backward_contribution_sources_f32.bin"
    base = ROOT / "d24_frontier_backward_parameter_grads_f32.bin"
    reduced = ROOT / "d24_frontier_reduced_parameter_grads_f32.bin"
    if (
        plan.shape[0] <= 0
        or scales.shape != (contribution_plan.shape[0],)
        or contribution_plan.shape[1] != CONTRIBUTION_FIELDS
    ):
        raise SystemExit(
            "unexpected reduction fixture shape: "
            f"plan={plan.shape} scales={scales.shape} contributions={contribution_plan.shape}"
        )
    manifest_scales = contribution_plan[:, 6].astype(np.uint32).view(np.float32)
    if not np.array_equal(manifest_scales, scales):
        raise SystemExit("contribution manifest scale bits do not match scale fixture")
    if not np.array_equal(contribution_plan[:, 0], np.arange(contribution_plan.shape[0])):
        raise SystemExit("contribution manifest ordinals are not contiguous")
    if len(set(int(row[9]) for row in plan)) != 1 or len(set(int(row[10]) for row in plan)) != 1:
        raise SystemExit("reduction contribution geometry must be uniform")
    contribution_count = int(plan[0, 9])
    divisor = int(plan[0, 10])
    world_size = int(plan[0, 8])
    if contribution_plan.shape[0] != contribution_count:
        raise SystemExit(
            f"contribution row count mismatch: {contribution_plan.shape[0]} != {contribution_count}"
        )
    for ordinal, row in enumerate(contribution_plan):
        source_stride = int(np.max(plan[:, 4] + plan[:, 6]))
        source_kind = int(row[3])
        if source_kind not in (0, 1):
            raise SystemExit(f"unknown contribution source kind: {source_kind}")
        expected = (
            ordinal,
            ordinal // world_size,
            ordinal % world_size,
            source_kind,
            ordinal,
            ordinal * source_stride,
            int(row[6]),
            divisor,
        )
        actual = tuple(int(x) for x in row)
        if actual != expected:
            raise SystemExit(
                f"bad contribution manifest row {ordinal}: got={actual} expected={expected}"
            )
    expected_size = int(np.max(plan[:, 4] + plan[:, 6]))
    if reduced.stat().st_size != expected_size:
        raise SystemExit(
            f"reduced gradient size mismatch: {reduced.stat().st_size} != {expected_size}"
        )
    matrix_plan = np.fromfile(
        bench_file("muon_matrix_plan_i64.bin"), np.int64
    ).reshape(-1, 15)
    materialization_ref = d24_gradient_contribution_materialization_plan(
        plan,
        contribution_plan,
        matrix_plan,
    )
    if not np.array_equal(materialization_plan, materialization_ref):
        raise SystemExit("gradient contribution materialization manifest mismatch")
    source_kinds = sorted(set(int(row[3]) for row in contribution_plan))
    supported_source_kinds = {
        D24_GRADIENT_SOURCE_KIND_FIXTURE,
        D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
    }
    if not set(source_kinds) <= supported_source_kinds:
        raise SystemExit(f"unsupported gradient contribution source kinds: {source_kinds}")
    real_mode = source_kinds == [D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD]
    if not real_mode and source_kinds != [D24_GRADIENT_SOURCE_KIND_FIXTURE]:
        raise SystemExit(
            f"mixed gradient contribution source kinds are unsupported: {source_kinds}"
        )
    full_rows = set(
        int(row[1]) for row in materialization_plan if int(row[13])
    )
    materialized_full_row_bytes = sum(int(plan[row, 6]) for row in full_rows)
    full_source_tail_checks = 0
    full_source_microsteps = set()
    full_source_ordinals = sorted(
        set(int(row[2]) for row in materialization_plan if int(row[12]))
    )
    for source_ordinal in full_source_ordinals:
        source_row = contribution_plan[contribution_plan[:, 4] == source_ordinal][0]
        source_offset = int(source_row[5])
        full_source_microsteps.add(int(source_row[1]))
        real_path = None
        if real_mode:
            from prepare_d24_gradient_contribution_sources import (
                resolve_real_source_path,
            )
            real_path = resolve_real_source_path(
                Path("tests/benchmark_schedule"),
                source_ordinal,
                int(source_row[1]),
                int(source_row[2]),
            )
        source_factor = np.float32(1.0) + np.float32(source_ordinal) / np.float32(
            1024.0
        )
        for row in plan:
            value_count = int(row[5])
            if value_count <= 32:
                continue
            tail_value_offset = value_count - 1
            if real_mode:
                # the materialized contribution must be the real per-microstep
                # backward image, sampled at head and tail of every row
                expected_head = read_slice(real_path, int(row[4]), min(32, value_count))
                source_head = read_slice(
                    source, int(row[4]) + source_offset, min(32, value_count)
                )
                if not np.array_equal(expected_head, source_head):
                    raise SystemExit(
                        "real-source head mismatch: "
                        f"source={source_ordinal} row={int(row[0])}"
                    )
                expected_tail = read_slice(
                    real_path, int(row[4]) + tail_value_offset * 4, 1
                )
            else:
                base_tail = read_slice(base, int(row[4]) + tail_value_offset * 4, 1)
                expected_tail = (base_tail * source_factor).astype(np.float32)
            source_tail = read_slice(
                source,
                int(row[4]) + source_offset + tail_value_offset * 4,
                1,
            )
            if not np.array_equal(expected_tail, source_tail):
                raise SystemExit(
                    "full-source tail mismatch: "
                    f"source={source_ordinal} row={int(row[0])}"
                )
            full_source_tail_checks += 1
    max_abs = 0.0
    for ordinal, row in enumerate(plan):
        if tuple(row[7:11]) != tuple(plan[0, 7:11]):
            raise SystemExit(f"bad reduction geometry at row {ordinal}: {row.tolist()}")
        count = int(row[5]) if ordinal in full_rows else min(32, int(row[5]))
        contribution_values = [
            read_slice(source, int(row[4]) + int(contribution_row[5]), count)
            for contribution_row in contribution_plan
        ]
        source_values = contribution_values[0]
        actual = read_slice(reduced, row[4], count)
        expected = reduced_reference(contribution_values, contribution_plan, row[10])
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            delta = np.abs(actual - expected)
            index = int(np.argmax(delta)) if delta.size else -1
            raise SystemExit(
                f"reduced gradient mismatch row={ordinal} index={index} "
                f"actual={actual[index]} expected={expected[index]}"
            )
        max_abs = max(max_abs, float(np.max(np.abs(actual - source_values))))
    mean_scale = float(np.mean(scales, dtype=np.float32))
    scheduled_sources = len({(int(row[3]), int(row[4])) for row in contribution_plan})
    materialized_source_images = len({int(row[3]) for row in contribution_plan})
    materialized_source_offsets = len({int(row[5]) for row in contribution_plan})
    if max_abs == 0 and not real_mode:
        raise SystemExit(f"reduction fixture did not alter gradients: mean={mean_scale} delta={max_abs}")
    print(
        f"{BENCHMARK_PREFIX} gradient reduction checks passed; rows={len(plan)} "
        f"contributions={contribution_count} "
        f"scheduled_sources={scheduled_sources} "
        f"materialized_source_images={materialized_source_images} "
        f"materialized_source_offsets={materialized_source_offsets} "
        f"source_kinds={source_kinds} "
        f"full_sources={len(full_source_ordinals)} "
        f"full_source_microsteps={len(full_source_microsteps)} "
        f"full_source_tail_checks={full_source_tail_checks} "
        f"full_rows={len(full_rows)} "
        f"full_row_bytes={materialized_full_row_bytes} "
        f"mean_scale={mean_scale:.6f} "
        f"max_source_delta={max_abs:.3e}"
    )


if __name__ == "__main__":
    main()
