from pathlib import Path

import numpy as np

from gen_benchmark_schedule import D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD


ROOT = Path("tests/benchmark_schedule")
PLAN_FIELDS = 11
CONTRIBUTION_FIELDS = 8
PILOT_SOURCE_ORDINAL = 1


def read_slice(path, offset, count):
    return np.fromfile(path, np.float32, count=int(count), offset=int(offset))


def reduced_reference(source_values, contribution_rows, divisor):
    result = np.zeros_like(source_values[0])
    for values, contribution_row in zip(source_values, contribution_rows):
        scale = np.array([np.uint32(contribution_row[6])], dtype=np.uint32).view(
            np.float32
        )[0]
        result = np.float32(
            result + np.float32(np.float32(values * scale) / np.float32(divisor))
        )
    return result


def main():
    plan = np.fromfile(
        ROOT / "nanochat_d24_speedrun_gradient_reduction_plan_i64.bin",
        np.int64,
    ).reshape(-1, PLAN_FIELDS)
    contribution_plan = np.fromfile(
        ROOT / "nanochat_d24_speedrun_gradient_contribution_plan_pilot_i64.bin",
        np.int64,
    ).reshape(-1, CONTRIBUTION_FIELDS)
    source = ROOT / "d24_frontier_backward_contribution_sources_pilot_f32.bin"
    reduced = ROOT / "d24_frontier_reduced_parameter_grads_pilot_f32.bin"
    base = ROOT / "d24_frontier_backward_parameter_grads_f32.bin"

    source_kinds = sorted(set(int(row[3]) for row in contribution_plan))
    if D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD not in source_kinds:
        raise SystemExit(f"pilot did not include real source kind: {source_kinds}")
    pilot_row = contribution_plan[
        contribution_plan[:, 4] == PILOT_SOURCE_ORDINAL
    ][0]
    if int(pilot_row[3]) != D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD:
        raise SystemExit("pilot source ordinal is not real source kind")

    expected_size = int(np.max(plan[:, 4] + plan[:, 6]))
    if reduced.stat().st_size != expected_size:
        raise SystemExit(
            f"pilot reduced gradient size mismatch: {reduced.stat().st_size} != {expected_size}"
        )

    max_delta = 0.0
    pilot_changed = False
    for ordinal, row in enumerate(plan):
        count = int(row[5]) if ordinal == 0 else min(32, int(row[5]))
        contribution_values = [
            read_slice(source, int(row[4]) + int(contribution_row[5]), count)
            for contribution_row in contribution_plan
        ]
        actual = read_slice(reduced, row[4], count)
        expected = reduced_reference(contribution_values, contribution_plan, row[10])
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            delta = np.abs(actual - expected)
            index = int(np.argmax(delta)) if delta.size else -1
            raise SystemExit(
                f"pilot reduced gradient mismatch row={ordinal} index={index} "
                f"actual={actual[index]} expected={expected[index]}"
            )
        base_values = read_slice(base, row[4], count)
        max_delta = max(max_delta, float(np.max(np.abs(actual - base_values))))
        pilot_values = contribution_values[PILOT_SOURCE_ORDINAL]
        fixture_values = contribution_values[0]
        if not np.array_equal(pilot_values, fixture_values):
            pilot_changed = True

    if not pilot_changed or max_delta == 0.0:
        raise SystemExit("pilot real source did not affect checked reducer values")

    print(
        "D24 gradient reduction pilot checks passed; "
        f"source_kinds={source_kinds} "
        f"pilot_source_ordinal={PILOT_SOURCE_ORDINAL} "
        f"max_source_delta={max_delta:.3e}"
    )


if __name__ == "__main__":
    main()
