from pathlib import Path

import numpy as np

from gen_benchmark_schedule import D24_BACKWARD_PLAN_FIELDS


ROOT = Path("tests/benchmark_schedule")


def main():
    plan = np.fromfile(
        ROOT / "nanochat_d24_speedrun_backward_plan_i64.bin", dtype=np.int64
    ).reshape(-1, len(D24_BACKWARD_PLAN_FIELDS))
    got = np.fromfile(ROOT / "d24_backward_plan_summary_i64.bin", dtype=np.int64)
    expected = np.array(
        [
            24,
            len(D24_BACKWARD_PLAN_FIELDS),
            23,
            0,
            int(plan[:, 4].sum()),
            int(plan[:, 5].sum()),
            int(np.count_nonzero(plan[:, 5] == 0)),
            24,
            int(np.count_nonzero(plan[:, 6:13] >= 0)),
            int(np.bitwise_xor.reduce(plan.reshape(-1))),
            1,
        ],
        dtype=np.int64,
    )
    if not np.array_equal(got, expected):
        raise SystemExit(
            f"D24 backward plan summary mismatch: got={got.tolist()} "
            f"expected={expected.tolist()}"
        )
    print("d24 backward plan checks passed")


if __name__ == "__main__":
    main()
