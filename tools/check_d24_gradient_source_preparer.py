import os
import tempfile
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS,
    D24_GRADIENT_SOURCE_KIND_FIXTURE,
    D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
)
from prepare_d24_gradient_contribution_sources import (
    REAL_SOURCE_DIR_ENV,
    real_source_paths,
    write_contribution_source_image,
)


def main():
    with tempfile.TemporaryDirectory(prefix="d24-gradient-source-prep-") as tmp:
        root = Path(tmp)
        base = root / "base.bin"
        real = root / "d24_frontier_backward_parameter_grads_source_1_f32.bin"
        source = root / "source.bin"

        np.array([1, 2, 3, 4], dtype=np.float32).tofile(base)
        np.array([10, 20, 30, 40], dtype=np.float32).tofile(real)
        source.write_bytes(b"\0" * 28)

        plan = np.array(
            [[0, 0, 0, 0, 0, 4, 16, 1, 2, 2, 2]],
            dtype=np.int64,
        )
        contribution_plan = np.array(
            [
                [0, 0, 0, D24_GRADIENT_SOURCE_KIND_FIXTURE, 0, 0, 0, 2],
                [1, 0, 1, D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD, 1, 16, 0, 2],
            ],
            dtype=np.int64,
        )
        materialization_plan = np.array(
            [
                [
                    0,
                    0,
                    0,
                    0,
                    0,
                    D24_GRADIENT_SOURCE_KIND_FIXTURE,
                    0,
                    0,
                    4,
                    16,
                    4,
                    16,
                    1,
                    1,
                ],
                [
                    1,
                    0,
                    1,
                    0,
                    1,
                    D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
                    0,
                    16,
                    4,
                    16,
                    3,
                    12,
                    0,
                    1,
                ],
            ],
            dtype=np.int64,
        ).reshape(-1, len(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS))

        old_env = os.environ.get(REAL_SOURCE_DIR_ENV)
        os.environ[REAL_SOURCE_DIR_ENV] = str(root)
        try:
            real_sources = real_source_paths(contribution_plan)
        finally:
            if old_env is None:
                os.environ.pop(REAL_SOURCE_DIR_ENV, None)
            else:
                os.environ[REAL_SOURCE_DIR_ENV] = old_env

        if real_sources != {1: real}:
            raise SystemExit(f"real source resolution mismatch: {real_sources}")

        write_contribution_source_image(
            plan,
            contribution_plan,
            materialization_plan,
            base,
            source,
            real_sources,
        )

        fixture_values = np.fromfile(source, dtype=np.float32, count=4, offset=0)
        real_values = np.fromfile(source, dtype=np.float32, count=3, offset=16)
        if not np.array_equal(fixture_values, np.array([1, 2, 3, 4], dtype=np.float32)):
            raise SystemExit(f"fixture materialization mismatch: {fixture_values}")
        if not np.array_equal(real_values, np.array([10, 20, 30], dtype=np.float32)):
            raise SystemExit(f"real materialization mismatch: {real_values}")

    print("D24 gradient source preparer checks passed")


if __name__ == "__main__":
    main()
