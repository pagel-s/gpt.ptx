import os
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS,
    D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
)
from prepare_d24_gradient_contribution_sources import write_contribution_source_image


ROOT = Path("tests/benchmark_schedule")
PLAN_FIELDS = 11
CONTRIBUTION_FIELDS = 8
PILOT_SOURCE_ORDINAL = 1
PILOT_REAL_FACTOR = np.float32(-0.5)


def cache_root():
    root = os.environ.get("D24_OUTPUT_CACHE") or os.environ.get("D24_ARTIFACT_CACHE")
    return Path(root) if root else ROOT


def pilot_output_dir():
    root = cache_root()
    if root == ROOT:
        return ROOT
    path = root / "benchmark_schedule" / "generated_outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def link_repo_name(name, target):
    repo_path = ROOT / name
    if repo_path.is_symlink():
        if repo_path.resolve(strict=False) == target.resolve(strict=False):
            return repo_path
        repo_path.unlink()
    elif repo_path.exists():
        repo_path.unlink()
    repo_path.symlink_to(target)
    return repo_path


def read_i64(name, fields):
    return np.fromfile(ROOT / name, dtype=np.int64).reshape(-1, fields)


def main():
    reduction_plan = read_i64(
        "nanochat_d24_speedrun_gradient_reduction_plan_i64.bin",
        PLAN_FIELDS,
    )
    contribution_plan = read_i64(
        "nanochat_d24_speedrun_gradient_contribution_plan_i64.bin",
        CONTRIBUTION_FIELDS,
    ).copy()
    materialization_plan = read_i64(
        "nanochat_d24_speedrun_gradient_contribution_materialization_i64.bin",
        len(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS),
    ).copy()
    base_path = ROOT / "d24_frontier_backward_parameter_grads_f32.bin"
    if not base_path.exists():
        raise SystemExit(f"missing base gradient image: {base_path}")

    contribution_plan[
        contribution_plan[:, 4] == PILOT_SOURCE_ORDINAL,
        3,
    ] = D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD
    materialization_plan[
        materialization_plan[:, 2] == PILOT_SOURCE_ORDINAL,
        5,
    ] = D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD

    out_dir = pilot_output_dir()
    real_dir = out_dir / "real_sources"
    real_dir.mkdir(parents=True, exist_ok=True)
    real_source = (
        real_dir
        / f"d24_frontier_backward_parameter_grads_source_{PILOT_SOURCE_ORDINAL}_f32.bin"
    )
    contribution_source = out_dir / "d24_frontier_backward_contribution_sources_pilot_f32.bin"
    reduced_output = out_dir / "d24_frontier_reduced_parameter_grads_pilot_f32.bin"
    contribution_plan_path = (
        ROOT / "nanochat_d24_speedrun_gradient_contribution_plan_pilot_i64.bin"
    )
    materialization_plan_path = (
        ROOT
        / "nanochat_d24_speedrun_gradient_contribution_materialization_pilot_i64.bin"
    )

    contribution_plan.tofile(contribution_plan_path)
    materialization_plan.tofile(materialization_plan_path)

    source_size = int(np.max(reduction_plan[:, 4] + reduction_plan[:, 6]))
    with real_source.open("wb") as handle:
        handle.truncate(source_size)
    with base_path.open("rb") as base_handle, real_source.open("r+b") as real_handle:
        pilot_rows = materialization_plan[
            materialization_plan[:, 2] == PILOT_SOURCE_ORDINAL
        ]
        for materialization_row in pilot_rows:
            row_offset = int(materialization_row[6])
            materialized_count = int(materialization_row[10])
            byte_count = materialized_count * np.dtype(np.float32).itemsize
            base_handle.seek(row_offset)
            values = np.frombuffer(
                base_handle.read(byte_count),
                dtype=np.float32,
            ).copy()
            if values.size != materialized_count:
                raise SystemExit("short read while building pilot real source")
            real_handle.seek(row_offset)
            real_handle.write((values * PILOT_REAL_FACTOR).astype(np.float32).tobytes())

    required_size = int(
        np.max(
            materialization_plan[:, 6]
            + materialization_plan[:, 7]
            + materialization_plan[:, 9]
        )
    )
    with contribution_source.open("wb") as handle:
        handle.truncate(required_size)
    write_contribution_source_image(
        reduction_plan,
        contribution_plan,
        materialization_plan,
        base_path,
        contribution_source,
        {PILOT_SOURCE_ORDINAL: real_source},
    )
    if reduced_output.exists() or reduced_output.is_symlink():
        reduced_output.unlink()

    link_repo_name(contribution_source.name, contribution_source)
    link_repo_name(reduced_output.name, reduced_output)

    print(
        "D24 gradient reduction pilot prepared; "
        f"source_kind={D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD} "
        f"source_ordinal={PILOT_SOURCE_ORDINAL} "
        f"real_source={real_source} "
        f"contribution_source={contribution_source} "
        f"reduced_output={reduced_output} "
        f"factor={float(PILOT_REAL_FACTOR):.6f}"
    )


if __name__ == "__main__":
    main()
