import os
import hashlib
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS
from gen_benchmark_schedule import D24_GRADIENT_SOURCE_KIND_FIXTURE
from gen_benchmark_schedule import D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD

ROOT = Path("tests/benchmark_schedule")
CONTRIBUTION_SOURCE_NAME = "d24_frontier_backward_contribution_sources_f32.bin"
CONTRIBUTION_SOURCE_META_NAME = "d24_frontier_backward_contribution_sources_f32.meta"
REAL_SOURCE_DIR_ENV = "D24_REAL_GRADIENT_SOURCE_DIR"
PLAN_FIELDS = 11
CONTRIBUTION_FIELDS = 8
HASH_CHUNK_BYTES = 16 * 1024 * 1024


def contribution_source_path():
    source = ROOT / CONTRIBUTION_SOURCE_NAME
    cache_root = os.environ.get("D24_ARTIFACT_CACHE")
    if not cache_root:
        return source

    target_dir = Path(cache_root) / "benchmark_schedule"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / CONTRIBUTION_SOURCE_NAME

    if source.is_symlink():
        if source.resolve() != target.resolve():
            source.unlink()
            source.symlink_to(target)
        return source
    if source.exists():
        if target.exists():
            raise SystemExit(
                f"{source} exists and cache target already exists: {target}"
            )
        source.rename(target)
    source.symlink_to(target)
    return source


def contribution_source_meta_path(source):
    return source.resolve().with_name(CONTRIBUTION_SOURCE_META_NAME)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def input_stamp(source, paths):
    parts = [str(source.resolve())]
    parts.extend(
        f"{path.name}:{path.stat().st_size}:{file_digest(path)}"
        for path in paths
        if path is not None
    )
    return ",".join(parts)


def real_source_candidates(root, source_ordinal, microstep, rank):
    candidates = [
        root / f"d24_frontier_backward_parameter_grads_source_{source_ordinal}_f32.bin",
        root / f"d24_frontier_backward_parameter_grads_microstep_{microstep}_rank_{rank}_f32.bin",
    ]
    if source_ordinal == 0:
        # microstep 0 keeps the legacy base-image name in the runtime
        candidates.append(root / "d24_frontier_backward_parameter_grads_f32.bin")
    return candidates


def resolve_real_source_path(root, source_ordinal, microstep, rank):
    for candidate in real_source_candidates(root, source_ordinal, microstep, rank):
        if candidate.exists():
            return candidate
    names = ", ".join(
        str(path) for path in real_source_candidates(root, source_ordinal, microstep, rank)
    )
    raise SystemExit(
        "missing real D24 gradient source for "
        f"source={source_ordinal} microstep={microstep} rank={rank}; "
        f"expected one of: {names}"
    )


def real_source_paths(contribution_plan):
    if not np.any(contribution_plan[:, 3] == D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD):
        return {}
    # real per-microstep gradient images default to the runtime's output dir
    source_dir = os.environ.get(REAL_SOURCE_DIR_ENV) or str(ROOT)
    root = Path(source_dir)
    paths = {}
    for row in contribution_plan:
        if int(row[3]) != D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD:
            continue
        source_ordinal = int(row[4])
        paths[source_ordinal] = resolve_real_source_path(
            root,
            source_ordinal,
            int(row[1]),
            int(row[2]),
        )
    return paths


def source_is_current(source, meta_path, required_size, stamps):
    if not source.exists() or not meta_path.exists():
        return False
    if isinstance(stamps, str):
        stamps = {stamps}
    try:
        meta = meta_path.read_text().splitlines()
    except OSError:
        return False
    return (
        source.stat().st_size == required_size
        and len(meta) == 2
        and meta[0] == str(required_size)
        and meta[1] in stamps
    )


def write_contribution_source_image(
    plan,
    contribution_plan,
    materialization_plan,
    base,
    source,
    real_sources,
):
    real_handles = {}
    try:
        real_handles = {
            source_ordinal: path.open("rb")
            for source_ordinal, path in real_sources.items()
        }
        base_handle = base.open("rb") if base is not None else None
        with source.open("r+b") as source_handle:
            contribution_by_source = {
                int(row[4]): row for row in contribution_plan
            }
            for reduction_row in plan:
                ordinal = int(reduction_row[0])
                row_offset = int(reduction_row[4])
                value_count = int(reduction_row[5])
                materialization_rows = materialization_plan[
                    materialization_plan[:, 1] == ordinal
                ]
                fixture_sample = None
                for materialization_row in materialization_rows:
                    source_ordinal = int(materialization_row[2])
                    source_offset = int(materialization_row[7])
                    source_kind = int(materialization_row[5])
                    materialized_count = int(materialization_row[10])
                    byte_count = materialized_count * np.dtype(np.float32).itemsize
                    if source_kind == D24_GRADIENT_SOURCE_KIND_FIXTURE:
                        if base_handle is None:
                            raise SystemExit(
                                "fixture contribution requires the base gradient image"
                            )
                        if fixture_sample is None:
                            base_handle.seek(row_offset)
                            fixture_sample = np.frombuffer(
                                base_handle.read(
                                    value_count * np.dtype(np.float32).itemsize
                                ),
                                dtype=np.float32,
                            ).copy()
                            if fixture_sample.size != value_count:
                                raise SystemExit("short read from D24 base gradient image")
                        factor = np.float32(1.0) + np.float32(source_ordinal) / np.float32(1024.0)
                        contribution_sample = (
                            fixture_sample[:materialized_count] * factor
                        ).astype(np.float32)
                    elif source_kind == D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD:
                        contribution_row = contribution_by_source[source_ordinal]
                        source_handle_in = real_handles[source_ordinal]
                        source_handle_in.seek(row_offset)
                        contribution_sample = np.frombuffer(
                            source_handle_in.read(byte_count),
                            dtype=np.float32,
                        ).copy()
                        if contribution_sample.size != materialized_count:
                            raise SystemExit(
                                "short read from real D24 gradient source: "
                                f"source={source_ordinal} "
                                f"microstep={int(contribution_row[1])} "
                                f"rank={int(contribution_row[2])}"
                            )
                    else:
                        raise SystemExit(f"unsupported materialization source kind: {source_kind}")
                    source_handle.seek(row_offset + source_offset)
                    source_handle.write(contribution_sample.tobytes())
            if base_handle is not None:
                base_handle.close()
    finally:
        for handle in real_handles.values():
            handle.close()


def main():
    benchmark_prefix = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
    plan_path = ROOT / f"{benchmark_prefix}_gradient_reduction_plan_i64.bin"
    contribution_plan_path = (
        ROOT / f"{benchmark_prefix}_gradient_contribution_plan_i64.bin"
    )
    materialization_path = (
        ROOT / f"{benchmark_prefix}_gradient_contribution_materialization_i64.bin"
    )
    matrix_plan_path = ROOT / f"{benchmark_prefix}_muon_matrix_plan_i64.bin"
    plan = np.fromfile(
        plan_path, np.int64
    ).reshape(-1, PLAN_FIELDS)
    contribution_plan = np.fromfile(
        contribution_plan_path, np.int64
    ).reshape(-1, CONTRIBUTION_FIELDS)
    materialization_plan = np.fromfile(
        materialization_path, np.int64
    ).reshape(-1, len(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS))
    base = ROOT / "d24_frontier_backward_parameter_grads_f32.bin"
    source = contribution_source_path()
    fixture_present = np.any(
        materialization_plan[:, 5] == D24_GRADIENT_SOURCE_KIND_FIXTURE
    )
    if not base.exists():
        if fixture_present:
            raise SystemExit(f"missing D24 base gradient image: {base}")
        base = None
    supported_source_kinds = {
        D24_GRADIENT_SOURCE_KIND_FIXTURE,
        D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD,
    }
    contribution_source_kinds = set(int(row[3]) for row in contribution_plan)
    materialized_source_kinds = set(int(row[5]) for row in materialization_plan)
    if not contribution_source_kinds <= supported_source_kinds:
        raise SystemExit(
            f"unsupported contribution source kinds: {sorted(contribution_source_kinds)}"
        )
    if not materialized_source_kinds <= supported_source_kinds:
        raise SystemExit(
            f"unsupported materialized source kinds: {sorted(materialized_source_kinds)}"
        )
    real_sources = real_source_paths(contribution_plan)
    if not np.all(contribution_plan[:, 5] % 4 == 0):
        raise SystemExit("contribution source offsets must be float32-aligned")
    required_size = int(
        np.max(
            materialization_plan[:, 6]
            + materialization_plan[:, 7]
            + materialization_plan[:, 9]
        )
    )
    meta_path = contribution_source_meta_path(source)
    stamp = input_stamp(
        source,
        [plan_path, contribution_plan_path, materialization_path, base]
        + [real_sources[key] for key in sorted(real_sources)],
    )
    if source_is_current(source, meta_path, required_size, stamp):
        print(
            "D24 contribution source image reused; "
            f"path={source.resolve()} "
            f"base_bytes={base.stat().st_size if base is not None else 0} "
            f"bytes={required_size}"
        )
        return
    legacy_stamp = input_stamp(
        source,
        [plan_path, contribution_plan_path, matrix_plan_path, base],
    )
    if source_is_current(source, meta_path, required_size, legacy_stamp):
        print(
            "D24 contribution source image reused; "
            f"path={source.resolve()} "
            f"base_bytes={base.stat().st_size if base is not None else 0} "
            f"bytes={required_size}"
        )
        return
    with source.open("wb") as handle:
        handle.truncate(required_size)
    write_contribution_source_image(
        plan,
        contribution_plan,
        materialization_plan,
        base,
        source,
        real_sources,
    )
    meta_path.write_text(f"{required_size}\n{stamp}\n")
    print(
        "D24 contribution source image prepared; "
        f"path={source.resolve()} "
        f"scheduled_sources={contribution_plan.shape[0]} "
        f"source_offsets={len(set(int(x) for x in contribution_plan[:, 5]))} "
        f"real_sources={len(real_sources)} "
        f"full_sources={len(set(int(row[2]) for row in materialization_plan if int(row[12])))} "
        f"full_rows={len(set(int(row[1]) for row in materialization_plan if int(row[13])))} "
        f"full_row_bytes={sum(int(plan[row, 6]) for row in set(int(row[1]) for row in materialization_plan if int(row[13])))} "
        f"base_bytes={base.stat().st_size if base is not None else 0} "
        f"bytes={required_size}"
    )


if __name__ == "__main__":
    main()
