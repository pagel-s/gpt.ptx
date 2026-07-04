#!/usr/bin/env python3
"""Build a post-optimizer frontier parameter source for a nanochat profile.

RETIRED from the runtime path: tests/test_d24_frontier_promotion.asm performs
this promotion now (verified by tools/check_nanochat_frontier_step.py). Kept
as a reference implementation only.

The generated frontier parameter source is intentionally deduplicated: the same
seed matrix is reused by many layer rows. After one optimizer step those rows
diverge, so repeated training needs a non-deduplicated source image plus a
matching frontier stream manifest whose source offsets point at per-row updated
parameter slices.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import D24_MUON_GATE_PLAN_FIELDS
from gen_benchmark_schedule import D24_ADAMW_PLAN_FIELDS
from gen_benchmark_schedule import FRONTIER_PARAMETER_STREAM_FIELDS
from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS
from gen_benchmark_schedule import VALUE_RESIDUAL_FIELDS


ROOT = Path("tests/benchmark_schedule")
F32_BYTES = np.dtype(np.float32).itemsize
SOURCE_OFFSET_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("source_byte_offset")
CHECKPOINT_OFFSET_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("checkpoint_byte_offset")
PROBE_VALUES_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("probe_values")
PROBE_BYTES_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("probe_byte_count")
TOPOLOGY_ROW_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("topology_row")
MUON_TOPOLOGY_COL = D24_MUON_GATE_PLAN_FIELDS.index("topology_row")
MUON_PARAM_OFFSET_COL = D24_MUON_GATE_PLAN_FIELDS.index("parameter_source_byte_offset")
MUON_UPDATED_OFFSET_COL = D24_MUON_GATE_PLAN_FIELDS.index("gradient_checkpoint_byte_offset")
MUON_COUNT_COL = D24_MUON_GATE_PLAN_FIELDS.index("parameter_count")
ADAMW_KIND_COL = D24_ADAMW_PLAN_FIELDS.index("kind_id")
ADAMW_UPDATED_OFFSET_COL = D24_ADAMW_PLAN_FIELDS.index("parameter_checkpoint_byte_offset")
ADAMW_COUNT_COL = D24_ADAMW_PLAN_FIELDS.index("parameter_count")
ADAMW_LAYER_COL = D24_ADAMW_PLAN_FIELDS.index("layer_idx")
KIND_WTE = 0
KIND_LM_HEAD = 1
KIND_VALUE_EMBED = 9
KIND_RESID_LAMBDAS = 10
KIND_X0_LAMBDAS = 11
VR_LAYER_COL = VALUE_RESIDUAL_FIELDS.index("layer_idx")
VR_STREAM_VALUES_COL = VALUE_RESIDUAL_FIELDS.index("stream_values")
FORWARD_LAYER_COL = LAYER_FORWARD_PLAN_FIELDS.index("layer_idx")
FORWARD_HAS_VALUE_EMBED_COL = LAYER_FORWARD_PLAN_FIELDS.index("has_value_embed")
FORWARD_TOKEN_ROWS_COL = LAYER_FORWARD_PLAN_FIELDS.index("token_rows")
FORWARD_HEAD_COUNT_COL = LAYER_FORWARD_PLAN_FIELDS.index("head_count")
FORWARD_HEAD_DIM_COL = LAYER_FORWARD_PLAN_FIELDS.index("head_dim")


def read_i64(path: Path, fields: list[str]) -> np.ndarray:
    return np.fromfile(path, dtype=np.int64).reshape(-1, len(fields))


def read_slice(path: Path, byte_offset: int, byte_count: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(int(byte_offset))
        data = handle.read(int(byte_count))
    if len(data) != int(byte_count):
        raise SystemExit(
            f"short read from {path}: offset={byte_offset} bytes={byte_count}"
        )
    return data


def write_slice(handle, byte_offset: int, data: bytes) -> None:
    handle.seek(int(byte_offset))
    handle.write(data)


def sample_f32(path: Path, byte_offset: int, count: int) -> np.ndarray:
    with path.open("rb") as handle:
        handle.seek(int(byte_offset))
        data = handle.read(int(count) * F32_BYTES)
    if len(data) != int(count) * F32_BYTES:
        raise SystemExit(f"short sample read from {path}")
    return np.frombuffer(data, dtype=np.float32).copy()


def verify_rows(
    stream: np.ndarray,
    muon_by_topology: dict[int, np.ndarray],
    output_source: Path,
    muon_checkpoint: Path,
) -> tuple[int, int]:
    checked_rows = 0
    checked_values = 0
    for row in stream:
        topology_row = int(row[TOPOLOGY_ROW_COL])
        muon_row = muon_by_topology.get(topology_row)
        if muon_row is None:
            raise SystemExit(f"frontier stream topology row {topology_row} is not in Muon plan")
        count = int(row[PROBE_VALUES_COL])
        byte_count = int(row[PROBE_BYTES_COL])
        if byte_count != count * F32_BYTES:
            raise SystemExit(f"frontier stream byte/count mismatch at topology {topology_row}")
        if int(muon_row[MUON_COUNT_COL]) != count:
            raise SystemExit(f"Muon/frontier count mismatch at topology {topology_row}")
        sample_count = min(16, count)
        for value_offset in (0, max(0, count - sample_count)):
            source_offset = int(row[SOURCE_OFFSET_COL]) + value_offset * F32_BYTES
            checkpoint_offset = int(muon_row[MUON_UPDATED_OFFSET_COL]) + value_offset * F32_BYTES
            got = sample_f32(output_source, source_offset, sample_count)
            expected = sample_f32(muon_checkpoint, checkpoint_offset, sample_count)
            if not np.array_equal(got, expected):
                raise SystemExit(
                    "post-step frontier source mismatch: "
                    f"topology={topology_row} value_offset={value_offset}"
                )
            checked_values += sample_count
        checked_rows += 1
    return checked_rows, checked_values


def copy_adamw_carried_seed(
    *,
    checkpoint: Path,
    row: np.ndarray,
    output: Path,
    value_count: int,
) -> int:
    row_count = int(row[ADAMW_COUNT_COL])
    if value_count > row_count:
        raise SystemExit(
            f"AdamW carried seed {output} requests {value_count} values from row with {row_count}"
        )
    data = read_slice(
        checkpoint,
        int(row[ADAMW_UPDATED_OFFSET_COL]),
        int(value_count) * F32_BYTES,
    )
    output.write_bytes(data)
    return int(value_count)


def write_adamw_carried_seeds(
    *,
    prefix: str,
    suffix: str,
    adamw_plan: np.ndarray,
    checkpoint: Path,
) -> list[str]:
    outputs = []

    def one_row(kind: int) -> np.ndarray:
        rows = adamw_plan[adamw_plan[:, ADAMW_KIND_COL] == kind]
        if rows.shape[0] != 1:
            raise SystemExit(f"expected one AdamW row for kind={kind}, found {rows.shape[0]}")
        return rows[0]

    for kind, stem in (
        (KIND_WTE, "wte_seed"),
        (KIND_LM_HEAD, "lm_head_seed"),
        (KIND_RESID_LAMBDAS, "resid_lambda_seed"),
        (KIND_X0_LAMBDAS, "x0_lambda_seed"),
    ):
        row = one_row(kind)
        output = ROOT / f"{prefix}_{stem}_{suffix}_f32.bin"
        copy_adamw_carried_seed(
            checkpoint=checkpoint,
            row=row,
            output=output,
            value_count=int(row[ADAMW_COUNT_COL]),
        )
        outputs.append(str(output))

    value_residual_path = ROOT / f"{prefix}_layer3_value_residual_i64.bin"
    layer_forward_path = ROOT / f"{prefix}_layer_forward_plan_i64.bin"
    carried_value_streams: dict[int, str] = {}
    if layer_forward_path.exists():
        layer_forward = read_i64(layer_forward_path, LAYER_FORWARD_PLAN_FIELDS)
        for forward_row in layer_forward:
            if int(forward_row[FORWARD_HAS_VALUE_EMBED_COL]) == 0:
                continue
            layer_idx = int(forward_row[FORWARD_LAYER_COL])
            stream_values = (
                int(forward_row[FORWARD_TOKEN_ROWS_COL])
                * int(forward_row[FORWARD_HEAD_COUNT_COL])
                * int(forward_row[FORWARD_HEAD_DIM_COL])
            )
            rows = adamw_plan[
                (adamw_plan[:, ADAMW_KIND_COL] == KIND_VALUE_EMBED)
                & (adamw_plan[:, ADAMW_LAYER_COL] == layer_idx)
            ]
            if rows.shape[0] != 1:
                raise SystemExit(
                    "expected one AdamW value-embed row for bounded value stream "
                    f"layer={layer_idx}, found {rows.shape[0]}"
                )
            output = ROOT / f"{prefix}_value_stream_seed_layer{layer_idx}_{suffix}_f32.bin"
            copy_adamw_carried_seed(
                checkpoint=checkpoint,
                row=rows[0],
                output=output,
                value_count=stream_values,
            )
            carried_value_streams[layer_idx] = str(output)
            outputs.append(str(output))

    if value_residual_path.exists():
        value_residual = read_i64(value_residual_path, VALUE_RESIDUAL_FIELDS)
        if value_residual.shape[0] != 1:
            raise SystemExit(
                f"expected one layer3 value-residual row, found {value_residual.shape[0]}"
            )
        layer_idx = int(value_residual[0, VR_LAYER_COL])
        stream_values = int(value_residual[0, VR_STREAM_VALUES_COL])
        output = ROOT / f"{prefix}_layer3_value_stream_seed_{suffix}_f32.bin"
        layer_output = carried_value_streams.get(layer_idx)
        if layer_output is not None:
            data = Path(layer_output).read_bytes()
            expected_bytes = stream_values * F32_BYTES
            if len(data) != expected_bytes:
                raise SystemExit(
                    f"layer {layer_idx} carried value stream has {len(data)} bytes; "
                    f"expected {expected_bytes}"
                )
            output.write_bytes(data)
        else:
            rows = adamw_plan[
                (adamw_plan[:, ADAMW_KIND_COL] == KIND_VALUE_EMBED)
                & (adamw_plan[:, ADAMW_LAYER_COL] == layer_idx)
            ]
            if rows.shape[0] != 1:
                raise SystemExit(
                    "expected one AdamW value-embed row for bounded value stream "
                    f"layer={layer_idx}, found {rows.shape[0]}"
                )
            copy_adamw_carried_seed(
                checkpoint=checkpoint,
                row=rows[0],
                output=output,
                value_count=stream_values,
            )
        outputs.append(str(output))

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    parser.add_argument(
        "--suffix",
        default="step1",
        help="artifact suffix for the generated source/stream pair",
    )
    parser.add_argument(
        "--input-suffix",
        default="",
        help="optional input frontier source/stream suffix to chain from",
    )
    parser.add_argument(
        "--carry-adamw",
        action="store_true",
        help="also write suffixed bounded AdamW-owned runtime seed files from the latest AdamW checkpoint",
    )
    args = parser.parse_args()

    prefix = args.benchmark_prefix
    if args.input_suffix:
        source = ROOT / f"{prefix}_frontier_parameter_source_{args.input_suffix}_f32.bin"
        stream_path = ROOT / f"{prefix}_frontier_parameter_stream_{args.input_suffix}_i64.bin"
    else:
        source = ROOT / f"{prefix}_frontier_parameter_source_f32.bin"
        stream_path = ROOT / f"{prefix}_frontier_parameter_stream_i64.bin"
    muon_plan_path = ROOT / f"{prefix}_muon_matrix_plan_i64.bin"
    muon_checkpoint = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    adamw_plan_path = ROOT / f"{prefix}_adamw_plan_i64.bin"
    adamw_checkpoint = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"

    for path in (source, stream_path, muon_plan_path, muon_checkpoint):
        if not path.exists():
            raise SystemExit(f"missing input artifact: {path}")

    stream = read_i64(stream_path, FRONTIER_PARAMETER_STREAM_FIELDS)
    muon = read_i64(muon_plan_path, D24_MUON_GATE_PLAN_FIELDS)
    carried_adamw_outputs = []
    if args.carry_adamw:
        for path in (adamw_plan_path, adamw_checkpoint):
            if not path.exists():
                raise SystemExit(f"missing AdamW carry artifact: {path}")
        adamw_plan = read_i64(adamw_plan_path, D24_ADAMW_PLAN_FIELDS)
        carried_adamw_outputs = write_adamw_carried_seeds(
            prefix=prefix,
            suffix=args.suffix,
            adamw_plan=adamw_plan,
            checkpoint=adamw_checkpoint,
        )
    muon_by_topology = {int(row[MUON_TOPOLOGY_COL]): row for row in muon}
    if set(map(int, stream[:, TOPOLOGY_ROW_COL])) != set(muon_by_topology):
        raise SystemExit("frontier stream and Muon plan do not cover the same topology rows")

    output_source = ROOT / f"{prefix}_frontier_parameter_source_{args.suffix}_f32.bin"
    output_stream = ROOT / f"{prefix}_frontier_parameter_stream_{args.suffix}_i64.bin"
    report = ROOT / f"{prefix}_frontier_parameter_source_{args.suffix}_report.txt"

    next_stream = stream.copy()
    next_stream[:, SOURCE_OFFSET_COL] = next_stream[:, CHECKPOINT_OFFSET_COL]
    required_bytes = int(np.max(next_stream[:, SOURCE_OFFSET_COL] + next_stream[:, PROBE_BYTES_COL]))

    with output_source.open("wb") as handle:
        handle.truncate(required_bytes)
        for row in stream:
            byte_count = int(row[PROBE_BYTES_COL])
            original = read_slice(source, int(row[SOURCE_OFFSET_COL]), byte_count)
            write_slice(handle, int(row[CHECKPOINT_OFFSET_COL]), original)
        for row in muon:
            byte_count = int(row[MUON_COUNT_COL]) * F32_BYTES
            updated = read_slice(muon_checkpoint, int(row[MUON_UPDATED_OFFSET_COL]), byte_count)
            write_slice(handle, int(row[MUON_UPDATED_OFFSET_COL]), updated)

    next_stream.astype(np.int64).tofile(output_stream)
    rows, checked_values = verify_rows(
        next_stream,
        muon_by_topology,
        output_source,
        muon_checkpoint,
    )
    report.write_text(
        "\n".join(
            [
                f"benchmark_prefix={prefix}",
                f"input_suffix={args.input_suffix}",
                f"output_suffix={args.suffix}",
                f"source={output_source}",
                f"stream={output_stream}",
                f"rows={rows}",
                f"bytes={required_bytes}",
                f"checked_sample_values={checked_values}",
                f"carried_adamw={'1' if args.carry_adamw else '0'}",
                "carried_adamw_files="
                + ",".join(carried_adamw_outputs),
                "status=ok",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "nanochat frontier post-step source prepared; "
        f"profile={prefix} rows={rows} bytes={required_bytes} "
        f"source={output_source} stream={output_stream}"
    )
    if carried_adamw_outputs:
        print(
            "nanochat AdamW carried seed files prepared; "
            + " ".join(carried_adamw_outputs)
        )


if __name__ == "__main__":
    main()
