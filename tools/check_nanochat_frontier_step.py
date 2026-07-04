"""Verify a promoted frontier source written by the assembly promotion runtime.

Read-only counterpart of the retired Python apply path: the promoted frontier
source/stream and carried AdamW seed files are created by
tests/test_d24_frontier_promotion.asm; this checker only verifies them against
the plan tables and optimizer checkpoints, then writes the promotion report.
"""

import argparse
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import D24_ADAMW_PLAN_FIELDS
from gen_benchmark_schedule import D24_MUON_GATE_PLAN_FIELDS
from gen_benchmark_schedule import FRONTIER_PARAMETER_STREAM_FIELDS
from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS
from gen_benchmark_schedule import VALUE_RESIDUAL_FIELDS

ROOT = Path("tests/benchmark_schedule")
F32_BYTES = 4
SOURCE_OFFSET_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("source_byte_offset")
CHECKPOINT_OFFSET_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("checkpoint_byte_offset")
PROBE_VALUES_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("probe_values")
PROBE_BYTES_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("probe_byte_count")
TOPOLOGY_ROW_COL = FRONTIER_PARAMETER_STREAM_FIELDS.index("topology_row")
MUON_TOPOLOGY_COL = D24_MUON_GATE_PLAN_FIELDS.index("topology_row")
MUON_UPDATED_OFFSET_COL = D24_MUON_GATE_PLAN_FIELDS.index("gradient_checkpoint_byte_offset")
MUON_COUNT_COL = D24_MUON_GATE_PLAN_FIELDS.index("parameter_count")
ADAMW_KIND_COL = D24_ADAMW_PLAN_FIELDS.index("kind_id")
ADAMW_LAYER_COL = D24_ADAMW_PLAN_FIELDS.index("layer_idx")
ADAMW_UPDATED_OFFSET_COL = D24_ADAMW_PLAN_FIELDS.index("parameter_checkpoint_byte_offset")
ADAMW_COUNT_COL = D24_ADAMW_PLAN_FIELDS.index("parameter_count")
FORWARD_LAYER_COL = LAYER_FORWARD_PLAN_FIELDS.index("layer_idx")
FORWARD_HAS_VALUE_EMBED_COL = LAYER_FORWARD_PLAN_FIELDS.index("has_value_embed")
FORWARD_TOKEN_ROWS_COL = LAYER_FORWARD_PLAN_FIELDS.index("token_rows")
FORWARD_HEAD_COUNT_COL = LAYER_FORWARD_PLAN_FIELDS.index("head_count")
FORWARD_HEAD_DIM_COL = LAYER_FORWARD_PLAN_FIELDS.index("head_dim")
VR_LAYER_COL = VALUE_RESIDUAL_FIELDS.index("layer_idx")
VR_STREAM_VALUES_COL = VALUE_RESIDUAL_FIELDS.index("stream_values")
KIND_WTE = 0
KIND_LM_HEAD = 1
KIND_VALUE_EMBED = 9
KIND_RESID_LAMBDAS = 10
KIND_X0_LAMBDAS = 11
SAMPLE_LIMIT_BYTES = 1 << 20
SAMPLE_VALUES = 4096


def read_i64(path: Path, fields: list[str]) -> np.ndarray:
    return np.fromfile(path, dtype=np.int64).reshape(-1, len(fields))


def read_slice(path: Path, byte_offset: int, byte_count: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(int(byte_offset))
        data = handle.read(int(byte_count))
    if len(data) != int(byte_count):
        raise SystemExit(f"short read from {path}: offset={byte_offset} bytes={byte_count}")
    return data


def check_seed_matches_checkpoint(seed: Path, checkpoint: Path, byte_offset: int, byte_count: int) -> None:
    if not seed.exists():
        raise SystemExit(f"missing carried seed file: {seed}")
    if seed.stat().st_size != byte_count:
        raise SystemExit(
            f"carried seed size mismatch: {seed} has {seed.stat().st_size} bytes; expected {byte_count}"
        )
    if byte_count <= SAMPLE_LIMIT_BYTES:
        if seed.read_bytes() != read_slice(checkpoint, byte_offset, byte_count):
            raise SystemExit(f"carried seed content mismatch: {seed}")
        return
    sample = min(SAMPLE_VALUES * F32_BYTES, byte_count)
    for window_offset in (0, byte_count - sample):
        got = read_slice(seed, window_offset, sample)
        expected = read_slice(checkpoint, byte_offset + window_offset, sample)
        if got != expected:
            raise SystemExit(f"carried seed content mismatch: {seed} window_offset={window_offset}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    parser.add_argument("--suffix", default="step1")
    parser.add_argument("--input-suffix", default="")
    parser.add_argument("--carry-adamw", action="store_true")
    args = parser.parse_args()

    prefix = args.benchmark_prefix
    if args.input_suffix:
        input_stream_path = ROOT / f"{prefix}_frontier_parameter_stream_{args.input_suffix}_i64.bin"
    else:
        input_stream_path = ROOT / f"{prefix}_frontier_parameter_stream_i64.bin"
    output_source = ROOT / f"{prefix}_frontier_parameter_source_{args.suffix}_f32.bin"
    output_stream_path = ROOT / f"{prefix}_frontier_parameter_stream_{args.suffix}_i64.bin"
    muon_checkpoint = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
    for path in (input_stream_path, output_source, output_stream_path, muon_checkpoint):
        if not path.exists():
            raise SystemExit(f"missing promotion artifact: {path}")

    input_stream = read_i64(input_stream_path, FRONTIER_PARAMETER_STREAM_FIELDS)
    output_stream = read_i64(output_stream_path, FRONTIER_PARAMETER_STREAM_FIELDS)
    expected_stream = input_stream.copy()
    expected_stream[:, SOURCE_OFFSET_COL] = expected_stream[:, CHECKPOINT_OFFSET_COL]
    if not np.array_equal(output_stream, expected_stream):
        raise SystemExit("promoted frontier stream manifest mismatch")

    muon = read_i64(ROOT / f"{prefix}_muon_matrix_plan_i64.bin", D24_MUON_GATE_PLAN_FIELDS)
    muon_by_topology = {int(row[MUON_TOPOLOGY_COL]): row for row in muon}
    if set(map(int, output_stream[:, TOPOLOGY_ROW_COL])) != set(muon_by_topology):
        raise SystemExit("frontier stream and Muon plan do not cover the same topology rows")

    required_bytes = int(
        np.max(output_stream[:, SOURCE_OFFSET_COL] + output_stream[:, PROBE_BYTES_COL])
    )
    if output_source.stat().st_size < required_bytes:
        raise SystemExit(
            f"promoted frontier source too small: {output_source.stat().st_size} < {required_bytes}"
        )

    checked_rows = 0
    checked_values = 0
    for row in output_stream:
        topology_row = int(row[TOPOLOGY_ROW_COL])
        muon_row = muon_by_topology[topology_row]
        count = int(row[PROBE_VALUES_COL])
        if int(row[PROBE_BYTES_COL]) != count * F32_BYTES:
            raise SystemExit(f"frontier stream byte/count mismatch at topology {topology_row}")
        if int(muon_row[MUON_COUNT_COL]) != count:
            raise SystemExit(f"Muon/frontier count mismatch at topology {topology_row}")
        sample_count = min(16, count)
        for value_offset in (0, max(0, count - sample_count)):
            got = read_slice(
                output_source,
                int(row[SOURCE_OFFSET_COL]) + value_offset * F32_BYTES,
                sample_count * F32_BYTES,
            )
            expected = read_slice(
                muon_checkpoint,
                int(muon_row[MUON_UPDATED_OFFSET_COL]) + value_offset * F32_BYTES,
                sample_count * F32_BYTES,
            )
            if got != expected:
                raise SystemExit(
                    f"post-step frontier source mismatch: topology={topology_row} value_offset={value_offset}"
                )
            checked_values += sample_count
        checked_rows += 1

    carried_outputs: list[str] = []
    if args.carry_adamw:
        adamw_checkpoint = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
        adamw = read_i64(ROOT / f"{prefix}_adamw_plan_i64.bin", D24_ADAMW_PLAN_FIELDS)

        def one_row(kind: int, layer: int | None = None) -> np.ndarray:
            mask = adamw[:, ADAMW_KIND_COL] == kind
            if layer is not None:
                mask &= adamw[:, ADAMW_LAYER_COL] == layer
            rows = adamw[mask]
            if rows.shape[0] != 1:
                raise SystemExit(f"expected one AdamW row for kind={kind} layer={layer}, found {rows.shape[0]}")
            return rows[0]

        for kind, stem in (
            (KIND_WTE, "wte_seed"),
            (KIND_LM_HEAD, "lm_head_seed"),
            (KIND_RESID_LAMBDAS, "resid_lambda_seed"),
            (KIND_X0_LAMBDAS, "x0_lambda_seed"),
        ):
            row = one_row(kind)
            seed = ROOT / f"{prefix}_{stem}_{args.suffix}_f32.bin"
            check_seed_matches_checkpoint(
                seed,
                adamw_checkpoint,
                int(row[ADAMW_UPDATED_OFFSET_COL]),
                int(row[ADAMW_COUNT_COL]) * F32_BYTES,
            )
            carried_outputs.append(str(seed))

        # per-layer and layer3 carried value-stream seeds are legacy: they are
        # only verified when a promotion actually produced them (the runtime
        # now performs the real value-embedding lookup from the checkpoint)
        layer_forward = read_i64(
            ROOT / f"{prefix}_layer_forward_plan_i64.bin", LAYER_FORWARD_PLAN_FIELDS
        )
        for forward_row in layer_forward:
            if int(forward_row[FORWARD_HAS_VALUE_EMBED_COL]) == 0:
                continue
            layer_idx = int(forward_row[FORWARD_LAYER_COL])
            seed = ROOT / f"{prefix}_value_stream_seed_layer{layer_idx}_{args.suffix}_f32.bin"
            if not seed.exists():
                continue
            stream_values = (
                int(forward_row[FORWARD_TOKEN_ROWS_COL])
                * int(forward_row[FORWARD_HEAD_COUNT_COL])
                * int(forward_row[FORWARD_HEAD_DIM_COL])
            )
            row = one_row(KIND_VALUE_EMBED, layer_idx)
            check_seed_matches_checkpoint(
                seed, adamw_checkpoint, int(row[ADAMW_UPDATED_OFFSET_COL]), stream_values * F32_BYTES
            )
            carried_outputs.append(str(seed))

        value_residual_path = ROOT / f"{prefix}_layer3_value_residual_i64.bin"
        layer3_seed = ROOT / f"{prefix}_layer3_value_stream_seed_{args.suffix}_f32.bin"
        if value_residual_path.exists() and layer3_seed.exists():
            value_residual = read_i64(value_residual_path, VALUE_RESIDUAL_FIELDS)
            if value_residual.shape[0] != 1:
                raise SystemExit(
                    f"expected one layer3 value-residual row, found {value_residual.shape[0]}"
                )
            layer_idx = int(value_residual[0, VR_LAYER_COL])
            stream_values = int(value_residual[0, VR_STREAM_VALUES_COL])
            row = one_row(KIND_VALUE_EMBED, layer_idx)
            check_seed_matches_checkpoint(
                layer3_seed, adamw_checkpoint, int(row[ADAMW_UPDATED_OFFSET_COL]), stream_values * F32_BYTES
            )
            carried_outputs.append(str(layer3_seed))

    report = ROOT / f"{prefix}_frontier_parameter_source_{args.suffix}_report.txt"
    report.write_text(
        "\n".join(
            [
                f"benchmark_prefix={prefix}",
                f"input_suffix={args.input_suffix}",
                f"output_suffix={args.suffix}",
                f"source={output_source}",
                f"stream={output_stream_path}",
                f"rows={checked_rows}",
                f"bytes={required_bytes}",
                f"checked_sample_values={checked_values}",
                f"carried_adamw={'1' if args.carry_adamw else '0'}",
                "carried_adamw_files=" + ",".join(carried_outputs),
                "status=ok",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "nanochat frontier promotion verified; "
        f"profile={prefix} rows={checked_rows} bytes={required_bytes} "
        f"source={output_source} stream={output_stream_path}"
    )
    if carried_outputs:
        print("nanochat AdamW carried seed files verified; " + " ".join(carried_outputs))


if __name__ == "__main__":
    main()
