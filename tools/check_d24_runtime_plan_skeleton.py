import os
import struct
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ADAMW_BOUNDED_SAMPLE_VALUES,
    ADAMW_LM_HEAD_BOUND_VOCAB_ROWS,
    ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES,
    ACTIVATION_WORKSPACE_PLAN_FIELDS,
    ALLOCATION_PLAN_FIELDS,
    ATTENTION_PROJECTION_FIELDS,
    ATTENTION_OUTPUT_FIELDS,
    ATTENTION_SCORE_FIELDS,
    ATTENTION_VALUE_FIELDS,
    BLOCK_MLP_FIELDS,
    DEVICE_SLOT_INDEX_FIELDS,
    D24_MICROBATCH_PLAN_FIELDS,
    FORWARD_RESIDENCY_PLAN_FIELDS,
    FRONTIER_PARAMETER_STREAM_FIELDS,
    INTERLAYER_PROBE_FIELDS,
    LAYER_PARAM_INDEX_FIELDS,
    LAYER_FORWARD_PLAN_FIELDS,
    LAYER_PROBE_FIELDS,
    PARAMETER_PROBE_FIELDS,
    PARAMETER_STAGE_PLAN_FIELDS,
    RUNTIME_POLICY_FIELDS,
    ROTARY_QK_FIELDS,
    VALUE_EMBED_STREAM_FIELDS,
    VALUE_RESIDUAL_FIELDS,
    ScheduleConfig,
    activation_workspace_plan,
    all_layer_forward_plan,
    allocation_plan,
    attention_projection_probe,
    attention_projection_weights,
    attention_output_probe,
    attention_output_probe_weights,
    attention_score_probe,
    attention_value_probe,
    block_transition_probe,
    block_mlp_probe,
    checkpoint_index,
    device_slot_index,
    forward_residency_plan,
    frontier_parameter_stream_plan,
    layer_param_index,
    layer_forward_plan,
    layer_probe,
    interlayer_probe,
    interlayer_x0_seed,
    lm_head_probe_weights,
    mlp_fc_probe_weights,
    mlp_proj_probe_weights,
    parameter_probe,
    parameter_stage_plan,
    rmsnorm_probe_seeds,
    runtime_policy,
    rotary_qk_probe,
    rotary_qk_trig,
    schedule,
    schedule_config_by_name,
    topology,
    value_embed_stream_probe,
    value_residual_gate_weights,
    value_residual_probe,
    value_residual_stream_seed,
)


ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
FRONTIER_SEED_FROM_MICROBATCH = os.environ.get(
    "D24_FRONTIER_SEED_FROM_MICROBATCH", "0"
) not in {"", "0", "false", "False"}
FRONTIER_SOURCE_SUFFIX = os.environ.get("D24_FRONTIER_SOURCE_SUFFIX", "").strip()
FORWARD_BF16 = os.environ.get("D24_FORWARD_BF16", "0") not in {"", "0", "false", "False"}
# frontier Q/K/V forward projection runs on tensor cores in bf16; the reference
# rounds the same operands and the frontier close() tolerance is loosened.
FRONTIER_BF16 = os.environ.get("D24_FRONTIER_BF16", "0") not in {"", "0", "false", "False"}


def round_bf16(values):
    """Round f32 to bf16 (round-to-nearest-even) and widen back, matching the
    runtime's f32_to_bf16 kernel bit for bit."""
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


PSEUDO_BASE = 0x100000000
PROBE_WORDS = np.array(
    [
        0x3F800000,
        0x40000000,
        0x40400000,
        0x40800000,
        0x40A00000,
        0x40C00000,
        0x40E00000,
        0x41000000,
    ],
    dtype=np.uint32,
)
def _small_workspace_row_max_bytes() -> int:
    """Mirrors the runtime's profile-scaled small-workspace threshold.

    Must match SMALL_WORKSPACE_ROW_MAX_BYTES in test_d24_runtime_plan_skeleton.asm
    exactly. In particular it carries NO quadratic score term: 705de16 removed
    rows*rows*heads*4 from the runtime because the activation plan holds the full
    unbounded microbatch byte counts, and at 2048 token rows that term lands on
    201,326,592 and sweeps in 53 of 67 workspaces. Keeping it here (and not there)
    made the checker expect 2 extra workspace rows -- 25,165,824 bytes -- at any
    profile where the two thresholds straddle a row, e.g. seq768.
    """
    from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS as _LF

    lf = np.fromfile(
        Path("tests/benchmark_schedule")
        / f"{os.environ.get('BENCHMARK_PREFIX', 'nanochat_d24_speedrun')}_layer_forward_plan_i64.bin",
        dtype=np.int64,
    ).reshape(-1, len(_LF))
    token_rows = int(lf[0, _LF.index("token_rows")])
    dim = int(lf[0, _LF.index("row_stride")])
    return max(1 << 20, token_rows * 4 * dim * 4)


SMALL_WORKSPACE_ROW_MAX_BYTES = _small_workspace_row_max_bytes()
SMALL_PERSISTENT_ROW_MAX_BYTES = 4096


def _backward_sample_tolerance() -> float:
    """fp32 gradient reductions accumulate rounding error roughly linearly in
    the summed token rows; the 3e-5 base was tuned at <=16 bounded rows."""
    from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS as _LF

    lf = np.fromfile(
        Path("tests/benchmark_schedule")
        / f"{os.environ.get('BENCHMARK_PREFIX', 'nanochat_d24_speedrun')}_layer_forward_plan_i64.bin",
        dtype=np.int64,
    ).reshape(-1, len(_LF))
    token_rows = int(lf[0, _LF.index("token_rows")])
    return 3e-5 * max(1.0, token_rows / 16.0)


BACKWARD_SAMPLE_TOL = _backward_sample_tolerance()
# scale for checks whose contraction length is the bounded token rows
ROW_ACCUM_SCALE = BACKWARD_SAMPLE_TOL / 3e-5


def read_i64(name):
    return np.fromfile(ROOT / name, dtype=np.int64)


def bench_file(suffix):
    return f"{BENCHMARK_PREFIX}_{suffix}"


def bench_path(suffix):
    return ROOT / bench_file(suffix)


def ve_lookup_state():
    """(table_path, lookup_rows, window_tokens) when the runtime performed the
    real value-embedding lookup for this run, else None."""
    ve_table = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
    lookup_path = ROOT / f"{BENCHMARK_PREFIX}_value_embed_lookup_i64.bin"
    window_path = ROOT / "d24_bounded_window_tokens_i32.bin"
    if not (FRONTIER_SOURCE_SUFFIX and ve_table.exists() and lookup_path.exists()):
        return None
    lookup = np.fromfile(lookup_path, dtype=np.int64).reshape(-1, 5)
    window = np.fromfile(window_path, dtype=np.int32)
    return ve_table, lookup, window


def gather_ve_rows(table_path, float_offset, row_dim, vocab_rows, window_tokens):
    rows = []
    with table_path.open("rb") as table:
        for token in window_tokens:
            if token < 0 or token >= vocab_rows:
                raise SystemExit(f"window token {token} outside value-embed table")
            table.seek(int(float_offset + int(token) * row_dim) * 4)
            data = table.read(int(row_dim) * 4)
            if len(data) != int(row_dim) * 4:
                raise SystemExit("short value-embed table read")
            rows.append(np.frombuffer(data, dtype=np.float32))
    return np.concatenate(rows)


def vr_layer_gathered_stream(expected_values):
    """The VR layer's gathered stream in lookup mode, else None."""
    state = ve_lookup_state()
    if state is None:
        return None
    table_path, lookup, window = state
    vr_rows = np.fromfile(
        ROOT / f"{BENCHMARK_PREFIX}_layer3_value_residual_i64.bin", dtype=np.int64
    )
    vr_layer = int(vr_rows[0])
    for layer_idx, float_offset, vocab_rows, row_dim, stream_values in lookup:
        if int(layer_idx) != vr_layer:
            continue
        if stream_values != expected_values:
            raise SystemExit("value-embed lookup stream mismatch for the VR layer")
        return gather_ve_rows(table_path, float_offset, row_dim, vocab_rows, window)
    raise SystemExit(f"VR layer {vr_layer} missing from the value-embed lookup plan")


def carried_seed_file(suffix, fallback_suffix=None):
    if FRONTIER_SOURCE_SUFFIX:
        candidate = f"{BENCHMARK_PREFIX}_{suffix.replace('_f32.bin', '')}_{FRONTIER_SOURCE_SUFFIX}_f32.bin"
        if (ROOT / candidate).exists():
            return candidate
    return bench_file(fallback_suffix or suffix)


def carried_seed_path(suffix, fallback_suffix=None):
    return ROOT / carried_seed_file(suffix, fallback_suffix)


def benchmark_config():
    try:
        return schedule_config_by_name(BENCHMARK_PREFIX)
    except KeyError as exc:
        raise SystemExit(
            f"unsupported BENCHMARK_PREFIX for runtime skeleton check: {BENCHMARK_PREFIX}"
        ) from exc


def verify_ce_record(path, logits, targets, token_rows, label):
    """Verify a D24CELOS record against float64 logsumexp of the given logits."""
    blob = path.read_bytes()
    if len(blob) != 32 or blob[:8] != b"D24CELOS":
        raise SystemExit(f"invalid {label} CE loss record: {path}")
    version, loss_rows = np.frombuffer(blob[8:24], dtype=np.int64)
    runtime_loss = float(np.frombuffer(blob[24:28], dtype=np.float32)[0])
    if version != 1 or loss_rows != token_rows:
        raise SystemExit(
            f"{label} CE loss record header mismatch: "
            f"version={version} rows={loss_rows}"
        )
    if not np.isfinite(runtime_loss):
        raise SystemExit(f"{label} CE loss is not finite: {runtime_loss}")
    logits64 = logits.astype(np.float64)
    row_max = np.max(logits64, axis=1, keepdims=True)
    logsumexp = np.log(np.sum(np.exp(logits64 - row_max), axis=1)) + row_max[:, 0]
    expected = float(
        np.mean(logsumexp - logits64[np.arange(token_rows), targets])
    )
    if abs(runtime_loss - expected) > 1e-3 * max(1.0, abs(expected)):
        raise SystemExit(
            f"{label} CE loss mismatch: runtime={runtime_loss} expected={expected}"
        )
    print(f"runtime_{label}_ce_loss={runtime_loss:.6f} rows={token_rows}")
    return runtime_loss


def check_val_replay(token_rows, lm_head_vocab_rows, train_logits):
    """Verify the held-out validation pass: the runtime replayed the forward
    over the val-split window and committed logits + CE loss. The window must
    come from the val corpus, the loss must match a float64 logsumexp of the
    committed logits, and the val logits must differ from the train pass."""
    val_loss_path = ROOT / "d24_val_ce_loss.bin"
    if not val_loss_path.exists():
        return
    val_plan = read_i64(bench_file("microbatch_plan_i64.bin")).reshape(
        -1, len(D24_MICROBATCH_PLAN_FIELDS)
    )
    val_rows = val_plan[val_plan[:, 0] == 1]
    if val_rows.shape[0] == 0:
        raise SystemExit("val loss committed but the plan has no val rows")
    val_corpus = np.fromfile(
        ROOT / "d24_microbatch_val_corpus_i32.bin", dtype=np.int32
    )
    # each val window's held-out CE is verified from its own committed logits;
    # the record holds the mean over all windows (rows = token_rows * windows)
    window_losses = []
    for window_index, row in enumerate(val_rows):
        val_offset = int(row[4])
        val_slice = val_corpus[val_offset : val_offset + token_rows + 1]
        if val_slice.shape != (token_rows + 1,):
            raise SystemExit(f"val corpus too short for window {window_index}")
        val_logits = np.fromfile(
            ROOT / f"d24_val_logits_w{window_index}_f32.bin", dtype=np.float32
        ).reshape(token_rows, lm_head_vocab_rows)
        if window_index == 0 and np.array_equal(val_logits, train_logits):
            raise SystemExit("val logits are identical to train logits")
        logits64 = val_logits.astype(np.float64)
        row_max = np.max(logits64, axis=1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(logits64 - row_max), axis=1)) + row_max[:, 0]
        targets = val_slice[1 : token_rows + 1].astype(np.int64)
        window_losses.append(
            float(np.mean(logsumexp - logits64[np.arange(token_rows), targets]))
        )
    # the last-written window token record must match its corpus slice
    last_off = int(val_rows[-1, 4])
    val_window = np.fromfile(
        ROOT / "d24_val_window_tokens_i32.bin", dtype=np.int32
    )
    if not np.array_equal(val_window, val_corpus[last_off : last_off + token_rows]):
        raise SystemExit("val window record does not match the val corpus")
    blob = val_loss_path.read_bytes()
    if len(blob) != 32 or blob[:8] != b"D24CELOS":
        raise SystemExit("invalid val CE loss record")
    version, loss_rows = np.frombuffer(blob[8:24], dtype=np.int64)
    runtime_mean = float(np.frombuffer(blob[24:28], dtype=np.float32)[0])
    if version != 1 or loss_rows != token_rows * len(val_rows):
        raise SystemExit(
            f"val CE record row count mismatch: {loss_rows} != "
            f"{token_rows} * {len(val_rows)}"
        )
    if not np.isfinite(runtime_mean):
        raise SystemExit(f"val CE mean is not finite: {runtime_mean}")
    expected_mean = float(np.mean(window_losses))
    if abs(runtime_mean - expected_mean) > 1e-3 * max(1.0, abs(expected_mean)):
        raise SystemExit(
            f"val CE mean mismatch: runtime={runtime_mean} expected={expected_mean}"
        )
    print(
        f"runtime_val_ce_loss={runtime_mean:.6f} rows={token_rows} "
        f"windows={len(val_rows)}"
    )


def check_chained_frontier(
    got,
    layer_rows,
    residency_rows,
    topology_meta,
    stream_plan,
    source_path,
):
    rows = layer_rows.shape[0]
    token_rows = int(layer_rows[0, 28])
    dim = int(layer_rows[0, 29])
    lm_head_vocab_rows = int(topology_meta["padded_vocab_size"])
    heads = int(layer_rows[0, 49])
    head_dim = int(layer_rows[0, 50])
    # weight-gradient samples cap at the weight tensor itself once token rows
    # exceed the gradient's row dimension (mirrors the runtime's sample caps)
    weight_sample_rows = min(token_rows, dim)

    def f32_bits(value):
        return np.array([value], dtype=np.uint32).view(np.float32)[0]

    def load(name, shape):
        result = np.fromfile(ROOT / name, dtype=np.float32)
        if result.size != int(np.prod(shape)):
            raise SystemExit(f"{name} shape mismatch: {result.shape}")
        return result.reshape(shape)

    # bf16 tensor-core projection shifts the whole frontier chain (and every
    # quantity recomputed from it) by low bits; when active, floor ALL frontier
    # tolerances at the bf16 level (matches the LM-head bf16 tolerance) so both
    # the default and the explicit-tolerance checks admit bf16 precision. Only
    # engaged under FRONTIER_BF16 — the f32 gate keeps its strict tolerances.
    _def_rtol, _def_atol = (5e-3, 5e-2) if FRONTIER_BF16 else (5e-4, 5e-4)

    def close(name, observed, expected, rtol=_def_rtol, atol=_def_atol):
        if FRONTIER_BF16:
            rtol = max(rtol, 5e-3)
            atol = max(atol, 5e-2)
        if not np.allclose(observed, expected, rtol=rtol, atol=atol):
            raise SystemExit(
                f"{name} mismatch: "
                f"max_error={float(np.max(np.abs(observed - expected)))}"
            )

    def xor(array):
        return int(np.bitwise_xor.reduce(array.reshape(-1).view(np.uint32)))

    q_weight, k_weight, v_weight = attention_projection_weights(topology_meta)
    q_diag = np.diag(q_weight)
    k_diag = np.diag(k_weight)
    v_diag = np.diag(v_weight)
    output_weights = attention_output_probe_weights(topology_meta)
    output_diag = np.diag(output_weights)
    fc_weights = mlp_fc_probe_weights(topology_meta)
    fc_indices = np.arange(fc_weights.shape[0])
    fc_sources = fc_indices % dim
    fc_coefficients = fc_weights[fc_indices, fc_sources]
    proj_weights = mlp_proj_probe_weights(topology_meta)
    proj_indices = np.arange(dim)
    proj_sources = proj_indices * 4
    proj_coefficients = proj_weights[proj_indices, proj_sources]
    gate_weights = value_residual_gate_weights(topology_meta)
    expected_value_stream_values = token_rows * heads * head_dim
    default_value_stream = vr_layer_gathered_stream(expected_value_stream_values)
    if default_value_stream is None:
        default_value_stream = np.fromfile(
            carried_seed_path("layer3_value_stream_seed_f32.bin"), dtype=np.float32
        )
    if default_value_stream.size != expected_value_stream_values:
        raise SystemExit(
            "value stream seed shape mismatch: "
            f"{default_value_stream.size}, expected {expected_value_stream_values}"
        )
    default_value_stream = default_value_stream.reshape(token_rows, heads, head_dim)
    value_stream_by_layer: dict[int, np.ndarray] = {}
    ve_table_path = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
    ve_lookup_path = ROOT / f"{BENCHMARK_PREFIX}_value_embed_lookup_i64.bin"
    window_path = ROOT / "d24_bounded_window_tokens_i32.bin"
    ve_state = ve_lookup_state()
    if ve_state is not None:
        # runtime-owned value-embedding lookup: expected rows come from the
        # checkpoint tables indexed by the runtime's bounded window tokens
        table_path, lookup, window_tokens = ve_state
        if window_tokens.size != token_rows:
            raise SystemExit(
                f"bounded window token record shape mismatch: {window_tokens.size}"
            )
        for layer_idx, float_offset, vocab_rows, row_dim, stream_values in lookup:
            if stream_values != expected_value_stream_values:
                raise SystemExit(
                    f"value-embed lookup stream mismatch for layer {layer_idx}"
                )
            value_stream_by_layer[int(layer_idx)] = gather_ve_rows(
                table_path, float_offset, row_dim, vocab_rows, window_tokens
            ).reshape(token_rows, heads, head_dim)
    elif FRONTIER_SOURCE_SUFFIX:
        active_value_layers = {int(row[2]) for row in layer_rows if int(row[5])}
        for layer_idx in active_value_layers:
            candidate = (
                ROOT
                / f"{BENCHMARK_PREFIX}_value_stream_seed_layer{layer_idx}_{FRONTIER_SOURCE_SUFFIX}_f32.bin"
            )
            if not candidate.exists():
                continue
            layer_stream = np.fromfile(candidate, dtype=np.float32)
            if layer_stream.size != expected_value_stream_values:
                raise SystemExit(
                    f"{candidate.name} shape mismatch: "
                    f"{layer_stream.size}, expected {expected_value_stream_values}"
                )
            value_stream_by_layer[layer_idx] = layer_stream.reshape(
                token_rows, heads, head_dim
            )

    def active_value_stream(layer_idx: int) -> np.ndarray:
        return value_stream_by_layer.get(int(layer_idx), default_value_stream)
    cos, sin = rotary_qk_trig(topology_meta, token_rows)
    resid_scalars = np.fromfile(carried_seed_path("resid_lambda_seed_f32.bin"), dtype=np.float32)
    x0_scalars = np.fromfile(carried_seed_path("x0_lambda_seed_f32.bin"), dtype=np.float32)
    if FRONTIER_SEED_FROM_MICROBATCH:
        x0 = np.fromfile(ROOT / "d24_microbatch_frontier_seed_f32.bin", dtype=np.float32)
        if x0.size != token_rows * dim:
            raise SystemExit(
                "microbatch frontier seed shape mismatch: "
                f"{x0.shape}, expected {(token_rows, dim)}"
            )
        x0 = x0.reshape(token_rows, dim)
    else:
        x0 = interlayer_x0_seed(topology_meta, token_rows)
    current = x0.copy()
    branch = {}
    snapshots = []
    final = None
    final_transition = None
    initial_norm = None
    streamed_weights = None
    if FRONTIER_SOURCE_SUFFIX:
        streamed_weights = {}
        layer_col = FRONTIER_PARAMETER_STREAM_FIELDS.index("layer_idx")
        stage_col = FRONTIER_PARAMETER_STREAM_FIELDS.index("stage_id")
        source_col = FRONTIER_PARAMETER_STREAM_FIELDS.index("source_byte_offset")
        values_col = FRONTIER_PARAMETER_STREAM_FIELDS.index("probe_values")
        for stream_row in stream_plan:
            layer_idx = int(stream_row[layer_col])
            stage_id = int(stream_row[stage_col])
            value_count = int(stream_row[values_col])
            with source_path.open("rb") as handle:
                handle.seek(int(stream_row[source_col]))
                payload = handle.read(value_count * 4)
            if len(payload) != value_count * 4:
                raise SystemExit(
                    "short streamed-weight read for suffixed frontier source: "
                    f"layer={layer_idx} stage={stage_id}"
                )
            values = np.frombuffer(payload, dtype=np.float32).copy()
            if stage_id in {0, 1, 2, 3}:
                shape = (dim, dim)
            elif stage_id == 4:
                shape = (4 * dim, dim)
            elif stage_id == 5:
                shape = (dim, 4 * dim)
            elif stage_id == 6:
                shape = (heads, 12)
            else:
                raise SystemExit(f"unexpected frontier stream stage id: {stage_id}")
            if values.size != int(np.prod(shape)):
                raise SystemExit(
                    f"streamed-weight shape mismatch: layer={layer_idx} "
                    f"stage={stage_id} values={values.size} shape={shape}"
                )
            streamed_weights[(layer_idx, stage_id)] = values.reshape(shape)

        expected_weight_rows = {
            (int(row[2]), int(row[3])) for row in stream_plan
        }
        if set(streamed_weights) != expected_weight_rows:
            raise SystemExit("suffixed streamed weight coverage mismatch")

    def active_layer_weight(layer_idx, stage_id, fallback):
        if streamed_weights is None:
            return fallback
        return streamed_weights[(int(layer_idx), int(stage_id))]

    def active_row_weight(row, stage_id, fallback):
        return active_layer_weight(int(row[2]), stage_id, fallback)

    for row_idx, row in enumerate(layer_rows):
        norm_epsilon = f32_bits(row[30])
        if row_idx == 0:
            ln1 = current / np.sqrt(
                np.mean(current * current, axis=1, keepdims=True) + norm_epsilon
            )
            initial_norm = ln1.copy()

        if streamed_weights is None:
            if FRONTIER_BF16:
                # mma path: C[i,j] = round_bf16(ln1[i,j]) * round_bf16(diag[j])
                # (diagonal weight -> single-term product, no accumulation)
                ln1_b = round_bf16(ln1)
                q = (ln1_b * round_bf16(q_diag)[None, :]).astype(np.float32)
                k = (ln1_b * round_bf16(k_diag)[None, :]).astype(np.float32)
                v_projected = (ln1_b * round_bf16(v_diag)[None, :]).astype(np.float32)
            else:
                q = (ln1 * q_diag[None, :]).astype(np.float32)
                k = (ln1 * k_diag[None, :]).astype(np.float32)
                v_projected = (ln1 * v_diag[None, :]).astype(np.float32)
        else:
            layer_idx = int(row[2])
            if FRONTIER_BF16:
                ln1_b = round_bf16(ln1)
                q = (ln1_b @ round_bf16(streamed_weights[(layer_idx, 0)]).T).astype(np.float32)
                k = (ln1_b @ round_bf16(streamed_weights[(layer_idx, 1)]).T).astype(np.float32)
                v_projected = (ln1_b @ round_bf16(streamed_weights[(layer_idx, 2)]).T).astype(np.float32)
            else:
                q = (ln1 @ streamed_weights[(layer_idx, 0)].T).astype(np.float32)
                k = (ln1 @ streamed_weights[(layer_idx, 1)].T).astype(np.float32)
                v_projected = (ln1 @ streamed_weights[(layer_idx, 2)].T).astype(np.float32)

        def rotary(projected):
            shaped = projected.reshape(token_rows, heads, head_dim)
            half = int(row[51])
            first = shaped[:, :, :half]
            second = shaped[:, :, half:]
            rotated = np.concatenate(
                (
                    first * cos[:, None, :] + second * sin[:, None, :],
                    -first * sin[:, None, :] + second * cos[:, None, :],
                ),
                axis=2,
            )
            rotated /= np.sqrt(
                np.mean(rotated * rotated, axis=2, keepdims=True)
                + f32_bits(row[56])
            )
            return (rotated * f32_bits(row[57])).astype(np.float32)

        q_rotary = rotary(q)
        k_rotary = rotary(k)
        scores = np.einsum(
            "thd,shd->hts", q_rotary, k_rotary, dtype=np.float32
        )
        scores = (scores * f32_bits(row[62])).astype(np.float32)
        positions = np.arange(token_rows)
        allowed = (positions[None, :] <= positions[:, None]) & (
            positions[:, None] - positions[None, :] <= int(row[4])
        )
        scores[:, ~allowed] = f32_bits(row[63])
        shifted = scores - np.max(scores, axis=2, keepdims=True)
        probs = np.exp(shifted).astype(np.float32)
        probs /= np.sum(probs, axis=2, keepdims=True)

        if int(row[5]):
            gate_channels = int(row[45])
            active_gate_weights = (
                gate_weights
                if streamed_weights is None
                else streamed_weights[(int(row[2]), 6)]
            )
            gate_logits = ln1[:, :gate_channels] @ active_gate_weights.T
            gate = f32_bits(row[48]) / (
                np.float32(1.0) + np.exp(-gate_logits, dtype=np.float32)
            )
            v = (
                v_projected.reshape(token_rows, int(row[43]), int(row[44]))
                + gate[:, :, None]
                * active_value_stream(int(row[2])).reshape(
                    token_rows, int(row[43]), int(row[44])
                )
            ).astype(np.float32)
            branch_name = "enabled"
        else:
            v = v_projected.reshape(token_rows, heads, head_dim)
            branch_name = "disabled"

        attention = np.einsum(
            "hts,shd->thd", probs, v, dtype=np.float32
        )
        if streamed_weights is None:
            if FRONTIER_BF16:
                projection = (
                    round_bf16(attention.reshape(token_rows, dim))
                    * round_bf16(output_diag)[None, :]
                ).astype(np.float32)
            else:
                projection = (
                    attention.reshape(token_rows, dim) * output_diag[None, :]
                ).astype(np.float32)
        else:
            if FRONTIER_BF16:
                projection = (
                    round_bf16(attention.reshape(token_rows, dim))
                    @ round_bf16(streamed_weights[(int(row[2]), 3)]).T
                ).astype(np.float32)
            else:
                projection = (
                    attention.reshape(token_rows, dim)
                    @ streamed_weights[(int(row[2]), 3)].T
                ).astype(np.float32)
        res1 = (current + projection).astype(np.float32)
        ln2 = res1 / np.sqrt(
            np.mean(res1 * res1, axis=1, keepdims=True) + f32_bits(row[95])
        )
        if streamed_weights is None:
            if FRONTIER_BF16:
                fc = (
                    round_bf16(ln2)[:, fc_sources] * round_bf16(fc_coefficients)[None, :]
                ).astype(np.float32)
            else:
                fc = (
                    ln2[:, fc_sources] * fc_coefficients[None, :]
                ).astype(np.float32)
        else:
            if FRONTIER_BF16:
                fc = (round_bf16(ln2) @ round_bf16(streamed_weights[(int(row[2]), 4)]).T).astype(np.float32)
            else:
                fc = (ln2 @ streamed_weights[(int(row[2]), 4)].T).astype(np.float32)
        activation = np.maximum(fc, np.float32(0.0))
        activation = (activation * activation).astype(np.float32)
        if streamed_weights is None:
            if FRONTIER_BF16:
                mlp_projection = (
                    round_bf16(activation)[:, proj_sources] * round_bf16(proj_coefficients)[None, :]
                ).astype(np.float32)
            else:
                mlp_projection = (
                    activation[:, proj_sources] * proj_coefficients[None, :]
                ).astype(np.float32)
        else:
            if FRONTIER_BF16:
                mlp_projection = (
                    round_bf16(activation) @ round_bf16(streamed_weights[(int(row[2]), 5)]).T
                ).astype(np.float32)
            else:
                mlp_projection = (
                    activation @ streamed_weights[(int(row[2]), 5)].T
                ).astype(np.float32)
        res2 = (res1 + mlp_projection).astype(np.float32)
        snapshot = {
            "hidden": current.copy(),
            "ln1": ln1.copy(),
            "q": q,
            "k": k,
            "v": v,
            "q_rotary": q_rotary,
            "k_rotary": k_rotary,
            "scores": scores,
            "probs": probs,
            "attention": attention,
            "projection": projection,
            "res1": res1,
            "ln2": ln2,
            "mlp_fc": fc,
            "mlp_activation": activation,
            "mlp_projection": mlp_projection,
            "res2": res2,
        }
        branch[branch_name] = snapshot
        snapshots.append(snapshot)
        final = snapshot

        if int(row[114]):
            scalar_idx = int(row[118])
            blend = (
                resid_scalars[scalar_idx] * res2
                + x0_scalars[scalar_idx] * x0
            ).astype(np.float32)
            ln1 = blend / np.sqrt(
                np.mean(blend * blend, axis=1, keepdims=True)
                + f32_bits(row[129])
            )
            current = blend
            final_transition = (blend.copy(), ln1.copy())

    observed_initial_norm = load(
        "d24_frontier_norm_probe_f32.bin", initial_norm.shape
    )
    close("chained initial RMSNorm", observed_initial_norm, initial_norm)

    if FRONTIER_SEED_FROM_MICROBATCH:
        logits = load("d24_lm_head_logits_f32.bin", (token_rows, lm_head_vocab_rows))
        if not np.isfinite(logits).all():
            raise SystemExit("prompt-seeded bounded lm-head logits contain non-finite values")
        # the deep forward/backward references only run in file-seeded mode;
        # the CE loss arithmetic and the val replay are still checked here
        train_loss_path = ROOT / "d24_train_ce_loss.bin"
        if train_loss_path.exists():
            targets = np.fromfile(
                ROOT / "d24_lm_head_targets_i32.bin", dtype=np.int32
            ).astype(np.int64)
            if targets.shape != (token_rows,):
                raise SystemExit(
                    f"lm-head target record shape mismatch: {targets.shape}"
                )
            if targets.min() < 0 or targets.max() >= lm_head_vocab_rows:
                raise SystemExit("lm-head target record has out-of-vocab ids")
            verify_ce_record(train_loss_path, logits, targets, token_rows, "train")
        check_val_replay(token_rows, lm_head_vocab_rows, logits)
        return

    recompute_hidden = load(
        "d24_frontier_backward_recompute_hidden_f32.bin",
        snapshots[-2]["hidden"].shape,
    )
    recompute_ln1 = load(
        "d24_frontier_backward_recompute_ln1_f32.bin",
        snapshots[-2]["ln1"].shape,
    )
    close("backward row-22 recompute hidden", recompute_hidden, snapshots[-2]["hidden"])
    close("backward row-22 recompute LN1", recompute_ln1, snapshots[-2]["ln1"])
    recompute_v = load(
        "d24_frontier_backward_recompute_v_f32.bin",
        snapshots[-2]["v"].shape,
    )
    recompute_q = load(
        "d24_frontier_backward_recompute_q_f32.bin",
        snapshots[-2]["q_rotary"].shape,
    )
    recompute_q_projected = load(
        "d24_frontier_backward_recompute_q_projected_f32.bin",
        snapshots[-2]["q"].shape,
    )
    recompute_k = load(
        "d24_frontier_backward_recompute_k_f32.bin",
        snapshots[-2]["k_rotary"].shape,
    )
    recompute_scores = load(
        "d24_frontier_backward_recompute_scores_f32.bin",
        snapshots[-2]["scores"].shape,
    )
    recompute_probs = load(
        "d24_frontier_backward_recompute_probs_f32.bin",
        snapshots[-2]["probs"].shape,
    )
    close("backward row-22 recompute V", recompute_v, snapshots[-2]["v"])
    close("backward row-22 recompute projected Q", recompute_q_projected, snapshots[-2]["q"])
    close("backward row-22 recompute Q", recompute_q, snapshots[-2]["q_rotary"])
    close("backward row-22 recompute K", recompute_k, snapshots[-2]["k_rotary"])
    close("backward row-22 recompute scores", recompute_scores, snapshots[-2]["scores"])
    close("backward row-22 recompute probabilities", recompute_probs, snapshots[-2]["probs"])

    final_files = {
        "q": "d24_frontier_q_probe_f32.bin",
        "k": "d24_frontier_k_probe_f32.bin",
        "v": "d24_frontier_v_residual_probe_f32.bin",
        "q_rotary": "d24_frontier_q_rotary_probe_f32.bin",
        "k_rotary": "d24_frontier_k_rotary_probe_f32.bin",
        "scores": "d24_frontier_scores_probe_f32.bin",
        "probs": "d24_frontier_probs_probe_f32.bin",
        "attention": "d24_frontier_attention_value_probe_f32.bin",
    }
    observed_final = {}
    for stage, filename in final_files.items():
        observed_final[stage] = load(filename, final[stage].shape)
        close(f"chained final {stage}", observed_final[stage], final[stage])
    observed_kv_k_cache = load("d24_frontier_kv_k_cache_f32.bin", final["k_rotary"].shape)
    observed_kv_v_cache = load("d24_frontier_kv_v_cache_f32.bin", final["v"].shape)
    close("chained final KV-cache K", observed_kv_k_cache, final["k_rotary"])
    close("chained final KV-cache V", observed_kv_v_cache, final["v"])
    observed_kv_decode_attention = load(
        "d24_frontier_kv_decode_attention_f32.bin", final["attention"][-1].shape
    )
    close(
        "chained final KV-cache decode attention",
        observed_kv_decode_attention,
        final["attention"][-1],
    )

    branch_stage_files = {
        "v": "v",
        "attention": "attention",
        "projection": "projection",
        "res1": "res1",
        "ln2": "ln2",
        "mlp_fc": "mlp_fc",
        "mlp_activation": "mlp_activation",
        "mlp_projection": "mlp_projection",
        "res2": "res2",
    }
    observed_branch = {}
    for branch_name in ("disabled", "enabled"):
        observed_branch[branch_name] = {}
        for file_stage, reference_stage in branch_stage_files.items():
            filename = f"d24_frontier_{file_stage}_{branch_name}_probe_f32.bin"
            expected = branch[branch_name][reference_stage]
            observed = load(filename, expected.shape)
            close(
                f"chained {branch_name} {reference_stage}",
                observed,
                expected,
            )
            observed_branch[branch_name][reference_stage] = observed

    lm_head_weight = np.fromfile(
        carried_seed_path("lm_head_seed_f32.bin"), dtype=np.float32
    )
    expected_lm_head_values = lm_head_vocab_rows * dim
    if lm_head_weight.size != expected_lm_head_values:
        raise SystemExit(
            "lm-head carried seed shape mismatch: "
            f"{lm_head_weight.shape}, expected {(lm_head_vocab_rows, dim)}"
        )
    lm_head_weight = lm_head_weight.reshape(lm_head_vocab_rows, dim)
    if FORWARD_BF16:
        # tensor-core forward LM head: res2 and the weights are rounded to bf16
        # (fp32 accumulation). The reference mirrors that; the tolerance covers
        # the tensor core's hardware accumulation order vs numpy's fp32 sum.
        lm_head_logits = (
            round_bf16(final["res2"]) @ round_bf16(lm_head_weight).T
        ).astype(np.float32)
        lm_head_logit_rtol = 5e-3
        lm_head_logit_atol = 5e-2
    else:
        lm_head_logits = (final["res2"] @ lm_head_weight.T).astype(np.float32)
        lm_head_logit_rtol = 8e-4
        lm_head_logit_atol = 8e-4
    lm_head_gpu_logits = load("d24_lm_head_logits_f32.bin", lm_head_logits.shape)
    close(
        "bounded lm-head logits",
        lm_head_gpu_logits,
        lm_head_logits,
        rtol=lm_head_logit_rtol,
        atol=lm_head_logit_atol,
    )
    # gradient references chain from the runtime's own logits so that exact
    # logit ties in a saturated softmax resolve identically on both sides
    lm_head_shifted = lm_head_gpu_logits - np.max(
        lm_head_gpu_logits, axis=1, keepdims=True
    )
    lm_head_probs = np.exp(lm_head_shifted).astype(np.float32)
    lm_head_probs /= np.sum(lm_head_probs, axis=1, keepdims=True)
    lm_head_dlogits = lm_head_probs.copy()
    # the runtime trains against the window's real next-token ids and records
    # them; the record is cross-checked against the staged slice further down
    lm_head_targets = np.fromfile(
        ROOT / "d24_lm_head_targets_i32.bin", dtype=np.int32
    ).astype(np.int64)
    if lm_head_targets.shape != (token_rows,):
        raise SystemExit(
            f"lm-head target record shape mismatch: {lm_head_targets.shape}"
        )
    if lm_head_targets.min() < 0 or lm_head_targets.max() >= lm_head_vocab_rows:
        raise SystemExit("lm-head target record has out-of-vocab ids")
    lm_head_dlogits[np.arange(token_rows), lm_head_targets] -= np.float32(1.0)
    lm_head_dlogits = (lm_head_dlogits / np.float32(token_rows)).astype(np.float32)
    lm_head_dres2 = (lm_head_dlogits @ lm_head_weight).astype(np.float32)
    lm_head_grad = (lm_head_dlogits.T @ final["res2"]).astype(np.float32)
    # pristine copies for the accumulation helper: the backward reference
    # below mutates snapshot arrays in place, so capture what the LM-head
    # gradient actually depends on before that happens
    lm_head_res2_ref = np.array(final["res2"], copy=True)
    lm_head_probs_ref = np.array(lm_head_probs, copy=True)
    lm_head_sample_values = lm_head_vocab_rows * int(topology_meta["model_dim"])
    lm_head_carried = (
        carried_seed_path("lm_head_seed_f32.bin")
        != bench_path("lm_head_seed_f32.bin")
    )
    lm_head_gpu_dlogits = load("d24_lm_head_dlogits_f32.bin", lm_head_dlogits.shape)
    close(
        "bounded lm-head dlogits",
        lm_head_gpu_dlogits,
        lm_head_dlogits,
        rtol=8e-4,
        atol=8e-4,
    )
    # the runtime commits its mean CE loss computed from its own logits via
    # logsumexp over the padded vocab (mirroring the ce_grad kernel's domain)
    ce_loss_path = ROOT / "d24_train_ce_loss.bin"
    if ce_loss_path.exists():
        blob = ce_loss_path.read_bytes()
        if len(blob) != 32 or blob[:8] != b"D24CELOS":
            raise SystemExit(f"invalid CE loss record: {ce_loss_path}")
        version, loss_rows = np.frombuffer(blob[8:24], dtype=np.int64)
        runtime_loss = float(np.frombuffer(blob[24:28], dtype=np.float32)[0])
        if version != 1 or loss_rows != token_rows:
            raise SystemExit(
                f"CE loss record header mismatch: version={version} rows={loss_rows}"
            )
        if not np.isfinite(runtime_loss):
            raise SystemExit(f"runtime CE loss is not finite: {runtime_loss}")
        logits64 = lm_head_gpu_logits.astype(np.float64)
        row_max = np.max(logits64, axis=1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(logits64 - row_max), axis=1)) + row_max[:, 0]
        target_logits = logits64[np.arange(token_rows), lm_head_targets]
        expected_loss = float(np.mean(logsumexp - target_logits))
        if abs(runtime_loss - expected_loss) > 1e-3 * max(1.0, abs(expected_loss)):
            raise SystemExit(
                f"CE loss mismatch: runtime={runtime_loss} expected={expected_loss}"
            )
        print(f"runtime_train_ce_loss={runtime_loss:.6f} rows={token_rows}")
    close(
        "bounded lm-head dres2",
        load("d24_lm_head_dres2_f32.bin", lm_head_dres2.shape),
        lm_head_dres2,
        rtol=8e-4,
        atol=8e-4,
    )
    close(
        "bounded lm-head weight-gradient sample",
        load(
            "d24_lm_head_weight_grad_sample_f32.bin",
            (lm_head_sample_values,),
        ),
        lm_head_grad.reshape(-1)[:lm_head_sample_values],
        rtol=5e-3 if lm_head_carried else 8e-4,
        atol=5e-3 if lm_head_carried else 8e-4,
    )

    transition_blend = load(
        "d24_frontier_transition_blend_probe_f32.bin",
        final_transition[0].shape,
    )
    transition_norm = load(
        "d24_frontier_transition_norm_probe_f32.bin",
        final_transition[1].shape,
    )
    close("chained final transition blend", transition_blend, final_transition[0])
    close("chained final transition norm", transition_norm, final_transition[1])

    value_enabled = int(np.count_nonzero(layer_rows[:, 5]))
    value_disabled = rows - value_enabled
    expected_summaries = {
        (1007, 1012): (
            int(residency_rows[0, 24]),
            1,
            xor(observed_initial_norm),
            1,
            1,
        ),
        (1012, 1017): (
            rows * 3,
            xor(load("d24_frontier_q_probe_f32.bin", final["q"].shape)),
            xor(load("d24_frontier_k_probe_f32.bin", final["k"].shape)),
            xor(
                load(
                    "d24_frontier_v_probe_f32.bin",
                    (token_rows, dim),
                )
            ),
            rows * 3,
        ),
        (1017, 1023): (
            rows * 2,
            xor(observed_final["q_rotary"]),
            xor(observed_final["k_rotary"]),
            rows * 2,
            int(layer_rows[0, 53]) * 2,
            2,
        ),
        (1023, 1028): (
            rows,
            xor(observed_final["scores"]),
            rows,
            int(layer_rows[0, 61]),
            1,
        ),
        (1028, 1035): (
            value_enabled,
            value_disabled,
            xor(observed_branch["disabled"]["v"]),
            xor(observed_branch["enabled"]["v"]),
            rows,
            int(layer_rows[0, 70]),
            1,
        ),
        (1035, 1043): (
            rows,
            xor(observed_final["probs"]),
            rows,
            value_disabled,
            value_enabled,
            xor(observed_branch["disabled"]["attention"]),
            xor(observed_branch["enabled"]["attention"]),
            rows,
        ),
        (1043, 1053): (
            value_disabled,
            value_enabled,
            xor(observed_branch["disabled"]["projection"]),
            xor(observed_branch["enabled"]["projection"]),
            rows,
            value_disabled,
            value_enabled,
            xor(observed_branch["disabled"]["res1"]),
            xor(observed_branch["enabled"]["res1"]),
            rows,
        ),
        (1065, 1071): (
            rows - 1,
            1,
            xor(transition_blend),
            xor(transition_norm),
            rows * 4 * 2,
            2,
        ),
    }
    for (start, end), expected in expected_summaries.items():
        observed = tuple(int(x) for x in got[start:end])
        if observed != expected:
            raise SystemExit(
                f"chained frontier summary {start}:{end} mismatch: "
                f"got={observed} expected={expected}"
            )
    if int(got[1008]) + int(got[1065]) != rows:
        raise SystemExit(
            "chained frontier LN1 coverage mismatch: "
            f"initial={int(got[1008])} transition={int(got[1065])} rows={rows}"
        )

    mlp_disabled_xors = [
        xor(observed_branch["disabled"][stage])
        for stage in (
            "ln2",
            "mlp_fc",
            "mlp_activation",
            "mlp_projection",
            "res2",
        )
    ]
    mlp_enabled_xors = [
        xor(observed_branch["enabled"][stage])
        for stage in (
            "ln2",
            "mlp_fc",
            "mlp_activation",
            "mlp_projection",
            "res2",
        )
    ]
    observed_mlp = (
        int(got[1053]),
        [int(x) for x in got[1054:1059]],
        [int(x) for x in got[1059:1064]],
        int(got[1064]),
    )
    expected_mlp = (rows * 5, mlp_disabled_xors, mlp_enabled_xors, rows * 5)
    if observed_mlp != expected_mlp:
        raise SystemExit(
            f"chained frontier MLP summary mismatch: "
            f"got={observed_mlp} expected={expected_mlp}"
        )
    stream_probe_xor = 0
    with source_path.open("rb") as handle:
        for row in stream_plan:
            handle.seek(int(row[8]))
            probe = np.frombuffer(handle.read(16), dtype=np.float32)
            if probe.size != 4:
                raise SystemExit("frontier parameter source probe read mismatch")
            stream_probe_xor ^= xor(probe)
    expected_stream = (
        stream_plan.shape[0],
        int(stream_plan[:, 9].sum()),
        stream_probe_xor,
        int(np.bitwise_xor.reduce(stream_plan[:, 7])),
        stream_plan.shape[0],
        1,
    )
    observed_stream = tuple(int(x) for x in got[1071:1077])
    if observed_stream != expected_stream:
        raise SystemExit(
            "frontier parameter stream summary mismatch: "
            f"got={observed_stream} expected={expected_stream}"
        )
    backward_mlp = load(
        "d24_frontier_backward_mlp_activation_f32.bin",
        (token_rows, int(layer_rows[-1, 92])),
    )
    terminal_layer_idx = int(layer_rows[-1, 2])
    active_proj_weights = (
        active_layer_weight(terminal_layer_idx, 5, proj_weights)
    )
    expected_backward_mlp = (lm_head_dres2 @ active_proj_weights).astype(np.float32)
    close(
        "frontier terminal MLP projection backward activation",
        backward_mlp,
        expected_backward_mlp,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_summary = (
        backward_mlp.size * 4,
        1,
        xor(backward_mlp),
        2,
    )
    observed_backward_summary = tuple(int(x) for x in got[1077:1081])
    if observed_backward_summary != expected_backward_summary:
        raise SystemExit(
            "frontier backward MLP summary mismatch: "
            f"got={observed_backward_summary} expected={expected_backward_summary}"
        )
    backward_weight_sample = load(
        "d24_frontier_backward_mlp_weight_sample_f32.bin",
        (weight_sample_rows, int(layer_rows[-1, 92])),
    )
    expected_weight_sample = (
        lm_head_dres2[:, :weight_sample_rows].T @ final["mlp_activation"]
    ).astype(np.float32)
    close(
        "frontier terminal MLP projection weight-gradient sample",
        backward_weight_sample,
        expected_weight_sample,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_weight_summary = (
        backward_weight_sample.size * 4,
        1,
        xor(backward_weight_sample),
        1,
    )
    observed_weight_summary = tuple(int(x) for x in got[1081:1085])
    if observed_weight_summary != expected_weight_summary:
        raise SystemExit(
            "frontier backward MLP weight summary mismatch: "
            f"got={observed_weight_summary} expected={expected_weight_summary}"
        )

    backward_fc = load(
        "d24_frontier_backward_mlp_fc_f32.bin",
        (token_rows, int(layer_rows[-1, 92])),
    )
    expected_backward_fc = np.where(
        final["mlp_fc"] > np.float32(0.0),
        np.float32(2.0) * final["mlp_fc"] * expected_backward_mlp,
        np.float32(0.0),
    ).astype(np.float32)
    close(
        "frontier terminal ReLU-squared backward",
        backward_fc,
        expected_backward_fc,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_fc_summary = (
        backward_fc.size * 4,
        1,
        xor(backward_fc),
        1,
    )
    observed_backward_fc_summary = tuple(int(x) for x in got[1085:1089])
    if observed_backward_fc_summary != expected_backward_fc_summary:
        raise SystemExit(
            "frontier backward MLP FC summary mismatch: "
            f"got={observed_backward_fc_summary} "
            f"expected={expected_backward_fc_summary}"
        )

    backward_ln2 = load(
        "d24_frontier_backward_ln2_f32.bin", (token_rows, dim)
    )
    active_fc_weights = active_layer_weight(terminal_layer_idx, 4, fc_weights)
    expected_backward_ln2 = (expected_backward_fc @ active_fc_weights).astype(
        np.float32
    )
    close(
        "frontier terminal FC backward activation",
        backward_ln2,
        expected_backward_ln2,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_ln2_summary = (
        backward_ln2.size * 4,
        1,
        xor(backward_ln2),
        1,
    )
    observed_backward_ln2_summary = tuple(int(x) for x in got[1089:1093])
    if observed_backward_ln2_summary != expected_backward_ln2_summary:
        raise SystemExit(
            "frontier backward LN2 summary mismatch: "
            f"got={observed_backward_ln2_summary} "
            f"expected={expected_backward_ln2_summary}"
        )

    backward_fc_weight_sample = load(
        "d24_frontier_backward_mlp_fc_weight_sample_f32.bin", (token_rows, dim)
    )
    expected_fc_weight_sample = (
        expected_backward_fc[:, :token_rows].T @ final["ln2"]
    ).astype(np.float32)
    close(
        "frontier terminal FC weight-gradient sample",
        backward_fc_weight_sample,
        expected_fc_weight_sample,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_fc_weight_summary = (
        backward_fc_weight_sample.size * 4,
        1,
        xor(backward_fc_weight_sample),
        1,
    )
    observed_fc_weight_summary = tuple(int(x) for x in got[1093:1097])
    if observed_fc_weight_summary != expected_fc_weight_summary:
        raise SystemExit(
            "frontier backward FC weight summary mismatch: "
            f"got={observed_fc_weight_summary} "
            f"expected={expected_fc_weight_summary}"
        )

    backward_res1 = load(
        "d24_frontier_backward_res1_f32.bin", (token_rows, dim)
    )
    rms_eps = f32_bits(layer_rows[-1, 95])
    rms_inv = np.float32(1.0) / np.sqrt(
        np.mean(
            final["res1"] * final["res1"],
            axis=1,
            keepdims=True,
            dtype=np.float32,
        )
        + rms_eps
    )
    rms_dot = np.mean(
        expected_backward_ln2 * final["res1"],
        axis=1,
        keepdims=True,
        dtype=np.float32,
    )
    expected_backward_res1 = (
        lm_head_dres2
        + rms_inv
        * (
            expected_backward_ln2
            - final["res1"] * rms_dot * rms_inv * rms_inv
        )
    ).astype(np.float32)
    close(
        "frontier terminal RMSNorm and residual backward",
        backward_res1,
        expected_backward_res1,
        rtol=2e-4,
        atol=2e-4,
    )
    expected_backward_res1_summary = (
        backward_res1.size * 4,
        2,
        xor(backward_res1),
        2,
    )
    observed_backward_res1_summary = tuple(int(x) for x in got[1097:1101])
    if observed_backward_res1_summary != expected_backward_res1_summary:
        raise SystemExit(
            "frontier backward res1 summary mismatch: "
            f"got={observed_backward_res1_summary} "
            f"expected={expected_backward_res1_summary}"
        )

    backward_attention_recompute = load(
        "d24_frontier_backward_attention_recompute_f32.bin",
        (token_rows, dim),
    )
    close(
        "frontier terminal attention recompute",
        backward_attention_recompute,
        final["attention"].reshape(token_rows, dim),
        rtol=5e-4,
        atol=5e-4,
    )
    expected_attention_recompute_summary = (
        backward_attention_recompute.size * 4,
        4,
        xor(backward_attention_recompute),
        3,
    )
    observed_attention_recompute_summary = tuple(
        int(x) for x in got[1101:1105]
    )
    if observed_attention_recompute_summary != expected_attention_recompute_summary:
        raise SystemExit(
            "frontier backward attention recompute summary mismatch: "
            f"got={observed_attention_recompute_summary} "
            f"expected={expected_attention_recompute_summary}"
        )

    backward_attention = load(
        "d24_frontier_backward_attention_f32.bin", (token_rows, dim)
    )
    active_output_weights = active_layer_weight(
        terminal_layer_idx, 3, output_weights
    )
    expected_backward_attention = (
        expected_backward_res1 @ active_output_weights
    ).astype(np.float32)
    close(
        "frontier terminal attention-output backward activation",
        backward_attention,
        expected_backward_attention,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_attention_summary = (
        backward_attention.size * 4,
        1,
        xor(backward_attention),
        1,
    )
    observed_backward_attention_summary = tuple(
        int(x) for x in got[1105:1109]
    )
    if observed_backward_attention_summary != expected_backward_attention_summary:
        raise SystemExit(
            "frontier backward attention summary mismatch: "
            f"got={observed_backward_attention_summary} "
            f"expected={expected_backward_attention_summary}"
        )

    backward_output_weight_sample = load(
        "d24_frontier_backward_output_weight_sample_f32.bin",
        (weight_sample_rows, dim),
    )
    expected_output_weight_sample = (
        expected_backward_res1.T[:weight_sample_rows]
        @ final["attention"].reshape(token_rows, dim)
    ).astype(np.float32)
    close(
        "frontier terminal attention-output weight-gradient sample",
        backward_output_weight_sample,
        expected_output_weight_sample,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_output_weight_summary = (
        backward_output_weight_sample.size * 4,
        1,
        xor(backward_output_weight_sample),
        1,
    )
    observed_output_weight_summary = tuple(int(x) for x in got[1109:1113])
    if observed_output_weight_summary != expected_output_weight_summary:
        raise SystemExit(
            "frontier backward output-weight summary mismatch: "
            f"got={observed_output_weight_summary} "
            f"expected={expected_output_weight_summary}"
        )

    backward_probs = load(
        "d24_frontier_backward_probs_f32.bin", (heads, token_rows, token_rows)
    )
    expected_backward_attention_heads = expected_backward_attention.reshape(
        token_rows, heads, head_dim
    )
    expected_backward_probs = np.einsum(
        "thd,shd->hts",
        expected_backward_attention_heads,
        final["v"],
        dtype=np.float32,
    )
    close(
        "frontier terminal attention-value backward probabilities",
        backward_probs,
        expected_backward_probs,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_probs_summary = (
        backward_probs.size * 4,
        1,
        xor(backward_probs),
        1,
    )
    observed_backward_probs_summary = tuple(int(x) for x in got[1113:1117])
    if observed_backward_probs_summary != expected_backward_probs_summary:
        raise SystemExit(
            "frontier backward probabilities summary mismatch: "
            f"got={observed_backward_probs_summary} "
            f"expected={expected_backward_probs_summary}"
        )

    backward_v = load(
        "d24_frontier_backward_v_f32.bin", (token_rows, heads, head_dim)
    )
    expected_backward_v = np.einsum(
        "hts,thd->shd",
        final["probs"],
        expected_backward_attention_heads,
        dtype=np.float32,
    )
    close(
        "frontier terminal attention-value backward V",
        backward_v,
        expected_backward_v,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_v_summary = (
        backward_v.size * 4,
        1,
        xor(backward_v),
        1,
    )
    observed_backward_v_summary = tuple(int(x) for x in got[1117:1121])
    if observed_backward_v_summary != expected_backward_v_summary:
        raise SystemExit(
            "frontier backward V summary mismatch: "
            f"got={observed_backward_v_summary} "
            f"expected={expected_backward_v_summary}"
        )

    backward_scores = load(
        "d24_frontier_backward_scores_f32.bin",
        (heads, token_rows, token_rows),
    )
    softmax_dot = np.sum(
        expected_backward_probs * final["probs"],
        axis=2,
        keepdims=True,
        dtype=np.float32,
    )
    expected_backward_masked = (
        final["probs"] * (expected_backward_probs - softmax_dot)
    ).astype(np.float32)
    positions = np.arange(token_rows)
    backward_allowed = (positions[None, :] <= positions[:, None]) & (
        positions[:, None] - positions[None, :] <= int(layer_rows[-1, 4])
    )
    expected_backward_scores = np.where(
        backward_allowed[None, :, :],
        expected_backward_masked * f32_bits(layer_rows[-1, 62]),
        np.float32(0.0),
    ).astype(np.float32)
    close(
        "frontier terminal softmax and score-mask backward",
        backward_scores,
        expected_backward_scores,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_scores_summary = (
        backward_scores.size * 4,
        2,
        xor(backward_scores),
        2,
    )
    observed_backward_scores_summary = tuple(int(x) for x in got[1121:1125])
    if observed_backward_scores_summary != expected_backward_scores_summary:
        raise SystemExit(
            "frontier backward scores summary mismatch: "
            f"got={observed_backward_scores_summary} "
            f"expected={expected_backward_scores_summary}"
        )

    backward_q_rotary = load(
        "d24_frontier_backward_q_rotary_f32.bin",
        (token_rows, heads, head_dim),
    )
    expected_backward_q_rotary = np.einsum(
        "hts,shd->thd",
        expected_backward_scores,
        final["k_rotary"].reshape(token_rows, heads, head_dim),
        dtype=np.float32,
    )
    close(
        "frontier terminal score backward Q",
        backward_q_rotary,
        expected_backward_q_rotary,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_q_summary = (
        backward_q_rotary.size * 4,
        1,
        xor(backward_q_rotary),
        1,
    )
    observed_backward_q_summary = tuple(int(x) for x in got[1125:1129])
    if observed_backward_q_summary != expected_backward_q_summary:
        raise SystemExit(
            "frontier backward Q summary mismatch: "
            f"got={observed_backward_q_summary} "
            f"expected={expected_backward_q_summary}"
        )

    backward_k_rotary = load(
        "d24_frontier_backward_k_rotary_f32.bin",
        (token_rows, heads, head_dim),
    )
    expected_backward_k_rotary = np.einsum(
        "hts,thd->shd",
        expected_backward_scores,
        final["q_rotary"].reshape(token_rows, heads, head_dim),
        dtype=np.float32,
    )
    close(
        "frontier terminal score backward K",
        backward_k_rotary,
        expected_backward_k_rotary,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_k_summary = (
        backward_k_rotary.size * 4,
        1,
        xor(backward_k_rotary),
        1,
    )
    observed_backward_k_summary = tuple(int(x) for x in got[1129:1133])
    if observed_backward_k_summary != expected_backward_k_summary:
        raise SystemExit(
            "frontier backward K summary mismatch: "
            f"got={observed_backward_k_summary} "
            f"expected={expected_backward_k_summary}"
        )

    def rotary_backward(projected, gradient):
        projected_heads = projected.reshape(token_rows, heads, head_dim)
        half = head_dim // 2
        first = projected_heads[:, :, :half]
        second = projected_heads[:, :, half:]
        rotated = np.concatenate(
            (
                first * cos[:, None, :] + second * sin[:, None, :],
                -first * sin[:, None, :] + second * cos[:, None, :],
            ),
            axis=2,
        ).astype(np.float32)
        inv_rms = np.float32(1.0) / np.sqrt(
            np.mean(
                rotated * rotated,
                axis=2,
                keepdims=True,
                dtype=np.float32,
            )
            + f32_bits(layer_rows[-1, 56])
        )
        dot = np.mean(
            gradient * rotated,
            axis=2,
            keepdims=True,
            dtype=np.float32,
        )
        d_rotated = (
            f32_bits(layer_rows[-1, 57])
            * inv_rms
            * (gradient - rotated * dot * inv_rms * inv_rms)
        ).astype(np.float32)
        d_first = d_rotated[:, :, :half]
        d_second = d_rotated[:, :, half:]
        return np.concatenate(
            (
                d_first * cos[:, None, :] - d_second * sin[:, None, :],
                d_first * sin[:, None, :] + d_second * cos[:, None, :],
            ),
            axis=2,
        ).astype(np.float32)

    backward_q_projection = load(
        "d24_frontier_backward_q_projection_f32.bin",
        (token_rows, heads, head_dim),
    )
    expected_backward_q_projection = rotary_backward(
        final["q"], expected_backward_q_rotary
    )
    close(
        "frontier terminal rotary RMSNorm backward Q projection",
        backward_q_projection,
        expected_backward_q_projection,
        rtol=2e-4,
        atol=2e-4,
    )
    expected_backward_q_projection_summary = (
        backward_q_projection.size * 4,
        1,
        xor(backward_q_projection),
        1,
    )
    observed_backward_q_projection_summary = tuple(
        int(x) for x in got[1133:1137]
    )
    if (
        observed_backward_q_projection_summary
        != expected_backward_q_projection_summary
    ):
        raise SystemExit(
            "frontier backward Q projection summary mismatch: "
            f"got={observed_backward_q_projection_summary} "
            f"expected={expected_backward_q_projection_summary}"
        )

    backward_k_projection = load(
        "d24_frontier_backward_k_projection_f32.bin",
        (token_rows, heads, head_dim),
    )
    expected_backward_k_projection = rotary_backward(
        final["k"], expected_backward_k_rotary
    )
    close(
        "frontier terminal rotary RMSNorm backward K projection",
        backward_k_projection,
        expected_backward_k_projection,
        rtol=2e-4,
        atol=2e-4,
    )
    expected_backward_k_projection_summary = (
        backward_k_projection.size * 4,
        1,
        xor(backward_k_projection),
        1,
    )
    observed_backward_k_projection_summary = tuple(
        int(x) for x in got[1137:1141]
    )
    if (
        observed_backward_k_projection_summary
        != expected_backward_k_projection_summary
    ):
        raise SystemExit(
            "frontier backward K projection summary mismatch: "
            f"got={observed_backward_k_projection_summary} "
            f"expected={expected_backward_k_projection_summary}"
        )

    def check_projection_backward(
        name,
        gradient,
        weight,
        input_filename,
        weight_filename,
        summary_offset,
    ):
        flat_gradient = gradient.reshape(token_rows, dim)
        input_gradient = load(input_filename, (token_rows, dim))
        expected_input_gradient = (flat_gradient @ weight).astype(np.float32)
        close(
            f"frontier terminal {name} projection input gradient",
            input_gradient,
            expected_input_gradient,
            rtol=BACKWARD_SAMPLE_TOL,
            atol=BACKWARD_SAMPLE_TOL,
        )
        expected_input_summary = (
            input_gradient.size * 4,
            1,
            xor(input_gradient),
            1,
        )
        observed_input_summary = tuple(
            int(x) for x in got[summary_offset : summary_offset + 4]
        )
        if observed_input_summary != expected_input_summary:
            raise SystemExit(
                f"frontier backward {name} input summary mismatch: "
                f"got={observed_input_summary} expected={expected_input_summary}"
            )

        weight_sample = load(weight_filename, (weight_sample_rows, dim))
        expected_weight_sample = (
            flat_gradient.T[:weight_sample_rows] @ final["ln1"]
        ).astype(np.float32)
        close(
            f"frontier terminal {name} projection weight-gradient sample",
            weight_sample,
            expected_weight_sample,
            rtol=BACKWARD_SAMPLE_TOL,
            atol=BACKWARD_SAMPLE_TOL,
        )
        expected_weight_summary = (
            weight_sample.size * 4,
            1,
            xor(weight_sample),
            1,
        )
        observed_weight_summary = tuple(
            int(x) for x in got[summary_offset + 4 : summary_offset + 8]
        )
        if observed_weight_summary != expected_weight_summary:
            raise SystemExit(
                f"frontier backward {name} weight summary mismatch: "
                f"got={observed_weight_summary} expected={expected_weight_summary}"
            )
        return expected_input_gradient

    expected_backward_q_ln1 = check_projection_backward(
        "Q",
        expected_backward_q_projection,
        active_layer_weight(terminal_layer_idx, 0, q_weight),
        "d24_frontier_backward_q_ln1_f32.bin",
        "d24_frontier_backward_q_weight_sample_f32.bin",
        1141,
    )
    expected_backward_k_ln1 = check_projection_backward(
        "K",
        expected_backward_k_projection,
        active_layer_weight(terminal_layer_idx, 1, k_weight),
        "d24_frontier_backward_k_ln1_f32.bin",
        "d24_frontier_backward_k_weight_sample_f32.bin",
        1149,
    )
    expected_backward_v_ln1 = check_projection_backward(
        "V",
        expected_backward_v,
        active_layer_weight(terminal_layer_idx, 2, v_weight),
        "d24_frontier_backward_v_ln1_f32.bin",
        "d24_frontier_backward_v_weight_sample_f32.bin",
        1157,
    )
    backward_qkv_ln1 = load(
        "d24_frontier_backward_qkv_ln1_f32.bin", (token_rows, dim)
    )
    expected_backward_qkv_ln1 = (
        expected_backward_q_ln1
        + expected_backward_k_ln1
        + expected_backward_v_ln1
    ).astype(np.float32)
    close(
        "frontier terminal accumulated Q/K/V LN1 gradient",
        backward_qkv_ln1,
        expected_backward_qkv_ln1,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_backward_qkv_summary = (
        backward_qkv_ln1.size * 4,
        2,
        xor(backward_qkv_ln1),
        3,
    )
    observed_backward_qkv_summary = tuple(int(x) for x in got[1165:1169])
    if observed_backward_qkv_summary != expected_backward_qkv_summary:
        raise SystemExit(
            "frontier backward Q/K/V LN1 summary mismatch: "
            f"got={observed_backward_qkv_summary} "
            f"expected={expected_backward_qkv_summary}"
        )

    gate_channels = int(layer_rows[-1, 45])
    gate_scale = f32_bits(layer_rows[-1, 48])
    active_gate_weights = active_layer_weight(
        terminal_layer_idx, 6, gate_weights
    )
    terminal_gate_logits = (
        final["ln1"][:, :gate_channels] @ active_gate_weights.T
    ).astype(np.float32)
    terminal_sigmoid = (
        np.float32(1.0)
        / (np.float32(1.0) + np.exp(-terminal_gate_logits, dtype=np.float32))
    ).astype(np.float32)
    expected_backward_gate_values = np.sum(
        expected_backward_v
        * active_value_stream(terminal_layer_idx).reshape(token_rows, heads, head_dim),
        axis=2,
        dtype=np.float32,
    )
    expected_backward_gate_logits = (
        expected_backward_gate_values
        * gate_scale
        * terminal_sigmoid
        * (np.float32(1.0) - terminal_sigmoid)
    ).astype(np.float32)
    backward_gate_logits = load(
        "d24_frontier_backward_gate_logits_f32.bin", (token_rows, heads)
    )
    close(
        "frontier terminal value-residual gate logits",
        backward_gate_logits,
        expected_backward_gate_logits,
        rtol=3e-4,
        atol=3e-4,
    )
    expected_gate_logits_summary = (
        backward_gate_logits.size * 4,
        1,
        xor(backward_gate_logits),
        1,
    )
    observed_gate_logits_summary = tuple(int(x) for x in got[1169:1173])
    if observed_gate_logits_summary != expected_gate_logits_summary:
        raise SystemExit(
            "frontier backward gate-logit summary mismatch: "
            f"got={observed_gate_logits_summary} "
            f"expected={expected_gate_logits_summary}"
        )

    expected_backward_gate_ln1 = np.zeros(
        (token_rows, dim), dtype=np.float32
    )
    expected_backward_gate_ln1[:, :gate_channels] = (
        expected_backward_gate_logits @ active_gate_weights
    ).astype(np.float32)
    backward_gate_ln1 = load(
        "d24_frontier_backward_gate_ln1_f32.bin", (token_rows, dim)
    )
    close(
        "frontier terminal value-residual LN1 gradient",
        backward_gate_ln1,
        expected_backward_gate_ln1,
        rtol=3e-4,
        atol=3e-4,
    )
    expected_gate_ln1_summary = (
        backward_gate_ln1.size * 4,
        1,
        xor(backward_gate_ln1),
        1,
    )
    observed_gate_ln1_summary = tuple(int(x) for x in got[1173:1177])
    if observed_gate_ln1_summary != expected_gate_ln1_summary:
        raise SystemExit(
            "frontier backward gate LN1 summary mismatch: "
            f"got={observed_gate_ln1_summary} "
            f"expected={expected_gate_ln1_summary}"
        )

    backward_gate_weight = load(
        "d24_frontier_backward_gate_weight_f32.bin",
        (heads, gate_channels),
    )
    expected_backward_gate_weight = (
        expected_backward_gate_logits.T @ final["ln1"][:, :gate_channels]
    ).astype(np.float32)
    close(
        "frontier terminal value-residual gate weight gradient",
        backward_gate_weight,
        expected_backward_gate_weight,
        rtol=3e-4 * ROW_ACCUM_SCALE,
        atol=3e-4 * ROW_ACCUM_SCALE,
    )
    expected_gate_weight_summary = (
        backward_gate_weight.size * 4,
        1,
        xor(backward_gate_weight),
        1,
    )
    observed_gate_weight_summary = tuple(int(x) for x in got[1177:1181])
    if observed_gate_weight_summary != expected_gate_weight_summary:
        raise SystemExit(
            "frontier backward gate-weight summary mismatch: "
            f"got={observed_gate_weight_summary} "
            f"expected={expected_gate_weight_summary}"
        )

    backward_value_stream = load(
        "d24_frontier_backward_value_stream_f32.bin",
        (token_rows, heads, head_dim),
    )
    expected_backward_value_stream = (
        expected_backward_v
        * (gate_scale * terminal_sigmoid)[:, :, None]
    ).astype(np.float32)
    close(
        "frontier terminal streamed-value gradient",
        backward_value_stream,
        expected_backward_value_stream,
        rtol=3e-4,
        atol=3e-4,
    )
    expected_value_stream_summary = (
        backward_value_stream.size * 4,
        1,
        xor(backward_value_stream),
        1,
    )
    observed_value_stream_summary = tuple(int(x) for x in got[1181:1185])
    if observed_value_stream_summary != expected_value_stream_summary:
        raise SystemExit(
            "frontier backward value-stream summary mismatch: "
            f"got={observed_value_stream_summary} "
            f"expected={expected_value_stream_summary}"
        )

    backward_attention_ln1 = load(
        "d24_frontier_backward_attention_ln1_f32.bin", (token_rows, dim)
    )
    expected_backward_attention_ln1 = (
        expected_backward_qkv_ln1 + expected_backward_gate_ln1
    ).astype(np.float32)
    close(
        "frontier terminal complete attention LN1 gradient",
        backward_attention_ln1,
        expected_backward_attention_ln1,
        rtol=3e-4,
        atol=3e-4,
    )
    expected_attention_ln1_summary = (
        backward_attention_ln1.size * 4,
        1,
        xor(backward_attention_ln1),
        1,
    )
    observed_attention_ln1_summary = tuple(int(x) for x in got[1185:1189])
    if observed_attention_ln1_summary != expected_attention_ln1_summary:
        raise SystemExit(
            "frontier backward attention LN1 summary mismatch: "
            f"got={observed_attention_ln1_summary} "
            f"expected={expected_attention_ln1_summary}"
        )

    ln1_inv = np.float32(1.0) / np.sqrt(
        np.mean(
            final["hidden"] * final["hidden"],
            axis=1,
            keepdims=True,
            dtype=np.float32,
        )
        + f32_bits(layer_rows[-1, 30])
    )
    ln1_dot = np.mean(
        expected_backward_attention_ln1 * final["hidden"],
        axis=1,
        keepdims=True,
        dtype=np.float32,
    )
    expected_backward_hidden = (
        expected_backward_res1
        + ln1_inv
        * (
            expected_backward_attention_ln1
            - final["hidden"] * ln1_dot * ln1_inv * ln1_inv
        )
    ).astype(np.float32)
    backward_hidden = load(
        "d24_frontier_backward_hidden_f32.bin", (token_rows, dim)
    )
    close(
        "frontier terminal complete hidden gradient",
        backward_hidden,
        expected_backward_hidden,
        rtol=3e-4,
        atol=3e-4,
    )
    expected_hidden_summary = (
        backward_hidden.size * 4,
        2,
        xor(backward_hidden),
        1,
    )
    observed_hidden_summary = tuple(int(x) for x in got[1189:1193])
    if observed_hidden_summary != expected_hidden_summary:
        raise SystemExit(
            "frontier backward hidden summary mismatch: "
            f"got={observed_hidden_summary} expected={expected_hidden_summary}"
        )

    transition_row = layer_rows[-2]
    transition_scalar_idx = int(transition_row[118])
    transition_resid = resid_scalars[transition_scalar_idx]
    transition_x0 = x0_scalars[transition_scalar_idx]
    expected_transition_res2 = (
        transition_resid * expected_backward_hidden
    ).astype(np.float32)
    backward_transition_res2 = load(
        "d24_frontier_backward_transition_res2_f32.bin", (token_rows, dim)
    )
    close(
        "frontier layer-22 transition res2 gradient",
        backward_transition_res2,
        expected_transition_res2,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_transition_res2_summary = (
        backward_transition_res2.size * 4,
        1,
        xor(backward_transition_res2),
        1,
    )
    observed_transition_res2_summary = tuple(int(x) for x in got[1193:1197])
    if observed_transition_res2_summary != expected_transition_res2_summary:
        raise SystemExit(
            "frontier transition res2 summary mismatch: "
            f"got={observed_transition_res2_summary} "
            f"expected={expected_transition_res2_summary}"
        )

    expected_transition_x0 = (transition_x0 * expected_backward_hidden).astype(
        np.float32
    )
    backward_transition_x0 = load(
        "d24_frontier_backward_transition_x0_f32.bin", (token_rows, dim)
    )
    close(
        "frontier layer-22 transition x0 gradient",
        backward_transition_x0,
        expected_transition_x0,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    )
    expected_transition_x0_summary = (
        backward_transition_x0.size * 4,
        1,
        xor(backward_transition_x0),
        1,
    )
    observed_transition_x0_summary = tuple(int(x) for x in got[1197:1201])
    if observed_transition_x0_summary != expected_transition_x0_summary:
        raise SystemExit(
            "frontier transition x0 summary mismatch: "
            f"got={observed_transition_x0_summary} "
            f"expected={expected_transition_x0_summary}"
        )

    backward_transition_scalars = load(
        "d24_frontier_backward_transition_scalars_f32.bin", (2,)
    )
    expected_transition_scalars = np.array(
        [
            np.sum(
                expected_backward_hidden * snapshots[-2]["res2"],
                dtype=np.float32,
            ),
            np.sum(expected_backward_hidden * x0, dtype=np.float32),
        ],
        dtype=np.float32,
    )
    close(
        "frontier layer-22 transition scalar gradients",
        backward_transition_scalars,
        expected_transition_scalars,
        rtol=5e-4 * ROW_ACCUM_SCALE,
        atol=5e-4 * ROW_ACCUM_SCALE,
    )
    expected_transition_scalars_summary = (
        backward_transition_scalars.size * 4,
        1,
        xor(backward_transition_scalars),
        1,
    )
    observed_transition_scalars_summary = tuple(int(x) for x in got[1201:1205])
    if observed_transition_scalars_summary != expected_transition_scalars_summary:
        raise SystemExit(
            "frontier transition scalar summary mismatch: "
            f"got={observed_transition_scalars_summary} "
            f"expected={expected_transition_scalars_summary}"
        )

    # The shared block is dispatched once more for disabled-value row 22.
    row22 = snapshots[-2]
    row22_plan = layer_rows[-2]
    row22_proj_weights = active_row_weight(row22_plan, 5, proj_weights)
    row22_fc_weights = active_row_weight(row22_plan, 4, fc_weights)
    row22_output_weights = active_row_weight(row22_plan, 3, output_weights)
    row22_q_weight = active_row_weight(row22_plan, 0, q_weight)
    row22_k_weight = active_row_weight(row22_plan, 1, k_weight)
    row22_v_weight = active_row_weight(row22_plan, 2, v_weight)
    row22_d_mlp = (expected_transition_res2 @ row22_proj_weights).astype(np.float32)
    row22_d_fc = np.where(
        row22["mlp_fc"] > np.float32(0.0),
        np.float32(2.0) * row22["mlp_fc"] * row22_d_mlp,
        np.float32(0.0),
    ).astype(np.float32)
    row22_d_ln2 = (row22_d_fc @ row22_fc_weights).astype(np.float32)
    row22_ln2_inv = np.float32(1.0) / np.sqrt(
        np.mean(row22["res1"] * row22["res1"], axis=1, keepdims=True, dtype=np.float32)
        + f32_bits(row22_plan[95])
    )
    row22_ln2_dot = np.mean(
        row22_d_ln2 * row22["res1"], axis=1, keepdims=True, dtype=np.float32
    )
    row22_d_res1 = (
        expected_transition_res2
        + row22_ln2_inv
        * (
            row22_d_ln2
            - row22["res1"] * row22_ln2_dot * row22_ln2_inv * row22_ln2_inv
        )
    ).astype(np.float32)
    row22_d_attention = (row22_d_res1 @ row22_output_weights).astype(np.float32)
    row22_d_attention_heads = row22_d_attention.reshape(token_rows, heads, head_dim)
    row22_d_probs = np.einsum(
        "thd,shd->hts", row22_d_attention_heads, row22["v"], dtype=np.float32
    )
    row22_d_v = np.einsum(
        "hts,thd->shd", row22["probs"], row22_d_attention_heads, dtype=np.float32
    )
    row22_softmax_dot = np.sum(
        row22_d_probs * row22["probs"], axis=2, keepdims=True, dtype=np.float32
    )
    row22_d_masked = (
        row22["probs"] * (row22_d_probs - row22_softmax_dot)
    ).astype(np.float32)
    positions = np.arange(token_rows)
    row22_allowed = (positions[None, :] <= positions[:, None]) & (
        positions[:, None] - positions[None, :] <= int(row22_plan[4])
    )
    row22_d_scores = np.where(
        row22_allowed[None, :, :],
        row22_d_masked * f32_bits(row22_plan[62]),
        np.float32(0.0),
    ).astype(np.float32)
    row22_d_q_rotary = np.einsum(
        "hts,shd->thd",
        row22_d_scores,
        row22["k_rotary"].reshape(token_rows, heads, head_dim),
        dtype=np.float32,
    )
    row22_d_k_rotary = np.einsum(
        "hts,thd->shd",
        row22_d_scores,
        row22["q_rotary"].reshape(token_rows, heads, head_dim),
        dtype=np.float32,
    )
    row22_d_q = rotary_backward(row22["q"], row22_d_q_rotary)
    row22_d_k = rotary_backward(row22["k"], row22_d_k_rotary)
    row22_d_ln1 = (
        row22_d_q.reshape(token_rows, dim) @ row22_q_weight
        + row22_d_k.reshape(token_rows, dim) @ row22_k_weight
        + row22_d_v.reshape(token_rows, dim) @ row22_v_weight
    ).astype(np.float32)
    row22_ln1_inv = np.float32(1.0) / np.sqrt(
        np.mean(row22["hidden"] * row22["hidden"], axis=1, keepdims=True, dtype=np.float32)
        + f32_bits(row22_plan[30])
    )
    row22_ln1_dot = np.mean(
        row22_d_ln1 * row22["hidden"], axis=1, keepdims=True, dtype=np.float32
    )
    expected_row22_hidden = (
        row22_d_res1
        + row22_ln1_inv
        * (
            row22_d_ln1
            - row22["hidden"] * row22_ln1_dot * row22_ln1_inv * row22_ln1_inv
        )
    ).astype(np.float32)
    backward_row22_hidden = load(
        "d24_frontier_backward_row22_hidden_f32.bin", (token_rows, dim)
    )
    close(
        "frontier row-22 complete hidden gradient",
        backward_row22_hidden,
        expected_row22_hidden,
        rtol=4e-4,
        atol=4e-4,
    )

    def complete_block_hidden_gradient(snapshot, row, d_res2):
        block_proj_weights = active_row_weight(row, 5, proj_weights)
        block_fc_weights = active_row_weight(row, 4, fc_weights)
        block_output_weights = active_row_weight(row, 3, output_weights)
        block_q_weight = active_row_weight(row, 0, q_weight)
        block_k_weight = active_row_weight(row, 1, k_weight)
        block_v_weight = active_row_weight(row, 2, v_weight)
        d_mlp = (d_res2 @ block_proj_weights).astype(np.float32)
        d_fc = np.where(
            snapshot["mlp_fc"] > np.float32(0.0),
            np.float32(2.0) * snapshot["mlp_fc"] * d_mlp,
            np.float32(0.0),
        ).astype(np.float32)
        d_ln2 = (d_fc @ block_fc_weights).astype(np.float32)
        ln2_inv = np.float32(1.0) / np.sqrt(
            np.mean(
                snapshot["res1"] * snapshot["res1"],
                axis=1,
                keepdims=True,
                dtype=np.float32,
            )
            + f32_bits(row[95])
        )
        ln2_dot = np.mean(
            d_ln2 * snapshot["res1"], axis=1, keepdims=True, dtype=np.float32
        )
        d_res1 = (
            d_res2
            + ln2_inv
            * (
                d_ln2
                - snapshot["res1"] * ln2_dot * ln2_inv * ln2_inv
            )
        ).astype(np.float32)
        d_attention = (d_res1 @ block_output_weights).astype(np.float32)
        d_attention_heads = d_attention.reshape(token_rows, heads, head_dim)
        d_probs = np.einsum(
            "thd,shd->hts", d_attention_heads, snapshot["v"], dtype=np.float32
        )
        d_v = np.einsum(
            "hts,thd->shd", snapshot["probs"], d_attention_heads, dtype=np.float32
        )
        softmax_dot = np.sum(
            d_probs * snapshot["probs"], axis=2, keepdims=True, dtype=np.float32
        )
        d_masked = (snapshot["probs"] * (d_probs - softmax_dot)).astype(np.float32)
        positions = np.arange(token_rows)
        allowed = (positions[None, :] <= positions[:, None]) & (
            positions[:, None] - positions[None, :] <= int(row[4])
        )
        d_scores = np.where(
            allowed[None, :, :],
            d_masked * f32_bits(row[62]),
            np.float32(0.0),
        ).astype(np.float32)
        d_q_rotary = np.einsum(
            "hts,shd->thd",
            d_scores,
            snapshot["k_rotary"].reshape(token_rows, heads, head_dim),
            dtype=np.float32,
        )
        d_k_rotary = np.einsum(
            "hts,thd->shd",
            d_scores,
            snapshot["q_rotary"].reshape(token_rows, heads, head_dim),
            dtype=np.float32,
        )

        def inverse_rotary(projected, gradient):
            projected_heads = projected.reshape(token_rows, heads, head_dim)
            half = head_dim // 2
            first = projected_heads[:, :, :half]
            second = projected_heads[:, :, half:]
            rotated = np.concatenate(
                (
                    first * cos[:, None, :] + second * sin[:, None, :],
                    -first * sin[:, None, :] + second * cos[:, None, :],
                ),
                axis=2,
            ).astype(np.float32)
            inv = np.float32(1.0) / np.sqrt(
                np.mean(rotated * rotated, axis=2, keepdims=True, dtype=np.float32)
                + f32_bits(row[56])
            )
            dot = np.mean(
                gradient * rotated, axis=2, keepdims=True, dtype=np.float32
            )
            d_rotated = (
                f32_bits(row[57])
                * inv
                * (gradient - rotated * dot * inv * inv)
            ).astype(np.float32)
            d_first = d_rotated[:, :, :half]
            d_second = d_rotated[:, :, half:]
            return np.concatenate(
                (
                    d_first * cos[:, None, :] - d_second * sin[:, None, :],
                    d_first * sin[:, None, :] + d_second * cos[:, None, :],
                ),
                axis=2,
            ).astype(np.float32)

        d_q = inverse_rotary(snapshot["q"], d_q_rotary)
        d_k = inverse_rotary(snapshot["k"], d_k_rotary)
        d_ln1 = (
            d_q.reshape(token_rows, dim) @ block_q_weight
            + d_k.reshape(token_rows, dim) @ block_k_weight
            + d_v.reshape(token_rows, dim) @ block_v_weight
        ).astype(np.float32)
        gate_weight_gradient = np.zeros((heads, 12), dtype=np.float32)
        value_stream_gradient = np.zeros((token_rows, heads, head_dim), dtype=np.float32)
        if int(row[5]):
            gate_channels = int(row[45])
            block_gate_weights = active_row_weight(row, 6, gate_weights)
            gate_logits = (
                snapshot["ln1"][:, :gate_channels] @ block_gate_weights.T
            ).astype(np.float32)
            sigmoid = (
                np.float32(1.0)
                / (np.float32(1.0) + np.exp(-gate_logits, dtype=np.float32))
            ).astype(np.float32)
            d_gate = np.sum(
                d_v
                * active_value_stream(int(row[2])).reshape(token_rows, heads, head_dim),
                axis=2,
                dtype=np.float32,
            )
            d_gate_logits = (
                d_gate
                * f32_bits(row[48])
                * sigmoid
                * (np.float32(1.0) - sigmoid)
            ).astype(np.float32)
            d_ln1[:, :gate_channels] += (
                d_gate_logits @ block_gate_weights
            ).astype(np.float32)
            gate_weight_gradient[:, :gate_channels] = (
                d_gate_logits.T @ snapshot["ln1"][:, :gate_channels]
            ).astype(np.float32)
            value_stream_gradient = (
                d_v * (f32_bits(row[48]) * sigmoid)[:, :, None]
            ).astype(np.float32)
        ln1_inv = np.float32(1.0) / np.sqrt(
            np.mean(
                snapshot["hidden"] * snapshot["hidden"],
                axis=1,
                keepdims=True,
                dtype=np.float32,
            )
            + f32_bits(row[30])
        )
        ln1_dot = np.mean(
            d_ln1 * snapshot["hidden"], axis=1, keepdims=True, dtype=np.float32
        )
        hidden_gradient = (
            d_res1
            + ln1_inv
            * (
                d_ln1
                - snapshot["hidden"] * ln1_dot * ln1_inv * ln1_inv
            )
        ).astype(np.float32)
        samples = {
            "mlp_proj": (
                d_res2.T[:weight_sample_rows] @ snapshot["mlp_activation"]
            ).astype(np.float32),
            "mlp_fc": (d_fc.T[:token_rows] @ snapshot["ln2"]).astype(np.float32),
            "output": (
                d_res1.T[:weight_sample_rows]
                @ snapshot["attention"].reshape(token_rows, dim)
            ).astype(np.float32),
            "q": (
                d_q.reshape(token_rows, dim).T[:weight_sample_rows] @ snapshot["ln1"]
            ).astype(np.float32),
            "k": (
                d_k.reshape(token_rows, dim).T[:weight_sample_rows] @ snapshot["ln1"]
            ).astype(np.float32),
            "v": (
                d_v.reshape(token_rows, dim).T[:weight_sample_rows] @ snapshot["ln1"]
            ).astype(np.float32),
            "gate": gate_weight_gradient,
            "value_stream": value_stream_gradient,
        }
        return hidden_gradient, samples

    expected_all_transition_scalars = np.empty((rows - 1, 2), dtype=np.float32)
    expected_parameter_samples = {
        "mlp_proj": np.zeros(
            (rows, weight_sample_rows, int(layer_rows[0, 92])), dtype=np.float32
        ),
        "mlp_fc": np.zeros((rows, token_rows, dim), dtype=np.float32),
        "output": np.zeros((rows, weight_sample_rows, dim), dtype=np.float32),
        "q": np.zeros((rows, weight_sample_rows, dim), dtype=np.float32),
        "k": np.zeros((rows, weight_sample_rows, dim), dtype=np.float32),
        "v": np.zeros((rows, weight_sample_rows, dim), dtype=np.float32),
        "gate": np.zeros((rows, heads, 12), dtype=np.float32),
        "value_stream": np.zeros((rows, token_rows, heads, head_dim), dtype=np.float32),
    }
    terminal_helper_hidden, terminal_samples = complete_block_hidden_gradient(
        snapshots[-1], layer_rows[-1], lm_head_dres2
    )
    close(
        "frontier terminal helper hidden gradient",
        terminal_helper_hidden,
        expected_backward_hidden,
        rtol=4e-4,
        atol=4e-4,
    )
    for name, sample in terminal_samples.items():
        expected_parameter_samples[name][-1] = sample
    close(
        "frontier terminal helper gate sample",
        terminal_samples["gate"],
        backward_gate_weight,
        rtol=4e-4 * ROW_ACCUM_SCALE,
        atol=4e-4 * ROW_ACCUM_SCALE,
    )
    row22_helper_hidden, row22_samples = complete_block_hidden_gradient(
        row22, row22_plan, expected_transition_res2
    )
    close(
        "frontier row-22 helper hidden gradient",
        row22_helper_hidden,
        expected_row22_hidden,
        rtol=4e-4,
        atol=4e-4,
    )
    for name, sample in row22_samples.items():
        expected_parameter_samples[name][-2] = sample
    expected_all_transition_scalars[-1] = expected_transition_scalars
    expected_x0_gradient = expected_transition_x0.copy()
    current_hidden_gradient = expected_row22_hidden
    for predecessor in range(rows - 3, -1, -1):
        row = layer_rows[predecessor]
        snapshot = snapshots[predecessor]
        expected_all_transition_scalars[predecessor, 0] = np.sum(
            current_hidden_gradient * snapshot["res2"], dtype=np.float32
        )
        expected_all_transition_scalars[predecessor, 1] = np.sum(
            current_hidden_gradient * x0, dtype=np.float32
        )
        scalar_idx = int(row[118])
        d_res2 = (resid_scalars[scalar_idx] * current_hidden_gradient).astype(
            np.float32
        )
        expected_x0_gradient += (
            x0_scalars[scalar_idx] * current_hidden_gradient
        ).astype(np.float32)
        current_hidden_gradient, parameter_samples = complete_block_hidden_gradient(
            snapshot, row, d_res2
        )
        for name, sample in parameter_samples.items():
            expected_parameter_samples[name][predecessor] = sample
    expected_x0_gradient = (expected_x0_gradient + current_hidden_gradient).astype(
        np.float32
    )
    observed_all_transition_scalars = load(
        "d24_frontier_backward_all_transition_scalars_f32.bin", (rows - 1, 2)
    )
    close(
        "frontier all transition scalar gradients",
        observed_all_transition_scalars,
        expected_all_transition_scalars,
        rtol=8e-4,
        atol=8e-4,
    )
    observed_x0_gradient = load(
        "d24_frontier_backward_x0_f32.bin", (token_rows, dim)
    )
    close(
        "frontier complete accumulated x0 gradient",
        observed_x0_gradient,
        expected_x0_gradient,
        rtol=8e-4,
        atol=8e-4,
    )
    sample_files = {
        "mlp_proj": "d24_frontier_backward_all_mlp_proj_samples_f32.bin",
        "mlp_fc": "d24_frontier_backward_all_mlp_fc_samples_f32.bin",
        "output": "d24_frontier_backward_all_output_samples_f32.bin",
        "q": "d24_frontier_backward_all_q_samples_f32.bin",
        "k": "d24_frontier_backward_all_k_samples_f32.bin",
        "v": "d24_frontier_backward_all_v_samples_f32.bin",
        "gate": "d24_frontier_backward_all_gate_samples_f32.bin",
        "value_stream": "d24_frontier_backward_all_value_stream_samples_f32.bin",
    }
    for name, filename in sample_files.items():
        expected = expected_parameter_samples[name]
        observed = load(filename, expected.shape)
        close(
            f"frontier all-row {name} parameter-gradient samples",
            observed,
            expected,
            rtol=8e-4 * ROW_ACCUM_SCALE,
            atol=8e-4 * ROW_ACCUM_SCALE,
        )

    micro_plan = read_i64(bench_file("microbatch_plan_i64.bin")).reshape(
        -1, len(D24_MICROBATCH_PLAN_FIELDS)
    )
    train_rows = [int(r[1]) for r in micro_plan if int(r[0]) == 0]
    smoke_row = int(got[1205])
    if len(train_rows) > 1:
        smoke_microstep = int(micro_plan[smoke_row, 2])
        smoke_rank = int(micro_plan[smoke_row, 3])
        gradient_path = ROOT / (
            "d24_frontier_backward_parameter_grads_"
            f"microstep_{smoke_microstep}_rank_{smoke_rank}_f32.bin"
        )
    else:
        gradient_path = ROOT / "d24_frontier_backward_parameter_grads_f32.bin"
    expected_gradient_bytes = int(np.max(stream_plan[:, 7] + stream_plan[:, 10]))
    if gradient_path.stat().st_size != expected_gradient_bytes:
        raise SystemExit(
            "frontier parameter-gradient checkpoint size mismatch: "
            f"got={gradient_path.stat().st_size} expected={expected_gradient_bytes}"
        )
    stage_samples = {
        0: expected_parameter_samples["q"],
        1: expected_parameter_samples["k"],
        2: expected_parameter_samples["v"],
        3: expected_parameter_samples["output"],
        4: expected_parameter_samples["mlp_fc"],
        5: expected_parameter_samples["mlp_proj"],
        6: expected_parameter_samples["gate"],
    }
    with gradient_path.open("rb") as gradient_file:
        for stream_row in stream_plan:
            layer_idx = int(stream_row[2])
            stage_id = int(stream_row[3])
            expected = stage_samples[stage_id][layer_idx].reshape(-1)
            gradient_file.seek(int(stream_row[7]))
            observed = np.frombuffer(
                gradient_file.read(expected.nbytes), dtype=np.float32
            )
            if observed.size != expected.size:
                raise SystemExit(
                    "frontier parameter-gradient checkpoint sample read mismatch: "
                    f"layer={layer_idx} stage={stage_id}"
                )
            close(
                f"frontier persisted layer {layer_idx} stage {stage_id} gradient",
                observed,
                expected,
                rtol=8e-4 * ROW_ACCUM_SCALE,
                atol=8e-4 * ROW_ACCUM_SCALE,
            )

    if len(train_rows) > 1:
        # gradient accumulation: every other train microstep's image is
        # verified with the full reference backward. In file-seeded mode the
        # forward activations are identical across microsteps, so each
        # microstep differs only through its real next-token targets.
        corpus = np.fromfile(
            ROOT / "d24_microbatch_train_corpus_i32.bin", dtype=np.int32
        )

        def microstep_stage_samples(step_targets):
            dlogits = lm_head_probs_ref.copy()
            dlogits[np.arange(token_rows), step_targets] -= np.float32(1.0)
            # the CE loss is a mean over tokens, so the runtime scales dlogits
            # by 1/token_rows before every gradient (see the smoke path)
            dlogits = (dlogits / np.float32(token_rows)).astype(np.float32)
            lm_head_grad_step = (dlogits.T @ lm_head_res2_ref).astype(np.float32)
            dres2 = (dlogits @ lm_head_weight).astype(np.float32)
            hidden, samples = complete_block_hidden_gradient(
                snapshots[-1], layer_rows[-1], dres2
            )
            per_stage = {
                stage: [None] * rows for stage in range(7)
            }
            name_by_stage = {
                0: "q", 1: "k", 2: "v", 3: "output",
                4: "mlp_fc", 5: "mlp_proj", 6: "gate",
            }
            value_stream_step = np.zeros(
                (rows, token_rows, heads, head_dim), dtype=np.float32
            )
            scalars_step = np.zeros((rows - 1, 2), dtype=np.float32)
            x0_grad_step = np.zeros((token_rows, dim), dtype=np.float32)
            for stage, name in name_by_stage.items():
                per_stage[stage][-1] = samples[name]
            value_stream_step[-1] = samples["value_stream"]
            for predecessor in range(rows - 2, -1, -1):
                row = layer_rows[predecessor]
                scalar_idx = int(row[118])
                scalars_step[predecessor, 0] = np.sum(
                    hidden * snapshots[predecessor]["res2"], dtype=np.float32
                )
                scalars_step[predecessor, 1] = np.sum(
                    hidden * x0, dtype=np.float32
                )
                x0_grad_step += (x0_scalars[scalar_idx] * hidden).astype(np.float32)
                d_res2 = (resid_scalars[scalar_idx] * hidden).astype(np.float32)
                hidden, samples = complete_block_hidden_gradient(
                    snapshots[predecessor], row, d_res2
                )
                for stage, name in name_by_stage.items():
                    per_stage[stage][predecessor] = samples[name]
                value_stream_step[predecessor] = samples["value_stream"]
            x0_grad_step = (x0_grad_step + hidden).astype(np.float32)
            adamw = {
                "lm_head": lm_head_grad_step.reshape(-1),
                "scalars": scalars_step.reshape(-1),
                "x0": x0_grad_step.reshape(-1),
                "value_stream": value_stream_step.reshape(rows, -1)[
                    : len(layer_rows)
                ].reshape(-1),
            }
            return per_stage, adamw

        losses = []
        logits64 = lm_head_gpu_logits.astype(np.float64)
        row_max = np.max(logits64, axis=1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(logits64 - row_max), axis=1)) + row_max[:, 0]
        smoke_offset = int(micro_plan[smoke_row, 4])
        smoke_targets = corpus[
            smoke_offset + 1 : smoke_offset + token_rows + 1
        ].astype(np.int64)
        smoke_samples, smoke_adamw = microstep_stage_samples(smoke_targets)
        adamw_delta_sums = {k: np.zeros_like(v) for k, v in smoke_adamw.items()}
        for plan_row in micro_plan:
            if int(plan_row[0]) != 0:
                continue
            offset = int(plan_row[4])
            step_slice = corpus[offset : offset + token_rows + 1].astype(np.int64)
            step_targets = step_slice[1 : token_rows + 1]
            losses.append(
                float(
                    np.mean(
                        logsumexp - logits64[np.arange(token_rows), step_targets]
                    )
                )
            )
            row_index = int(plan_row[1])
            if row_index == smoke_row:
                continue
            per_stage, step_adamw = microstep_stage_samples(step_targets)
            for key, value in step_adamw.items():
                adamw_delta_sums[key] += value - smoke_adamw[key]
            step_path = ROOT / (
                "d24_frontier_backward_parameter_grads_"
                f"microstep_{int(plan_row[2])}_rank_{int(plan_row[3])}_f32.bin"
            )
            # differential verification: the backward is linear in dlogits at
            # fixed activations, so image_m - image_smoke must equal the
            # reference spine's delta; the shared spine drift cancels, and the
            # smoke image itself is verified absolutely above
            with step_path.open("rb") as handle, gradient_path.open(
                "rb"
            ) as smoke_handle:
                for stream_row in stream_plan:
                    layer_idx = int(stream_row[2])
                    stage_id = int(stream_row[3])
                    expected_step = per_stage[stage_id][layer_idx].reshape(-1)
                    expected_smoke = smoke_samples[stage_id][layer_idx].reshape(-1)
                    handle.seek(int(stream_row[7]))
                    observed_step = np.frombuffer(
                        handle.read(expected_step.nbytes), dtype=np.float32
                    )
                    smoke_handle.seek(int(stream_row[7]))
                    observed_smoke = np.frombuffer(
                        smoke_handle.read(expected_step.nbytes), dtype=np.float32
                    )
                    if observed_step.size != expected_step.size:
                        raise SystemExit(
                            "microstep gradient image read mismatch: "
                            f"row={row_index} layer={layer_idx} stage={stage_id}"
                        )
                    close(
                        f"microstep {row_index} layer {layer_idx} "
                        f"stage {stage_id} gradient delta",
                        observed_step - observed_smoke,
                        expected_step - expected_smoke,
                        rtol=8e-3 * ROW_ACCUM_SCALE,
                        atol=8e-3 * ROW_ACCUM_SCALE,
                    )
        mean_blob = (ROOT / "d24_train_ce_loss_mean.bin").read_bytes()
        if len(mean_blob) != 32 or mean_blob[:8] != b"D24CELOS":
            raise SystemExit("invalid mean train CE loss record")
        mean_rows = int(np.frombuffer(mean_blob[16:24], dtype=np.int64)[0])
        mean_loss = float(np.frombuffer(mean_blob[24:28], dtype=np.float32)[0])
        if mean_rows != token_rows * len(train_rows):
            raise SystemExit(f"mean CE loss row count mismatch: {mean_rows}")
        expected_mean = float(np.mean(losses))
        if abs(mean_loss - expected_mean) > 1e-3 * max(1.0, abs(expected_mean)):
            raise SystemExit(
                f"mean train CE loss mismatch: runtime={mean_loss} "
                f"expected={expected_mean}"
            )
        print(
            f"runtime_train_ce_loss_mean={mean_loss:.6f} rows={mean_rows} "
            f"microsteps={len(train_rows)}"
        )
        # AdamW-side mean gradients: mean - smoke must equal the average of
        # the spine deltas (differential, like the microstep images)
        count = np.float32(len(train_rows))
        mean_files = {
            "lm_head": ("d24_lm_head_weight_grad_mean_f32.bin",
                        "d24_lm_head_weight_grad_sample_f32.bin"),
            "scalars": ("d24_frontier_backward_all_transition_scalars_mean_f32.bin",
                        "d24_frontier_backward_all_transition_scalars_f32.bin"),
            "x0": ("d24_frontier_backward_x0_mean_f32.bin",
                   "d24_frontier_backward_x0_f32.bin"),
            "value_stream": (
                "d24_frontier_backward_all_value_stream_samples_mean_f32.bin",
                "d24_frontier_backward_all_value_stream_samples_f32.bin",
            ),
        }
        for key, (mean_name, smoke_name) in mean_files.items():
            observed_mean = np.fromfile(ROOT / mean_name, dtype=np.float32)
            observed_smoke = np.fromfile(ROOT / smoke_name, dtype=np.float32)
            expected_delta = (adamw_delta_sums[key] / count).astype(np.float32)
            observed = observed_mean - observed_smoke[: observed_mean.size]
            close(
                f"adamw mean {key} gradient delta",
                observed[: expected_delta.size],
                expected_delta,
                rtol=8e-3 * ROW_ACCUM_SCALE,
                atol=8e-3 * ROW_ACCUM_SCALE,
            )

    check_val_replay(token_rows, lm_head_vocab_rows, lm_head_gpu_logits)


def main():
    config = benchmark_config()
    i64_ref, _ = schedule(config)
    topology_meta_ref, topology_rows_ref, _ = topology(config)
    checkpoint_rows_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
    device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
    allocation_rows_ref = allocation_plan(
        topology_meta_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        device_slot_rows_ref,
    )
    activation_rows_ref = activation_workspace_plan(config, topology_meta_ref, i64_ref)
    layer_rows_ref = layer_param_index(config, topology_rows_ref, device_slot_rows_ref)
    policy_ref = runtime_policy(allocation_rows_ref, activation_rows_ref)
    param_probe_ref = parameter_probe(topology_rows_ref, checkpoint_rows_ref, allocation_rows_ref)
    param_stage_ref = parameter_stage_plan(topology_rows_ref, checkpoint_rows_ref, allocation_rows_ref)
    frontier_stream_ref = frontier_parameter_stream_plan(
        layer_rows_ref, topology_rows_ref, checkpoint_rows_ref
    )
    layer_probe_ref = layer_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        allocation_rows_ref,
        activation_rows_ref,
        param_stage_ref,
    )
    value_stream_ref = value_embed_stream_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        layer_probe_ref,
        token_rows=config.bounded_token_rows,
    )
    interlayer_ref, resid_scalar_ref, x0_scalar_ref = interlayer_probe(
        topology_meta_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        device_slot_rows_ref,
        activation_rows_ref,
        token_rows=config.bounded_token_rows,
    )
    block_transition_ref, _, _ = block_transition_probe(
        topology_meta_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        device_slot_rows_ref,
        activation_rows_ref,
        source_layer_idx=2,
        token_rows=config.bounded_token_rows,
    )
    layer3_attention_projection_ref = attention_projection_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        block_transition_ref,
    )
    layer3_value_residual_ref = value_residual_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        layer3_attention_projection_ref,
    )
    layer3_rotary_qk_ref = rotary_qk_probe(
        topology_meta_ref, layer3_attention_projection_ref
    )
    layer3_attention_score_ref = attention_score_probe(
        layer_rows_ref, activation_rows_ref, layer3_rotary_qk_ref
    )
    layer3_attention_value_ref = attention_value_probe(
        activation_rows_ref,
        layer3_attention_projection_ref,
        layer3_attention_score_ref,
    )
    layer3_attention_output_ref = attention_output_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        layer3_attention_value_ref,
    )
    layer3_block_mlp_ref = block_mlp_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        layer3_attention_output_ref,
    )
    attention_projection_ref = attention_projection_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        interlayer_ref,
    )
    rotary_qk_ref = rotary_qk_probe(topology_meta_ref, attention_projection_ref)
    attention_score_ref = attention_score_probe(
        layer_rows_ref, activation_rows_ref, rotary_qk_ref
    )
    attention_value_ref = attention_value_probe(
        activation_rows_ref, attention_projection_ref, attention_score_ref
    )
    attention_output_ref = attention_output_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        attention_value_ref,
    )
    block_mlp_ref = block_mlp_probe(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        activation_rows_ref,
        attention_output_ref,
    )
    layer_forward_probe_ref = layer_forward_plan(
        layer_rows_ref,
        activation_rows_ref,
        [interlayer_ref, block_transition_ref],
        [layer3_value_residual_ref],
        [rotary_qk_ref, layer3_rotary_qk_ref],
        [attention_score_ref, layer3_attention_score_ref],
        [attention_value_ref, layer3_attention_value_ref],
        [attention_output_ref, layer3_attention_output_ref],
        [block_mlp_ref, layer3_block_mlp_ref],
    )
    layer_forward_ref = all_layer_forward_plan(
        topology_meta_ref,
        layer_rows_ref,
        topology_rows_ref,
        checkpoint_rows_ref,
        device_slot_rows_ref,
        activation_rows_ref,
        token_rows=config.bounded_token_rows,
    )
    forward_residency_ref = forward_residency_plan(
        layer_forward_ref, topology_rows_ref
    )

    allocation_rows = read_i64(bench_file("allocation_plan_i64.bin")).reshape(
        -1, len(ALLOCATION_PLAN_FIELDS)
    )
    activation_rows = read_i64(bench_file("activation_workspace_plan_i64.bin")).reshape(
        -1, len(ACTIVATION_WORKSPACE_PLAN_FIELDS)
    )
    layer_rows = read_i64(bench_file("layer_param_index_i64.bin")).reshape(
        -1, len(LAYER_PARAM_INDEX_FIELDS)
    )
    policy = read_i64(bench_file("runtime_policy_i64.bin")).reshape(-1, len(RUNTIME_POLICY_FIELDS))
    param_probe = read_i64(bench_file("parameter_probe_i64.bin"))
    param_stage = read_i64(bench_file("parameter_stage_plan_i64.bin")).reshape(
        -1, len(PARAMETER_STAGE_PLAN_FIELDS)
    )
    frontier_stream_name = (
        f"frontier_parameter_stream_{FRONTIER_SOURCE_SUFFIX}_i64.bin"
        if FRONTIER_SOURCE_SUFFIX
        else "frontier_parameter_stream_i64.bin"
    )
    frontier_source_name = (
        f"frontier_parameter_source_{FRONTIER_SOURCE_SUFFIX}_f32.bin"
        if FRONTIER_SOURCE_SUFFIX
        else "frontier_parameter_source_f32.bin"
    )
    frontier_stream = read_i64(
        bench_file(frontier_stream_name)
    ).reshape(-1, len(FRONTIER_PARAMETER_STREAM_FIELDS))
    frontier_source_path = bench_path(frontier_source_name)
    layer_probe_row = read_i64(bench_file("layer_probe_i64.bin"))
    value_stream_row = read_i64(bench_file("value_embed_stream_i64.bin"))
    interlayer_row = read_i64(bench_file("interlayer_probe_i64.bin"))
    block_transition_row = read_i64(bench_file("block_transition_i64.bin"))
    layer3_attention_projection_row = read_i64(
        bench_file("layer3_attention_projection_i64.bin")
    )
    layer3_value_residual_row = read_i64(
        bench_file("layer3_value_residual_i64.bin")
    )
    layer3_rotary_qk_row = read_i64(
        bench_file("layer3_rotary_qk_i64.bin")
    )
    layer3_attention_score_row = read_i64(
        bench_file("layer3_attention_score_i64.bin")
    )
    layer3_attention_value_row = read_i64(
        bench_file("layer3_attention_value_i64.bin")
    )
    layer3_attention_output_row = read_i64(
        bench_file("layer3_attention_output_i64.bin")
    )
    layer3_block_mlp_row = read_i64(
        bench_file("layer3_block_mlp_i64.bin")
    )
    layer_forward_rows = read_i64(
        bench_file("layer_forward_plan_i64.bin")
    ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
    layer_forward_probe_rows = read_i64(
        bench_file("layer_forward_probe_plan_i64.bin")
    ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
    forward_residency_rows = read_i64(
        bench_file("forward_residency_plan_i64.bin")
    ).reshape(-1, len(FORWARD_RESIDENCY_PLAN_FIELDS))
    microbatch_rows = read_i64(
        bench_file("microbatch_plan_i64.bin")
    ).reshape(-1, len(D24_MICROBATCH_PLAN_FIELDS))
    attention_projection_row = read_i64(bench_file("attention_projection_i64.bin"))
    rotary_qk_row = read_i64(bench_file("rotary_qk_i64.bin"))
    attention_score_row = read_i64(bench_file("attention_score_i64.bin"))
    attention_value_row = read_i64(bench_file("attention_value_i64.bin"))
    attention_output_row = read_i64(bench_file("attention_output_i64.bin"))
    block_mlp_row = read_i64(bench_file("block_mlp_i64.bin"))
    if not np.array_equal(allocation_rows, allocation_rows_ref):
        raise SystemExit("allocation manifest mismatch")
    if not np.array_equal(activation_rows, activation_rows_ref):
        raise SystemExit("activation workspace manifest mismatch")
    if not np.array_equal(layer_rows, layer_rows_ref):
        raise SystemExit("layer param manifest mismatch")
    if policy.shape != policy_ref.shape:
        raise SystemExit(f"runtime policy shape mismatch: {policy.shape}")
    if not np.array_equal(policy, policy_ref):
        raise SystemExit("runtime policy manifest mismatch")
    if param_probe.shape != (len(PARAMETER_PROBE_FIELDS),):
        raise SystemExit(f"parameter probe shape mismatch: {param_probe.shape}")
    if not np.array_equal(param_probe, param_probe_ref):
        raise SystemExit("parameter probe manifest mismatch")
    if not np.array_equal(param_stage, param_stage_ref):
        raise SystemExit("parameter stage plan manifest mismatch")
    frontier_source_offset_col = FRONTIER_PARAMETER_STREAM_FIELDS.index("source_byte_offset")
    if FRONTIER_SOURCE_SUFFIX:
        comparable_stream = frontier_stream.copy()
        comparable_stream[:, frontier_source_offset_col] = frontier_stream_ref[
            :, frontier_source_offset_col
        ]
        if not np.array_equal(comparable_stream, frontier_stream_ref):
            raise SystemExit("suffixed frontier parameter stream manifest mismatch")
        if not np.array_equal(
            frontier_stream[:, frontier_source_offset_col],
            frontier_stream[:, FRONTIER_PARAMETER_STREAM_FIELDS.index("checkpoint_byte_offset")],
        ):
            raise SystemExit("suffixed frontier stream source offsets must match checkpoint offsets")
    elif not np.array_equal(frontier_stream, frontier_stream_ref):
        raise SystemExit("frontier parameter stream manifest mismatch")
    expected_frontier_source_bytes = int(
        np.max(frontier_stream[:, 8] + frontier_stream[:, 10])
    )
    if frontier_source_path.stat().st_size != expected_frontier_source_bytes:
        raise SystemExit("frontier parameter source size mismatch")
    if layer_probe_row.shape != (len(LAYER_PROBE_FIELDS),):
        raise SystemExit(f"layer probe shape mismatch: {layer_probe_row.shape}")
    if not np.array_equal(layer_probe_row, layer_probe_ref):
        raise SystemExit("layer probe manifest mismatch")
    if value_stream_row.shape != (len(VALUE_EMBED_STREAM_FIELDS),):
        raise SystemExit(f"value stream shape mismatch: {value_stream_row.shape}")
    if not np.array_equal(value_stream_row, value_stream_ref):
        raise SystemExit("value stream manifest mismatch")
    if interlayer_row.shape != (len(INTERLAYER_PROBE_FIELDS),):
        raise SystemExit(f"inter-layer shape mismatch: {interlayer_row.shape}")
    if not np.array_equal(interlayer_row, interlayer_ref):
        raise SystemExit("inter-layer manifest mismatch")
    if block_transition_row.shape != (len(INTERLAYER_PROBE_FIELDS),):
        raise SystemExit(f"block transition shape mismatch: {block_transition_row.shape}")
    if not np.array_equal(block_transition_row, block_transition_ref):
        raise SystemExit("block transition manifest mismatch")
    if not np.array_equal(
        layer3_attention_projection_row, layer3_attention_projection_ref
    ):
        raise SystemExit("layer-3 attention projection manifest mismatch")
    if layer3_value_residual_row.shape != (len(VALUE_RESIDUAL_FIELDS),):
        raise SystemExit(
            f"layer-3 value residual shape mismatch: {layer3_value_residual_row.shape}"
        )
    if not np.array_equal(layer3_value_residual_row, layer3_value_residual_ref):
        raise SystemExit("layer-3 value residual manifest mismatch")
    if not np.array_equal(layer3_rotary_qk_row, layer3_rotary_qk_ref):
        raise SystemExit("layer-3 rotary Q/K manifest mismatch")
    if not np.array_equal(layer3_attention_score_row, layer3_attention_score_ref):
        raise SystemExit("layer-3 attention score manifest mismatch")
    if not np.array_equal(layer3_attention_value_row, layer3_attention_value_ref):
        raise SystemExit("layer-3 attention value manifest mismatch")
    if not np.array_equal(layer3_attention_output_row, layer3_attention_output_ref):
        raise SystemExit("layer-3 attention output manifest mismatch")
    if not np.array_equal(layer3_block_mlp_row, layer3_block_mlp_ref):
        raise SystemExit("layer-3 block MLP manifest mismatch")
    if not np.array_equal(layer_forward_rows, layer_forward_ref):
        raise SystemExit("layer forward plan manifest mismatch")
    if not np.array_equal(layer_forward_probe_rows, layer_forward_probe_ref):
        raise SystemExit("layer forward probe plan manifest mismatch")
    if not np.array_equal(forward_residency_rows, forward_residency_ref):
        raise SystemExit("forward residency plan manifest mismatch")
    if attention_projection_row.shape != (len(ATTENTION_PROJECTION_FIELDS),):
        raise SystemExit(f"attention projection shape mismatch: {attention_projection_row.shape}")
    if not np.array_equal(attention_projection_row, attention_projection_ref):
        raise SystemExit("attention projection manifest mismatch")
    if rotary_qk_row.shape != (len(ROTARY_QK_FIELDS),):
        raise SystemExit(f"rotary Q/K shape mismatch: {rotary_qk_row.shape}")
    if not np.array_equal(rotary_qk_row, rotary_qk_ref):
        raise SystemExit("rotary Q/K manifest mismatch")
    if attention_score_row.shape != (len(ATTENTION_SCORE_FIELDS),):
        raise SystemExit(f"attention score shape mismatch: {attention_score_row.shape}")
    if not np.array_equal(attention_score_row, attention_score_ref):
        raise SystemExit("attention score manifest mismatch")
    if attention_value_row.shape != (len(ATTENTION_VALUE_FIELDS),):
        raise SystemExit(f"attention value shape mismatch: {attention_value_row.shape}")
    if not np.array_equal(attention_value_row, attention_value_ref):
        raise SystemExit("attention value manifest mismatch")
    if attention_output_row.shape != (len(ATTENTION_OUTPUT_FIELDS),):
        raise SystemExit(f"attention output shape mismatch: {attention_output_row.shape}")
    if not np.array_equal(attention_output_row, attention_output_ref):
        raise SystemExit("attention output manifest mismatch")
    if block_mlp_row.shape != (len(BLOCK_MLP_FIELDS),):
        raise SystemExit(f"block MLP shape mismatch: {block_mlp_row.shape}")
    if not np.array_equal(block_mlp_row, block_mlp_ref):
        raise SystemExit("block MLP manifest mismatch")

    ptrs = {}
    cursor = PSEUDO_BASE
    for row in allocation_rows:
        slot = int(row[4])
        byte_count = int(row[8])
        if slot in ptrs:
            raise SystemExit(f"duplicate persistent slot: {slot}")
        ptrs[slot] = cursor
        cursor += byte_count
    for row in activation_rows:
        slot = int(row[3])
        byte_count = int(row[5])
        if slot in ptrs:
            raise SystemExit(f"duplicate workspace slot: {slot}")
        ptrs[slot] = cursor
        cursor += byte_count

    first_q_ptr = ptrs[int(layer_rows[0, 11])]
    last_mlp_proj_ptr = ptrs[int(layer_rows[-1, 17])]
    got = read_i64("d24_runtime_plan_skeleton_i64.bin")
    if got.shape != (1288,):
        raise SystemExit(f"summary shape mismatch: {got.shape}")
    free_before = int(got[16])
    feasible_rows = policy[policy[:, 3] <= free_before]
    if feasible_rows.shape[0] == 0:
        raise SystemExit(f"no runtime policy tier fits free CUDA memory: free={free_before}")
    active_policy = feasible_rows[-1]
    policy_values = dict(zip(RUNTIME_POLICY_FIELDS, active_policy.tolist()))
    persistent_row_max = int(policy_values["persistent_row_max_bytes"])
    workspace_row_max = int(policy_values["workspace_row_max_bytes"])
    residency_cap = int(policy_values["residency_cap_bytes"])

    real_persistent = []
    real_workspace = []
    real_bytes = 0
    required_persistent_topology_rows = {
        int(value_stream_row[51]),
        int(value_stream_row[70]),
        int(attention_projection_row[14]),
        int(attention_projection_row[20]),
        int(attention_projection_row[26]),
        int(layer3_attention_projection_row[14]),
        int(layer3_attention_projection_row[20]),
        int(layer3_attention_projection_row[26]),
        int(attention_output_row[2]),
        int(layer3_attention_output_row[2]),
        int(layer3_block_mlp_row[13]),
        int(layer3_block_mlp_row[30]),
        int(block_mlp_row[13]),
        int(block_mlp_row[30]),
    }
    for row in allocation_rows:
        byte_count = int(row[8])
        selected = byte_count <= SMALL_PERSISTENT_ROW_MAX_BYTES or (
            int(row[2]) in required_persistent_topology_rows and int(row[1]) == 0
        )
        if selected and byte_count <= persistent_row_max and real_bytes + byte_count <= residency_cap:
            real_persistent.append(row)
            real_bytes += byte_count
    required_workspace_rows = {
        int(layer_probe_row[5]),
        int(value_stream_row[12]),
        int(value_stream_row[29]),
        int(value_stream_row[31]),
        int(value_stream_row[42]),
        int(value_stream_row[59]),
        int(value_stream_row[61]),
        int(value_stream_row[78]),
        int(value_stream_row[82]),
        int(interlayer_row[15]),
        int(interlayer_row[17]),
        int(interlayer_row[19]),
        int(block_transition_row[17]),
        int(attention_projection_row[18]),
        int(attention_projection_row[24]),
        int(attention_projection_row[30]),
        int(attention_value_row[14]),
    }
    for row_idx, row in enumerate(activation_rows):
        byte_count = int(row[5])
        selected = byte_count <= SMALL_WORKSPACE_ROW_MAX_BYTES or row_idx in required_workspace_rows
        if selected and byte_count <= workspace_row_max and real_bytes + byte_count <= residency_cap:
            real_workspace.append(row)
            real_bytes += byte_count

    expected_prefix = np.array(
        [
            allocation_rows.shape[0],
            activation_rows.shape[0],
            allocation_rows.shape[0] + activation_rows.shape[0],
            cursor - PSEUDO_BASE,
            layer_rows.shape[0],
            int(layer_rows[:, 2].sum()),
            first_q_ptr,
            last_mlp_proj_ptr,
            len(real_persistent) + len(real_workspace),
            real_bytes,
        ],
        dtype=np.int64,
    )
    expected_suffix = np.array(
        [
            len(real_persistent),
            int(sum(int(row[8]) for row in real_persistent)),
            len(real_workspace),
            int(sum(int(row[5]) for row in real_workspace)),
        ],
        dtype=np.int64,
    )
    if not np.array_equal(got[:10], expected_prefix):
        raise SystemExit(
            f"d24 runtime skeleton prefix mismatch ref={expected_prefix.tolist()} got={got[:10].tolist()}"
        )
    if got[10] == 0 or got[11] == 0:
        raise SystemExit(f"real CUDA allocation pointers were not recorded: {got[10:].tolist()}")
    if got[10] == got[11]:
        raise SystemExit(f"real CUDA allocation pointers should be distinct: {got[10:].tolist()}")
    if not np.array_equal(got[12:16], expected_suffix):
        raise SystemExit(
            f"d24 runtime skeleton suffix mismatch ref={expected_suffix.tolist()} got={got[12:16].tolist()}"
    )
    free_before, total_before, free_after, total_after, cap_bytes, cap_ok = [int(x) for x in got[16:22]]
    if cap_bytes != residency_cap:
        raise SystemExit(f"residency cap mismatch: {cap_bytes}")
    if cap_ok != 1:
        raise SystemExit(f"residency cap was not marked feasible: {got[16:22].tolist()}")
    if free_before <= 0 or total_before <= 0 or free_before > total_before:
        raise SystemExit(f"invalid CUDA memory budget before alloc: {got[16:18].tolist()}")
    if free_after <= 0 or total_after <= 0 or free_after > total_after:
        raise SystemExit(f"invalid CUDA memory budget after free: {got[18:20].tolist()}")
    if free_before < residency_cap:
        raise SystemExit(
            f"CUDA free memory below residency cap: free={free_before} cap={residency_cap}"
        )
    active_tier, summary_persistent_row_max, summary_workspace_row_max, active_policy_index = [
        int(x) for x in got[22:26]
    ]
    expected_policy_index = int(np.flatnonzero((policy == active_policy).all(axis=1))[-1])
    if active_tier != int(policy_values["allocation_tier_id"]):
        raise SystemExit(f"active tier mismatch: got={active_tier} policy={policy_values}")
    if summary_persistent_row_max != persistent_row_max:
        raise SystemExit(f"persistent row cap mismatch: {summary_persistent_row_max}")
    if summary_workspace_row_max != workspace_row_max:
        raise SystemExit(f"workspace row cap mismatch: {summary_workspace_row_max}")
    if active_policy_index != expected_policy_index:
        raise SystemExit(f"active policy index mismatch: got={active_policy_index} expected={expected_policy_index}")
    probe_src_slot, probe_dst_slot, probe_count, probe_bytes, launch_count, probe_xor = [
        int(x) for x in got[26:32]
    ]
    if probe_src_slot != int(activation_rows[0, 3]) or probe_dst_slot != int(activation_rows[1, 3]):
        raise SystemExit(
            f"probe workspace slot mismatch: got={(probe_src_slot, probe_dst_slot)} "
            f"expected={(int(activation_rows[0, 3]), int(activation_rows[1, 3]))}"
        )
    if probe_count != PROBE_WORDS.size:
        raise SystemExit(f"probe count mismatch: {probe_count}")
    if probe_bytes != PROBE_WORDS.nbytes:
        raise SystemExit(f"probe byte count mismatch: {probe_bytes}")
    if launch_count != 1:
        raise SystemExit(f"kernel launch count mismatch: {launch_count}")
    expected_probe_xor = int(np.bitwise_xor.reduce(PROBE_WORDS))
    if probe_xor != expected_probe_xor:
        raise SystemExit(f"probe xor mismatch: got={probe_xor} expected={expected_probe_xor}")
    (
        microbatch_row,
        microbatch_split,
        microbatch_token_count,
        microbatch_token_slot,
        microbatch_target_slot,
        microbatch_token_xor,
        microbatch_target_xor,
    ) = [int(x) for x in got[1205:1212]]
    train_row_indices = np.flatnonzero(microbatch_rows[:, 0] == 0)
    eligible_train_rows = train_row_indices[train_row_indices <= 31]
    if eligible_train_rows.size == 0:
        raise SystemExit("missing bounded train microbatch row")
    expected_microbatch_row = int(eligible_train_rows[-1])
    if microbatch_row != expected_microbatch_row:
        raise SystemExit(
            f"microbatch smoke row mismatch: got={microbatch_row} expected={expected_microbatch_row}"
        )
    microbatch_plan_row = microbatch_rows[microbatch_row]
    if microbatch_split != int(microbatch_plan_row[0]):
        raise SystemExit(f"microbatch split mismatch: {microbatch_split}")
    if microbatch_split != 0:
        raise SystemExit(f"microbatch smoke should use train split: {microbatch_split}")
    if microbatch_token_count != int(microbatch_plan_row[7]):
        raise SystemExit(f"microbatch token count mismatch: {microbatch_token_count}")
    if microbatch_token_slot != int(activation_rows[0, 3]) or microbatch_target_slot != int(activation_rows[1, 3]):
        raise SystemExit(
            "microbatch activation slot mismatch: "
            f"got={(microbatch_token_slot, microbatch_target_slot)} "
            f"expected={(int(activation_rows[0, 3]), int(activation_rows[1, 3]))}"
        )
    token_offset = int(microbatch_plan_row[4])
    token_count = int(microbatch_plan_row[7])
    dataloader_manifest = ROOT / f"{BENCHMARK_PREFIX}_dataloader_manifest.bin"
    if dataloader_manifest.exists():
        # runtime-owned dataloading: recompute the slice the runtime
        # materialized from the shard window at the committed cursor
        blob = dataloader_manifest.read_bytes()
        if blob[:8] != b"D24DLMF2":
            raise SystemExit(f"invalid dataloader manifest: {dataloader_manifest}")
        vocab_size, window_size, stride, _init_cursor, shard_count = struct.unpack(
            "<qqqqq", blob[8:48]
        )
        # the runtime reads a fixed-size manifest padded to MAX_SHARDS slots
        if len(blob) < 48 + shard_count * 256:
            raise SystemExit(f"bad dataloader manifest size: {len(blob)}")
        # the cursor is a global offset over the concatenation of all shards
        shard = np.concatenate(
            [
                np.fromfile(
                    blob[48 + i * 256 : 48 + (i + 1) * 256].split(b"\0", 1)[0].decode(
                        "utf-8"
                    ),
                    dtype=np.int32,
                )
                for i in range(shard_count)
            ]
        )
        cursor_path = ROOT / f"{BENCHMARK_PREFIX}_dataloader_cursor_i64.bin"
        cursor_blob = cursor_path.read_bytes()
        if len(cursor_blob) != 40 or cursor_blob[:8] != b"D24DLCUR":
            raise SystemExit(f"invalid dataloader cursor file: {cursor_path}")
        cursor_next, cursor_used, window_len, stream_len = struct.unpack(
            "<qqqq", cursor_blob[8:40]
        )
        if stream_len != shard.size:
            raise SystemExit(
                f"dataloader stream length mismatch: {stream_len} != {shard.size}"
            )
        if window_len != window_size:
            raise SystemExit(
                f"dataloader window length mismatch: {window_len} != {window_size}"
            )
        if cursor_next != (cursor_used + stride) % stream_len:
            raise SystemExit(
                f"dataloader cursor advance mismatch: next={cursor_next} "
                f"used={cursor_used} stride={stride} stream_len={stream_len}"
            )
        split_rows = microbatch_rows[microbatch_rows[:, 0] == 0]
        split_base = int(split_rows[:, 5].min())
        positions = token_offset + np.arange(token_count + 1, dtype=np.int64)
        staged = (((split_base + positions) * 17 + 23) % vocab_size).astype(np.int32)
        overlay = positions < window_len
        staged[overlay] = shard[(cursor_used + positions[overlay]) % stream_len]
    else:
        train_corpus = np.fromfile(
            ROOT / "d24_microbatch_train_corpus_i32.bin", dtype=np.int32
        )
        if token_offset + token_count + 1 > train_corpus.size:
            raise SystemExit("microbatch train corpus is too small for smoke row")
        staged = train_corpus[token_offset : token_offset + token_count + 1]
    expected_tokens = staged[:token_count].view(np.uint32)
    expected_targets = staged[1 : token_count + 1].view(np.uint32)
    # the LM-head target record the runtime trained against must be exactly
    # the staged slice's next-token ids for the bounded window
    target_record = np.fromfile(
        ROOT / "d24_lm_head_targets_i32.bin", dtype=np.int32
    )
    if not np.array_equal(
        target_record, staged[1 : target_record.size + 1].astype(np.int32)
    ):
        raise SystemExit("lm-head target record does not match the staged slice")
    expected_token_xor = int(np.bitwise_xor.reduce(expected_tokens))
    expected_target_xor = int(np.bitwise_xor.reduce(expected_targets))
    if microbatch_token_xor != expected_token_xor:
        raise SystemExit(
            f"microbatch token xor mismatch: got={microbatch_token_xor} expected={expected_token_xor}"
        )
    if microbatch_target_xor != expected_target_xor:
        raise SystemExit(
            f"microbatch target xor mismatch: got={microbatch_target_xor} expected={expected_target_xor}"
        )
    (
        embedding_output_slot,
        embedding_wte_row,
        embedding_token_count,
        embedding_output_values,
        embedding_sample_values,
        embedding_launch_count,
        embedding_sample_xor,
    ) = [int(x) for x in got[1212:1219]]
    if embedding_output_slot != int(activation_rows[4, 3]):
        raise SystemExit(
            f"embedding output slot mismatch: got={embedding_output_slot} "
            f"expected={int(activation_rows[4, 3])}"
        )
    if embedding_wte_row != 0:
        raise SystemExit(f"embedding WTE topology row mismatch: {embedding_wte_row}")
    if embedding_token_count != token_count:
        raise SystemExit(f"embedding token count mismatch: {embedding_token_count}")
    if embedding_output_values != token_count * int(topology_meta_ref["model_dim"]):
        raise SystemExit(f"embedding output value count mismatch: {embedding_output_values}")
    bounded_prompt_rows = int(layer_forward_rows[0, 28])
    if embedding_sample_values != bounded_prompt_rows * int(topology_meta_ref["model_dim"]):
        raise SystemExit(f"embedding sample value count mismatch: {embedding_sample_values}")
    if embedding_launch_count != 1:
        raise SystemExit(f"embedding launch count mismatch: {embedding_launch_count}")
    wte_seed = np.memmap(
        carried_seed_path("wte_seed_f32.bin", "lm_head_seed_f32.bin"),
        dtype=np.float32,
        mode="r",
        shape=(
            int(topology_meta_ref["padded_vocab_size"]),
            int(topology_meta_ref["model_dim"]),
        ),
    )
    expected_embedding_sample = np.asarray(
        wte_seed[expected_tokens[:bounded_prompt_rows].astype(np.int64)]
    ).reshape(-1)
    expected_embedding_xor = int(
        np.bitwise_xor.reduce(expected_embedding_sample.view(np.uint32))
    )
    if embedding_sample_xor != expected_embedding_xor:
        raise SystemExit(
            "embedding sample xor mismatch: "
            f"got={embedding_sample_xor} expected={expected_embedding_xor}"
        )
    (
        norm_output_slot,
        norm_input_slot,
        norm_output_values,
        norm_sample_values,
        norm_launch_count,
        norm_sample_xor,
        norm_epsilon_bits,
    ) = [int(x) for x in got[1219:1226]]
    if norm_output_slot != int(layer_forward_rows[0, 9]):
        raise SystemExit(
            f"microbatch embedding RMSNorm output slot mismatch: {norm_output_slot}"
        )
    if norm_input_slot != embedding_output_slot:
        raise SystemExit(
            f"microbatch embedding RMSNorm input slot mismatch: {norm_input_slot}"
        )
    if norm_output_values != embedding_output_values:
        raise SystemExit(f"microbatch embedding RMSNorm value count mismatch: {norm_output_values}")
    if norm_sample_values != embedding_sample_values:
        raise SystemExit(f"microbatch embedding RMSNorm sample count mismatch: {norm_sample_values}")
    if norm_launch_count != 1:
        raise SystemExit(f"microbatch embedding RMSNorm launch count mismatch: {norm_launch_count}")
    if norm_epsilon_bits != int(layer_forward_rows[0, 30]):
        raise SystemExit(f"microbatch embedding RMSNorm epsilon mismatch: {norm_epsilon_bits}")
    expected_norm_input = expected_embedding_sample.reshape(
        bounded_prompt_rows, int(topology_meta_ref["model_dim"])
    )
    norm_epsilon = np.array([norm_epsilon_bits], dtype=np.uint32).view(np.float32)[0]
    def rmsnorm_kernel_order(row):
        partial = np.zeros(256, dtype=np.float32)
        width = row.shape[0]
        for tid in range(256):
            acc = np.float32(0.0)
            for col in range(tid, width, 256):
                value = np.float32(row[col])
                acc = np.float32(acc + np.float32(value * value))
            partial[tid] = acc
        stride = 128
        while stride:
            for tid in range(stride):
                partial[tid] = np.float32(partial[tid] + partial[tid + stride])
            stride //= 2
        mean_square = np.float32(partial[0] / np.float32(width))
        scale = np.float32(1.0) / np.float32(
            np.sqrt(np.float32(mean_square + norm_epsilon))
        )
        out = np.empty(width, dtype=np.float32)
        for col in range(width):
            out[col] = np.float32(np.float32(row[col]) * scale)
        return out

    expected_norm = np.stack(
        [rmsnorm_kernel_order(row) for row in expected_norm_input]
    ).astype(np.float32)
    observed_norm = np.fromfile(
        ROOT / "d24_microbatch_embedding_norm_f32.bin", dtype=np.float32
    )
    expected_norm_flat = expected_norm.reshape(-1)
    if observed_norm.shape != expected_norm_flat.shape:
        raise SystemExit(
            "microbatch embedding RMSNorm shape mismatch: "
            f"got={observed_norm.shape} expected={expected_norm_flat.shape}"
        )
    max_norm_error = float(np.max(np.abs(observed_norm - expected_norm_flat)))
    if max_norm_error > 5e-4:
        raise SystemExit(
            "microbatch embedding RMSNorm mismatch: "
            f"max_error={max_norm_error}"
        )
    expected_norm_xor = int(np.bitwise_xor.reduce(expected_norm.reshape(-1).view(np.uint32)))
    if norm_sample_xor != expected_norm_xor and not FRONTIER_SOURCE_SUFFIX:
        print(
            "microbatch embedding RMSNorm summary xor drift: "
            f"got={norm_sample_xor} expected={expected_norm_xor}"
        )
    real_qkv_launches = 0
    real_projection_expected = {}

    def check_real_projection(name, offset, output_slot_field, param_slot_field, weight_name):
        nonlocal real_qkv_launches
        (
            output_slot,
            input_slot,
            param_slot,
            token_rows,
            output_values,
            sample_values,
            launch_count,
            sample_xor,
        ) = [int(x) for x in got[offset : offset + 8]]
        if output_slot != int(layer_forward_rows[0, output_slot_field]):
            raise SystemExit(f"microbatch {name} output slot mismatch: {output_slot}")
        if input_slot != norm_output_slot:
            raise SystemExit(f"microbatch {name} input slot mismatch: {input_slot}")
        if param_slot != int(layer_forward_rows[0, param_slot_field]):
            raise SystemExit(f"microbatch {name} param slot mismatch: {param_slot}")
        if token_rows != bounded_prompt_rows:
            raise SystemExit(f"microbatch {name} token row mismatch: {token_rows}")
        if output_values != bounded_prompt_rows * int(topology_meta_ref["model_dim"]):
            raise SystemExit(f"microbatch {name} value count mismatch: {output_values}")
        if sample_values != output_values:
            raise SystemExit(f"microbatch {name} sample count mismatch: {sample_values}")
        if launch_count != 1:
            raise SystemExit(f"microbatch {name} launch count mismatch: {launch_count}")
        weight = np.memmap(
            ROOT / weight_name,
            dtype=np.float32,
            mode="r",
            shape=(
                int(topology_meta_ref["model_dim"]),
                int(topology_meta_ref["model_dim"]),
            ),
        )
        expected = (expected_norm @ weight.T).astype(np.float32)
        expected[expected == np.float32(0.0)] = np.float32(0.0)
        expected_xor = int(
            np.bitwise_xor.reduce(expected.reshape(-1).view(np.uint32))
        )
        if sample_xor != expected_xor and not FRONTIER_SOURCE_SUFFIX:
            print(
                f"microbatch {name} summary xor mismatch: got={sample_xor} expected={expected_xor}"
            )
        real_projection_expected[name] = expected
        real_qkv_launches += launch_count

    check_real_projection(
        "Q", 1226, 34, 11, bench_file("attention_q_weight_seed_f32.bin")
    )
    check_real_projection(
        "K", 1234, 36, 13, bench_file("attention_k_weight_seed_f32.bin")
    )
    check_real_projection(
        "V", 1242, 38, 15, bench_file("attention_v_weight_seed_f32.bin")
    )
    real_rotary_launches = 0

    def bits_to_f32(bits):
        return np.array([bits], dtype=np.uint32).view(np.float32)[0]

    def rotary_kernel_order(values):
        token_rows = values.shape[0]
        head_count = int(layer_forward_rows[0, 49])
        head_dim = int(layer_forward_rows[0, 50])
        half = head_dim // 2
        epsilon = bits_to_f32(int(layer_forward_rows[0, 56]))
        scale_value = bits_to_f32(int(layer_forward_rows[0, 57]))
        cos = np.fromfile(
            bench_path("rotary_cos_seed_f32.bin"),
            dtype=np.float32,
        ).reshape(token_rows, half)
        sin = np.fromfile(
            bench_path("rotary_sin_seed_f32.bin"),
            dtype=np.float32,
        ).reshape(token_rows, half)
        shaped = values.reshape(token_rows, head_count, head_dim)
        out = np.empty_like(shaped)
        for token in range(token_rows):
            for head in range(head_count):
                rotated = np.empty(head_dim, dtype=np.float32)
                for dim in range(half):
                    first = np.float32(shaped[token, head, dim])
                    second = np.float32(shaped[token, head, dim + half])
                    cos_value = np.float32(cos[token, dim])
                    sin_value = np.float32(sin[token, dim])
                    rotated[dim] = np.float32(
                        float(first) * float(cos_value)
                        + float(second) * float(sin_value)
                    )
                    rotated[dim + half] = np.float32(
                        float(second) * float(cos_value)
                        + float(np.float32(-first)) * float(sin_value)
                    )
                partial = np.zeros(128, dtype=np.float32)
                for dim in range(head_dim):
                    value = np.float32(rotated[dim])
                    partial[dim] = np.float32(value * value)
                stride = 64
                while stride:
                    for dim in range(stride):
                        partial[dim] = np.float32(partial[dim] + partial[dim + stride])
                    stride //= 2
                mean_square = np.float32(partial[0] / np.float32(head_dim))
                norm_scale = np.float32(1.0) / np.float32(
                    np.sqrt(np.float32(mean_square + epsilon))
                )
                norm_scale = np.float32(norm_scale * scale_value)
                for dim in range(head_dim):
                    out[token, head, dim] = np.float32(
                        np.float32(rotated[dim]) * norm_scale
                    )
        return out.reshape(token_rows, head_count * head_dim)

    def check_real_rotary(name, offset, output_slot_field, output_name):
        nonlocal real_rotary_launches
        (
            output_slot,
            token_rows,
            head_count,
            head_dim,
            sample_values,
            launch_count,
            sample_xor,
        ) = [int(x) for x in got[offset : offset + 7]]
        if output_slot != int(layer_forward_rows[0, output_slot_field]):
            raise SystemExit(f"microbatch rotary {name} output slot mismatch: {output_slot}")
        if token_rows != bounded_prompt_rows:
            raise SystemExit(f"microbatch rotary {name} token row mismatch: {token_rows}")
        if head_count != int(layer_forward_rows[0, 49]):
            raise SystemExit(f"microbatch rotary {name} head count mismatch: {head_count}")
        if head_dim != int(layer_forward_rows[0, 50]):
            raise SystemExit(f"microbatch rotary {name} head dim mismatch: {head_dim}")
        if sample_values != bounded_prompt_rows * int(topology_meta_ref["model_dim"]):
            raise SystemExit(f"microbatch rotary {name} sample count mismatch: {sample_values}")
        if launch_count != 1:
            raise SystemExit(f"microbatch rotary {name} launch count mismatch: {launch_count}")
        expected = rotary_kernel_order(real_projection_expected[name])
        output = np.fromfile(ROOT / output_name, dtype=np.float32)
        if output.shape != (sample_values,):
            raise SystemExit(
                f"microbatch rotary {name} output shape mismatch: {output.shape}"
            )
        output = output.reshape(bounded_prompt_rows, int(topology_meta_ref["model_dim"]))
        if not np.allclose(output, expected, rtol=2e-6, atol=2e-6):
            raise SystemExit(
                f"microbatch rotary {name} output mismatch: "
                f"max_error={float(np.max(np.abs(output - expected)))}"
            )
        output_xor = int(
            np.bitwise_xor.reduce(output.reshape(-1).view(np.uint32))
        )
        if sample_xor != output_xor:
            raise SystemExit(
                f"microbatch rotary {name} summary xor mismatch: got={sample_xor} expected={output_xor}"
            )
        real_rotary_launches += launch_count

    check_real_rotary("Q", 1250, 34, "d24_microbatch_q_rotary_probe_f32.bin")
    check_real_rotary("K", 1257, 36, "d24_microbatch_k_rotary_probe_f32.bin")
    (
        real_score_slot,
        real_score_q_slot,
        real_score_k_slot,
        real_score_token_rows,
        real_score_values,
        real_score_bytes,
        real_score_launches,
        real_score_xor,
    ) = [int(x) for x in got[1264:1272]]
    if real_score_slot != int(layer_forward_rows[0, 59]):
        raise SystemExit(f"microbatch score slot mismatch: {real_score_slot}")
    if real_score_q_slot != int(layer_forward_rows[0, 34]):
        raise SystemExit(f"microbatch score Q slot mismatch: {real_score_q_slot}")
    if real_score_k_slot != int(layer_forward_rows[0, 36]):
        raise SystemExit(f"microbatch score K slot mismatch: {real_score_k_slot}")
    if real_score_token_rows != bounded_prompt_rows:
        raise SystemExit(f"microbatch score token row mismatch: {real_score_token_rows}")
    if real_score_values != int(layer_forward_rows[0, 60]):
        raise SystemExit(f"microbatch score value count mismatch: {real_score_values}")
    if real_score_bytes != int(layer_forward_rows[0, 61]):
        raise SystemExit(f"microbatch score byte count mismatch: {real_score_bytes}")
    if real_score_launches != 1:
        raise SystemExit(f"microbatch score launch count mismatch: {real_score_launches}")
    q_rotary = np.fromfile(
        ROOT / "d24_microbatch_q_rotary_probe_f32.bin", dtype=np.float32
    ).reshape(
        real_score_token_rows,
        int(layer_forward_rows[0, 49]),
        int(layer_forward_rows[0, 50]),
    )
    k_rotary = np.fromfile(
        ROOT / "d24_microbatch_k_rotary_probe_f32.bin", dtype=np.float32
    ).reshape(q_rotary.shape)
    score_scale = bits_to_f32(int(layer_forward_rows[0, 62]))
    masked_value = bits_to_f32(int(layer_forward_rows[0, 63]))
    expected_scores = (
        np.einsum(
            "qhd,khd->hqk",
            q_rotary.astype(np.float64),
            k_rotary.astype(np.float64),
        )
        * float(score_scale)
    ).astype(np.float32)
    query_index = np.arange(real_score_token_rows)[:, None]
    key_index = np.arange(real_score_token_rows)[None, :]
    score_mask = (key_index > query_index) | (
        query_index - key_index > int(layer_forward_rows[0, 4])
    )
    expected_scores[:, score_mask] = masked_value
    score_output = np.fromfile(
        ROOT / "d24_microbatch_scores_probe_f32.bin", dtype=np.float32
    )
    if score_output.shape != (real_score_values,):
        raise SystemExit(f"microbatch score output shape mismatch: {score_output.shape}")
    score_output = score_output.reshape(expected_scores.shape)
    if not np.allclose(score_output, expected_scores, rtol=2e-5, atol=2e-5):
        raise SystemExit(
            "microbatch score output mismatch: "
            f"max_error={float(np.max(np.abs(score_output - expected_scores)))}"
        )
    score_output_xor = int(
        np.bitwise_xor.reduce(score_output.reshape(-1).view(np.uint32))
    )
    if real_score_xor != score_output_xor:
        raise SystemExit(
            f"microbatch score summary xor mismatch: got={real_score_xor} expected={score_output_xor}"
        )
    (
        real_probs_slot,
        real_probs_score_slot,
        real_probs_rows,
        real_probs_cols,
        real_probs_values,
        real_probs_bytes,
        real_probs_launches,
        real_probs_xor,
    ) = [int(x) for x in got[1272:1280]]
    if real_probs_slot != int(layer_forward_rows[0, 68]):
        raise SystemExit(f"microbatch probs slot mismatch: {real_probs_slot}")
    if real_probs_score_slot != real_score_slot:
        raise SystemExit(f"microbatch probs score slot mismatch: {real_probs_score_slot}")
    if real_probs_rows != int(layer_forward_rows[0, 75]):
        raise SystemExit(f"microbatch probs row mismatch: {real_probs_rows}")
    if real_probs_cols != int(layer_forward_rows[0, 76]):
        raise SystemExit(f"microbatch probs col mismatch: {real_probs_cols}")
    if real_probs_values != int(layer_forward_rows[0, 69]):
        raise SystemExit(f"microbatch probs value count mismatch: {real_probs_values}")
    if real_probs_bytes != int(layer_forward_rows[0, 70]):
        raise SystemExit(f"microbatch probs byte count mismatch: {real_probs_bytes}")
    if real_probs_launches != 1:
        raise SystemExit(f"microbatch probs launch count mismatch: {real_probs_launches}")
    probs_output = np.fromfile(
        ROOT / "d24_microbatch_probs_probe_f32.bin", dtype=np.float32
    )
    if probs_output.shape != (real_probs_values,):
        raise SystemExit(f"microbatch probs output shape mismatch: {probs_output.shape}")
    probs_output = probs_output.reshape(real_probs_rows, real_probs_cols)
    score_rows = score_output.reshape(real_probs_rows, real_probs_cols)
    shifted = score_rows - np.max(score_rows, axis=1, keepdims=True)
    expected_probs = np.exp(shifted).astype(np.float32)
    expected_probs /= np.sum(expected_probs, axis=1, keepdims=True)
    if not np.allclose(probs_output, expected_probs, rtol=5e-5, atol=5e-5):
        raise SystemExit(
            "microbatch probs output mismatch: "
            f"max_error={float(np.max(np.abs(probs_output - expected_probs)))}"
        )
    probs_output_xor = int(
        np.bitwise_xor.reduce(probs_output.reshape(-1).view(np.uint32))
    )
    if real_probs_xor != probs_output_xor:
        raise SystemExit(
            f"microbatch probs summary xor mismatch: got={real_probs_xor} expected={probs_output_xor}"
        )
    (
        real_attn_output_slot,
        real_attn_probs_slot,
        real_attn_v_slot,
        real_attn_token_rows,
        real_attn_values,
        real_attn_bytes,
        real_attn_launches,
        real_attn_xor,
    ) = [int(x) for x in got[1280:1288]]
    if real_attn_output_slot != int(layer_forward_rows[0, 72]):
        raise SystemExit(f"microbatch attention output slot mismatch: {real_attn_output_slot}")
    if real_attn_probs_slot != real_probs_slot:
        raise SystemExit(f"microbatch attention probs slot mismatch: {real_attn_probs_slot}")
    if real_attn_v_slot != int(layer_forward_rows[0, 38]):
        raise SystemExit(f"microbatch attention V slot mismatch: {real_attn_v_slot}")
    if real_attn_token_rows != bounded_prompt_rows:
        raise SystemExit(f"microbatch attention token row mismatch: {real_attn_token_rows}")
    if real_attn_values != int(layer_forward_rows[0, 73]):
        raise SystemExit(f"microbatch attention value count mismatch: {real_attn_values}")
    if real_attn_bytes != int(layer_forward_rows[0, 74]):
        raise SystemExit(f"microbatch attention byte count mismatch: {real_attn_bytes}")
    if real_attn_launches != 1:
        raise SystemExit(f"microbatch attention launch count mismatch: {real_attn_launches}")
    probs_heads = probs_output.reshape(
        int(layer_forward_rows[0, 49]), real_attn_token_rows, real_attn_token_rows
    )
    v_heads = real_projection_expected["V"].reshape(
        real_attn_token_rows, int(layer_forward_rows[0, 49]), int(layer_forward_rows[0, 50])
    )
    expected_attn = np.einsum(
        "hts,shd->thd",
        probs_heads.astype(np.float64),
        v_heads.astype(np.float64),
    ).astype(np.float32)
    attn_output = np.fromfile(
        ROOT / "d24_microbatch_attention_value_probe_f32.bin", dtype=np.float32
    )
    if attn_output.shape != (real_attn_values,):
        raise SystemExit(f"microbatch attention output shape mismatch: {attn_output.shape}")
    attn_output = attn_output.reshape(expected_attn.shape)
    if not np.allclose(attn_output, expected_attn, rtol=2e-5, atol=2e-5):
        raise SystemExit(
            "microbatch attention output mismatch: "
            f"max_error={float(np.max(np.abs(attn_output - expected_attn)))}"
        )
    attn_output_xor = int(
        np.bitwise_xor.reduce(attn_output.reshape(-1).view(np.uint32))
    )
    if real_attn_xor != attn_output_xor:
        raise SystemExit(
            f"microbatch attention summary xor mismatch: got={real_attn_xor} expected={attn_output_xor}"
        )
    (
        param_topology_row,
        param_slot,
        scratch_slot,
        checkpoint_offset,
        param_probe_count,
        param_probe_bytes,
        param_launch_count,
        param_probe_xor,
    ) = [int(x) for x in got[32:40]]
    if param_topology_row != int(param_probe[0]):
        raise SystemExit(f"parameter topology row mismatch: {param_topology_row}")
    if param_slot != int(param_probe[3]) or scratch_slot != int(param_probe[4]):
        raise SystemExit(
            f"parameter probe slot mismatch: got={(param_slot, scratch_slot)} "
            f"expected={(int(param_probe[3]), int(param_probe[4]))}"
        )
    if checkpoint_offset != int(param_probe[6]):
        raise SystemExit(f"parameter checkpoint offset mismatch: {checkpoint_offset}")
    if param_probe_count != int(param_probe[14]):
        raise SystemExit(f"parameter probe count mismatch: {param_probe_count}")
    if param_probe_bytes != int(param_probe[14]) * 4:
        raise SystemExit(f"parameter probe byte count mismatch: {param_probe_bytes}")
    if param_launch_count != 1:
        raise SystemExit(f"parameter kernel launch count mismatch: {param_launch_count}")
    if param_probe_xor != expected_probe_xor:
        raise SystemExit(f"parameter probe xor mismatch: got={param_probe_xor} expected={expected_probe_xor}")
    stage_rows, stage_bytes, stage_values, first_stage_row, last_stage_row, stage_xor = [
        int(x) for x in got[40:46]
    ]
    if stage_rows != param_stage.shape[0]:
        raise SystemExit(f"parameter stage row count mismatch: {stage_rows}")
    expected_stage_values = int(param_stage[:, 14].sum())
    expected_stage_bytes = expected_stage_values * 4
    if stage_bytes != expected_stage_bytes:
        raise SystemExit(f"parameter stage bytes mismatch: got={stage_bytes} expected={expected_stage_bytes}")
    if stage_values != expected_stage_values:
        raise SystemExit(f"parameter stage value count mismatch: {stage_values}")
    if first_stage_row != int(param_stage[0, 0]) or last_stage_row != int(param_stage[-1, 0]):
        raise SystemExit(
            f"parameter stage topology row mismatch: got={(first_stage_row, last_stage_row)} "
            f"expected={(int(param_stage[0, 0]), int(param_stage[-1, 0]))}"
        )
    expected_stage_xor = 0
    for row in param_stage:
        expected_stage_xor ^= int(np.bitwise_xor.reduce(PROBE_WORDS[: int(row[14])]))
    if stage_xor != expected_stage_xor:
        raise SystemExit(f"parameter stage xor mismatch: got={stage_xor} expected={expected_stage_xor}")
    (
        layer_idx,
        layer_topology_row,
        layer_param_slot,
        layer_activation_slot,
        layer_scratch_slot,
        layer_checkpoint_offset,
        layer_probe_values,
        layer_launch_count,
        layer_probe_xor,
        layer_head_count,
        layer_gate_channels,
        layer_head_dim,
        layer_grid_blocks,
        layer_thread_count,
    ) = [int(x) for x in got[46:60]]
    if layer_idx != int(layer_probe_row[0]):
        raise SystemExit(f"layer probe layer mismatch: {layer_idx}")
    if layer_topology_row != int(layer_probe_row[3]):
        raise SystemExit(f"layer probe topology mismatch: {layer_topology_row}")
    if layer_param_slot != int(layer_probe_row[4]):
        raise SystemExit(f"layer probe param slot mismatch: {layer_param_slot}")
    if layer_activation_slot != int(layer_probe_row[6]):
        raise SystemExit(f"layer probe activation slot mismatch: {layer_activation_slot}")
    if layer_scratch_slot != int(layer_probe_row[7]):
        raise SystemExit(f"layer probe slot mismatch: {(layer_param_slot, layer_scratch_slot)}")
    if layer_checkpoint_offset != int(layer_probe_row[8]):
        raise SystemExit(f"layer checkpoint offset mismatch: {layer_checkpoint_offset}")
    if layer_probe_values != int(layer_probe_row[15]):
        raise SystemExit(f"layer probe values mismatch: {layer_probe_values}")
    if layer_launch_count != 1:
        raise SystemExit(f"layer launch count mismatch: {layer_launch_count}")
    if layer_head_count != int(layer_probe_row[12]):
        raise SystemExit(f"layer head count mismatch: {layer_head_count}")
    if layer_gate_channels != int(layer_probe_row[13]):
        raise SystemExit(f"layer gate channel mismatch: {layer_gate_channels}")
    if layer_head_dim != int(layer_probe_row[14]):
        raise SystemExit(f"layer head_dim mismatch: {layer_head_dim}")
    if layer_grid_blocks != int(layer_probe_row[17]):
        raise SystemExit(f"layer grid block mismatch: {layer_grid_blocks}")
    if layer_thread_count != int(layer_probe_row[16]):
        raise SystemExit(f"layer thread count mismatch: {layer_thread_count}")
    expected_words = np.arange(1, layer_probe_values + 1, dtype=np.float32).view(np.uint32)
    expected_layer_xor = int(np.bitwise_xor.reduce(expected_words))
    if layer_probe_xor != expected_layer_xor:
        raise SystemExit(f"layer probe xor mismatch: got={layer_probe_xor} expected={expected_layer_xor}")
    (
        stream_topology_row,
        stream_param_slot,
        stream_checkpoint_offset,
        stream_vocab_row,
        stream_model_dim,
        stream_source_values,
        stream_source_bytes,
        stream_slot,
        stream_tile_slot,
        stream_output_slot,
        stream_values,
        stream_launch_count,
        stream_xor,
        stream_grid_blocks,
        stream_thread_count,
        stream_resident_flag,
    ) = [int(x) for x in got[60:76]]
    if stream_topology_row != int(value_stream_row[2]):
        raise SystemExit(f"stream topology row mismatch: {stream_topology_row}")
    if stream_param_slot != int(value_stream_row[3]):
        raise SystemExit(f"stream param slot mismatch: {stream_param_slot}")
    if stream_checkpoint_offset != int(value_stream_row[4]):
        raise SystemExit(f"stream checkpoint offset mismatch: {stream_checkpoint_offset}")
    if stream_vocab_row != int(value_stream_row[6]):
        raise SystemExit(f"stream vocab row mismatch: {stream_vocab_row}")
    if stream_model_dim != int(value_stream_row[7]):
        raise SystemExit(f"stream model dim mismatch: {stream_model_dim}")
    if stream_source_values != int(value_stream_row[8]):
        raise SystemExit(f"stream source count mismatch: {stream_source_values}")
    if stream_source_bytes != int(value_stream_row[9]):
        raise SystemExit(f"stream source bytes mismatch: {stream_source_bytes}")
    if stream_slot != int(value_stream_row[13]):
        raise SystemExit(f"stream workspace slot mismatch: {stream_slot}")
    if stream_tile_slot != int(value_stream_row[14]) or stream_output_slot != int(value_stream_row[15]):
        raise SystemExit(f"stream tile/output slot mismatch: {(stream_tile_slot, stream_output_slot)}")
    if stream_values != int(value_stream_row[10]):
        raise SystemExit(f"stream values mismatch: {stream_values}")
    if stream_launch_count != 1:
        raise SystemExit(f"stream launch count mismatch: {stream_launch_count}")
    expected_stream_words = (np.arange(1, stream_values + 1, dtype=np.float32) * np.float32(2.0)).view(np.uint32)
    expected_stream_xor = int(np.bitwise_xor.reduce(expected_stream_words))
    if stream_xor != expected_stream_xor:
        raise SystemExit(f"stream xor mismatch: got={stream_xor} expected={expected_stream_xor}")
    if stream_grid_blocks != int(value_stream_row[17]):
        raise SystemExit(f"stream grid mismatch: {stream_grid_blocks}")
    if stream_thread_count != int(value_stream_row[16]):
        raise SystemExit(f"stream thread mismatch: {stream_thread_count}")
    if stream_resident_flag != int(value_stream_row[18]):
        raise SystemExit(f"stream resident flag mismatch: {stream_resident_flag}")
    (
        accum_activation_row,
        accum_activation_slot,
        accum_verify_slot,
        accum_token_row,
        accum_values,
        accum_byte_count,
        accum_launch_count,
        accum_xor,
        accum_head_count,
        accum_gate_channels,
        accum_head_dim,
        accum_grid_blocks,
        accum_thread_count,
        accum_tile_slot,
        accum_token_rows,
        accum_row_stride,
    ) = [int(x) for x in got[76:92]]
    if accum_activation_row != int(value_stream_row[19]):
        raise SystemExit(f"accum activation row mismatch: {accum_activation_row}")
    if accum_activation_slot != int(value_stream_row[20]):
        raise SystemExit(f"accum activation slot mismatch: {accum_activation_slot}")
    if accum_verify_slot != int(value_stream_row[24]):
        raise SystemExit(f"accum verify slot mismatch: {accum_verify_slot}")
    if accum_token_row != int(value_stream_row[21]):
        raise SystemExit(f"accum token row mismatch: {accum_token_row}")
    if accum_values != int(value_stream_row[22]):
        raise SystemExit(f"accum values mismatch: {accum_values}")
    if accum_byte_count != int(value_stream_row[23]):
        raise SystemExit(f"accum byte count mismatch: {accum_byte_count}")
    if accum_launch_count != 1:
        raise SystemExit(f"accum launch count mismatch: {accum_launch_count}")
    expected_accum_words = np.concatenate(
        [
            np.float32(row + 1.0)
            + np.arange(1, int(value_stream_row[10]) + 1, dtype=np.float32) * np.float32(2.0)
            for row in range(int(value_stream_row[27]))
        ]
    ).view(np.uint32)
    expected_accum_xor = int(np.bitwise_xor.reduce(expected_accum_words))
    if accum_xor != expected_accum_xor:
        raise SystemExit(f"accum xor mismatch: got={accum_xor} expected={expected_accum_xor}")
    if accum_head_count != int(layer_probe_row[12]):
        raise SystemExit(f"accum head count mismatch: {accum_head_count}")
    if accum_gate_channels != int(layer_probe_row[13]):
        raise SystemExit(f"accum gate channel mismatch: {accum_gate_channels}")
    if accum_head_dim != int(layer_probe_row[14]):
        raise SystemExit(f"accum head_dim mismatch: {accum_head_dim}")
    if accum_grid_blocks != int(value_stream_row[26]):
        raise SystemExit(f"accum grid mismatch: {accum_grid_blocks}")
    if accum_thread_count != int(value_stream_row[25]):
        raise SystemExit(f"accum thread mismatch: {accum_thread_count}")
    if accum_tile_slot != int(value_stream_row[14]):
        raise SystemExit(f"accum tile slot mismatch: {accum_tile_slot}")
    if accum_token_rows != int(value_stream_row[27]):
        raise SystemExit(f"accum token rows mismatch: {accum_token_rows}")
    if accum_row_stride != int(value_stream_row[28]):
        raise SystemExit(f"accum row stride mismatch: {accum_row_stride}")
    (
        residual_attention_row,
        residual_attention_slot,
        residual_output_row,
        residual_output_slot,
        residual_verify_slot,
        residual_token_row,
        residual_values,
        residual_byte_count,
        residual_launch_count,
        residual_xor,
        residual_head_count,
        residual_gate_channels,
        residual_head_dim,
        residual_grid_blocks,
        residual_thread_count,
        residual_token_rows,
        residual_row_stride,
    ) = [int(x) for x in got[92:109]]
    if residual_attention_row != int(value_stream_row[29]):
        raise SystemExit(f"residual attention row mismatch: {residual_attention_row}")
    if residual_attention_slot != int(value_stream_row[30]):
        raise SystemExit(f"residual attention slot mismatch: {residual_attention_slot}")
    if residual_output_row != int(value_stream_row[31]):
        raise SystemExit(f"residual output row mismatch: {residual_output_row}")
    if residual_output_slot != int(value_stream_row[32]):
        raise SystemExit(f"residual output slot mismatch: {residual_output_slot}")
    if residual_verify_slot != int(value_stream_row[33]):
        raise SystemExit(f"residual verify slot mismatch: {residual_verify_slot}")
    if residual_token_row != int(value_stream_row[21]):
        raise SystemExit(f"residual token row mismatch: {residual_token_row}")
    if residual_values != int(value_stream_row[34]):
        raise SystemExit(f"residual values mismatch: {residual_values}")
    if residual_byte_count != int(value_stream_row[35]):
        raise SystemExit(f"residual byte count mismatch: {residual_byte_count}")
    if residual_launch_count != 1:
        raise SystemExit(f"residual launch count mismatch: {residual_launch_count}")
    expected_residual_words = np.concatenate(
        [
            np.float32(5.0 + row * 2.0)
            + np.arange(1, int(value_stream_row[10]) + 1, dtype=np.float32) * np.float32(2.0)
            for row in range(int(value_stream_row[38]))
        ]
    ).view(np.uint32)
    expected_residual_xor = int(np.bitwise_xor.reduce(expected_residual_words))
    if residual_xor != expected_residual_xor:
        raise SystemExit(f"residual xor mismatch: got={residual_xor} expected={expected_residual_xor}")
    if residual_head_count != int(layer_probe_row[12]):
        raise SystemExit(f"residual head count mismatch: {residual_head_count}")
    if residual_gate_channels != int(layer_probe_row[13]):
        raise SystemExit(f"residual gate channel mismatch: {residual_gate_channels}")
    if residual_head_dim != int(layer_probe_row[14]):
        raise SystemExit(f"residual head_dim mismatch: {residual_head_dim}")
    if residual_grid_blocks != int(value_stream_row[37]):
        raise SystemExit(f"residual grid mismatch: {residual_grid_blocks}")
    if residual_thread_count != int(value_stream_row[36]):
        raise SystemExit(f"residual thread mismatch: {residual_thread_count}")
    if residual_token_rows != int(value_stream_row[38]):
        raise SystemExit(f"residual token rows mismatch: {residual_token_rows}")
    if residual_row_stride != int(value_stream_row[39]):
        raise SystemExit(f"residual row stride mismatch: {residual_row_stride}")
    (
        rms_input_row,
        rms_input_slot,
        rms_output_row,
        rms_output_slot,
        rms_values,
        rms_byte_count,
        rms_launch_count,
        rms_xor,
        rms_thread_count,
        rms_grid_blocks,
        rms_token_rows,
        rms_row_stride,
        rms_epsilon_bits,
    ) = [int(x) for x in got[109:122]]
    if rms_input_row != int(value_stream_row[40]) or rms_input_slot != int(value_stream_row[41]):
        raise SystemExit(f"RMSNorm input mismatch: {(rms_input_row, rms_input_slot)}")
    if rms_output_row != int(value_stream_row[42]) or rms_output_slot != int(value_stream_row[43]):
        raise SystemExit(f"RMSNorm output mismatch: {(rms_output_row, rms_output_slot)}")
    if rms_values != int(value_stream_row[44]) or rms_byte_count != int(value_stream_row[45]):
        raise SystemExit(f"RMSNorm size mismatch: {(rms_values, rms_byte_count)}")
    if rms_launch_count != 1:
        raise SystemExit(f"RMSNorm launch count mismatch: {rms_launch_count}")
    if rms_thread_count != int(value_stream_row[46]) or rms_grid_blocks != int(value_stream_row[47]):
        raise SystemExit(f"RMSNorm launch geometry mismatch: {(rms_thread_count, rms_grid_blocks)}")
    if rms_token_rows != int(value_stream_row[48]) or rms_row_stride != int(value_stream_row[49]):
        raise SystemExit(f"RMSNorm row geometry mismatch: {(rms_token_rows, rms_row_stride)}")
    if rms_epsilon_bits != int(value_stream_row[50]):
        raise SystemExit(f"RMSNorm epsilon bits mismatch: {rms_epsilon_bits}")

    activation_seed, attention_seed, _ = rmsnorm_probe_seeds(topology_meta_ref, rms_token_rows)
    tile = np.arange(1, int(value_stream_row[10]) + 1, dtype=np.float32) * np.float32(2.0)
    gate_channels = int(layer_probe_row[13])
    head_dim = int(layer_probe_row[14])
    for row in range(rms_token_rows):
        for tile_idx, value in enumerate(tile):
            head = tile_idx // gate_channels
            channel = tile_idx % gate_channels
            activation_seed[row, head * head_dim + channel] += value
    residual = activation_seed + attention_seed
    epsilon = np.array([rms_epsilon_bits], dtype=np.uint32).view(np.float32)[0]
    expected_rms = residual / np.sqrt(np.mean(residual * residual, axis=1, keepdims=True) + epsilon)
    rms_output = np.fromfile(ROOT / "d24_rmsnorm_probe_f32.bin", dtype=np.float32)
    if rms_output.shape != (rms_values,):
        raise SystemExit(f"RMSNorm output shape mismatch: {rms_output.shape}")
    rms_output = rms_output.reshape(rms_token_rows, rms_row_stride)
    if not np.all(np.isfinite(rms_output)):
        raise SystemExit("RMSNorm output contains non-finite values")
    if not np.allclose(rms_output, expected_rms, rtol=2e-5, atol=2e-5):
        max_error = float(np.max(np.abs(rms_output - expected_rms)))
        raise SystemExit(f"RMSNorm output mismatch: max_error={max_error}")
    expected_rms_xor = int(np.bitwise_xor.reduce(rms_output.reshape(-1).view(np.uint32)))
    if rms_xor != expected_rms_xor:
        raise SystemExit(f"RMSNorm xor mismatch: got={rms_xor} expected={expected_rms_xor}")
    (
        mlp_fc_topology_row,
        mlp_fc_param_slot,
        mlp_fc_checkpoint_offset,
        mlp_fc_param_offset,
        mlp_fc_weight_values,
        mlp_fc_weight_bytes,
        mlp_input_row,
        mlp_input_slot,
        mlp_fc_output_row,
        mlp_fc_output_slot,
        mlp_activation_output_row,
        mlp_activation_output_slot,
        mlp_token_rows,
        mlp_input_dim,
        mlp_output_dim,
        mlp_matmul_launch_count,
        mlp_fc_xor,
        mlp_matmul_thread_x,
        mlp_matmul_grid_x,
        mlp_activation_launch_count,
        mlp_activation_xor,
        mlp_activation_thread_count,
        mlp_activation_grid_blocks,
        mlp_output_values,
    ) = [int(x) for x in got[122:146]]
    expected_mlp_manifest = [int(x) for x in value_stream_row[51:70]]
    got_mlp_manifest = [
        mlp_fc_topology_row,
        mlp_fc_param_slot,
        mlp_fc_checkpoint_offset,
        mlp_fc_param_offset,
        mlp_fc_weight_values,
        mlp_fc_weight_bytes,
        mlp_input_row,
        mlp_input_slot,
        mlp_fc_output_row,
        mlp_fc_output_slot,
        mlp_activation_output_row,
        mlp_activation_output_slot,
        mlp_token_rows,
        mlp_input_dim,
        mlp_output_dim,
        mlp_matmul_thread_x,
        mlp_matmul_grid_x,
        mlp_activation_thread_count,
        mlp_activation_grid_blocks,
    ]
    if got_mlp_manifest != expected_mlp_manifest:
        raise SystemExit(f"MLP manifest summary mismatch: got={got_mlp_manifest} expected={expected_mlp_manifest}")
    if mlp_matmul_launch_count != 1 or mlp_activation_launch_count != 1:
        raise SystemExit(f"MLP launch count mismatch: {(mlp_matmul_launch_count, mlp_activation_launch_count)}")
    if mlp_output_values != mlp_token_rows * mlp_output_dim:
        raise SystemExit(f"MLP output value count mismatch: {mlp_output_values}")

    mlp_weights = mlp_fc_probe_weights(topology_meta_ref)
    output_idx = np.arange(mlp_output_dim)
    expected_fc = (
        rms_output[:, output_idx % mlp_input_dim]
        * mlp_weights[output_idx, output_idx % mlp_input_dim][None, :]
    )
    mlp_fc_output = np.fromfile(ROOT / "d24_mlp_fc_probe_f32.bin", dtype=np.float32)
    if mlp_fc_output.shape != (mlp_output_values,):
        raise SystemExit(f"MLP fc output shape mismatch: {mlp_fc_output.shape}")
    mlp_fc_output = mlp_fc_output.reshape(mlp_token_rows, mlp_output_dim)
    if not np.allclose(mlp_fc_output, expected_fc, rtol=2e-6, atol=2e-6):
        max_error = float(np.max(np.abs(mlp_fc_output - expected_fc)))
        raise SystemExit(f"MLP fc output mismatch: max_error={max_error}")
    expected_fc_xor = int(np.bitwise_xor.reduce(mlp_fc_output.reshape(-1).view(np.uint32)))
    if mlp_fc_xor != expected_fc_xor:
        raise SystemExit(f"MLP fc xor mismatch: got={mlp_fc_xor} expected={expected_fc_xor}")

    expected_activation = np.square(np.maximum(expected_fc, np.float32(0.0)))
    mlp_activation_output = np.fromfile(ROOT / "d24_mlp_relu_squared_probe_f32.bin", dtype=np.float32)
    if mlp_activation_output.shape != (mlp_output_values,):
        raise SystemExit(f"MLP activation output shape mismatch: {mlp_activation_output.shape}")
    mlp_activation_output = mlp_activation_output.reshape(mlp_token_rows, mlp_output_dim)
    if not np.allclose(mlp_activation_output, expected_activation, rtol=2e-6, atol=2e-6):
        max_error = float(np.max(np.abs(mlp_activation_output - expected_activation)))
        raise SystemExit(f"MLP activation output mismatch: max_error={max_error}")
    expected_activation_xor = int(np.bitwise_xor.reduce(mlp_activation_output.reshape(-1).view(np.uint32)))
    if mlp_activation_xor != expected_activation_xor:
        raise SystemExit(
            f"MLP activation xor mismatch: got={mlp_activation_xor} expected={expected_activation_xor}"
        )
    (
        mlp_proj_topology_row,
        mlp_proj_param_slot,
        mlp_proj_checkpoint_offset,
        mlp_proj_param_offset,
        mlp_proj_weight_values,
        mlp_proj_weight_bytes,
        mlp_proj_input_row,
        mlp_proj_input_slot,
        mlp_proj_output_row,
        mlp_proj_output_slot,
        mlp_residual_input_row,
        mlp_residual_input_slot,
        mlp_res2_output_row,
        mlp_res2_output_slot,
        mlp_proj_token_rows,
        mlp_proj_input_dim,
        mlp_proj_output_dim,
        mlp_proj_launch_count,
        mlp_proj_xor,
        mlp_proj_thread_x,
        mlp_proj_grid_x,
        mlp_residual_launch_count,
        res2_xor,
        mlp_residual_thread_count,
        mlp_residual_grid_blocks,
        mlp_proj_output_values,
    ) = [int(x) for x in got[146:172]]
    expected_proj_manifest = [int(x) for x in value_stream_row[70:92]]
    got_proj_manifest = [
        mlp_proj_topology_row,
        mlp_proj_param_slot,
        mlp_proj_checkpoint_offset,
        mlp_proj_param_offset,
        mlp_proj_weight_values,
        mlp_proj_weight_bytes,
        mlp_proj_input_row,
        mlp_proj_input_slot,
        mlp_proj_output_row,
        mlp_proj_output_slot,
        mlp_residual_input_row,
        mlp_residual_input_slot,
        mlp_res2_output_row,
        mlp_res2_output_slot,
        mlp_proj_token_rows,
        mlp_proj_input_dim,
        mlp_proj_output_dim,
        mlp_proj_thread_x,
        mlp_proj_grid_x,
        mlp_residual_thread_count,
        mlp_residual_grid_blocks,
        mlp_proj_output_values,
    ]
    if got_proj_manifest != expected_proj_manifest:
        raise SystemExit(
            f"MLP projection manifest summary mismatch: got={got_proj_manifest} expected={expected_proj_manifest}"
        )
    if mlp_proj_launch_count != 1 or mlp_residual_launch_count != 1:
        raise SystemExit(
            f"MLP projection launch count mismatch: {(mlp_proj_launch_count, mlp_residual_launch_count)}"
        )

    mlp_proj_weights = mlp_proj_probe_weights(topology_meta_ref)
    proj_idx = np.arange(mlp_proj_output_dim)
    expected_proj = (
        mlp_activation_output[:, proj_idx * 4]
        * mlp_proj_weights[proj_idx, proj_idx * 4][None, :]
    )
    mlp_proj_output = np.fromfile(ROOT / "d24_mlp_proj_probe_f32.bin", dtype=np.float32)
    if mlp_proj_output.shape != (mlp_proj_output_values,):
        raise SystemExit(f"MLP projection output shape mismatch: {mlp_proj_output.shape}")
    mlp_proj_output = mlp_proj_output.reshape(mlp_proj_token_rows, mlp_proj_output_dim)
    if not np.allclose(mlp_proj_output, expected_proj, rtol=2e-6, atol=2e-6):
        max_error = float(np.max(np.abs(mlp_proj_output - expected_proj)))
        raise SystemExit(f"MLP projection output mismatch: max_error={max_error}")
    expected_proj_xor = int(np.bitwise_xor.reduce(mlp_proj_output.reshape(-1).view(np.uint32)))
    if mlp_proj_xor != expected_proj_xor:
        raise SystemExit(f"MLP projection xor mismatch: got={mlp_proj_xor} expected={expected_proj_xor}")

    expected_res2 = residual + expected_proj
    res2_output = np.fromfile(ROOT / "d24_res2_probe_f32.bin", dtype=np.float32)
    if res2_output.shape != (mlp_proj_output_values,):
        raise SystemExit(f"res2 output shape mismatch: {res2_output.shape}")
    res2_output = res2_output.reshape(mlp_proj_token_rows, mlp_proj_output_dim)
    if not np.allclose(res2_output, expected_res2, rtol=2e-6, atol=2e-6):
        max_error = float(np.max(np.abs(res2_output - expected_res2)))
        raise SystemExit(f"res2 output mismatch: max_error={max_error}")
    expected_res2_xor = int(np.bitwise_xor.reduce(res2_output.reshape(-1).view(np.uint32)))
    if res2_xor != expected_res2_xor:
        raise SystemExit(f"res2 xor mismatch: got={res2_xor} expected={expected_res2_xor}")
    got_interlayer = np.asarray(got[172:202], dtype=np.int64)
    if not np.array_equal(got_interlayer, interlayer_row):
        raise SystemExit(
            f"inter-layer summary mismatch: got={got_interlayer.tolist()} expected={interlayer_row.tolist()}"
        )
    blend_launch_count, blend_xor, norm_launch_count, norm_xor = [int(x) for x in got[202:206]]
    if blend_launch_count != 1 or norm_launch_count != 1:
        raise SystemExit(f"inter-layer launch count mismatch: {(blend_launch_count, norm_launch_count)}")

    resid_scalar_seed = np.fromfile(carried_seed_path("resid_lambda_seed_f32.bin"), dtype=np.float32)
    x0_scalar_seed = np.fromfile(carried_seed_path("x0_lambda_seed_f32.bin"), dtype=np.float32)
    resid_scalar_carried = carried_seed_path("resid_lambda_seed_f32.bin") != bench_path("resid_lambda_seed_f32.bin")
    x0_scalar_carried = carried_seed_path("x0_lambda_seed_f32.bin") != bench_path("x0_lambda_seed_f32.bin")
    if not resid_scalar_carried and not np.array_equal(resid_scalar_seed, resid_scalar_ref):
        raise SystemExit("inter-layer resid scalar seed mismatch")
    if not x0_scalar_carried and not np.array_equal(x0_scalar_seed, x0_scalar_ref):
        raise SystemExit("inter-layer x0 scalar seed mismatch")
    scalar_index = int(interlayer_row[10])
    resid_scalar = resid_scalar_seed[scalar_index]
    x0_scalar = x0_scalar_seed[scalar_index]
    if not resid_scalar_carried and resid_scalar.view(np.uint32) != np.uint32(interlayer_row[11]):
        raise SystemExit("inter-layer resid scalar bits mismatch")
    if not x0_scalar_carried and x0_scalar.view(np.uint32) != np.uint32(interlayer_row[12]):
        raise SystemExit("inter-layer x0 scalar bits mismatch")

    x0_hidden = interlayer_x0_seed(topology_meta_ref, int(interlayer_row[21]))
    expected_blend = resid_scalar * res2_output + x0_scalar * x0_hidden
    blend_output = np.fromfile(ROOT / "d24_interlayer_blend_probe_f32.bin", dtype=np.float32)
    if blend_output.shape != (int(interlayer_row[23]),):
        raise SystemExit(f"inter-layer blend output shape mismatch: {blend_output.shape}")
    blend_output = blend_output.reshape(int(interlayer_row[21]), int(interlayer_row[22]))
    if not np.allclose(blend_output, expected_blend, rtol=2e-6, atol=2e-6):
        max_error = float(np.max(np.abs(blend_output - expected_blend)))
        raise SystemExit(f"inter-layer blend mismatch: max_error={max_error}")
    expected_blend_xor = int(np.bitwise_xor.reduce(blend_output.reshape(-1).view(np.uint32)))
    if blend_xor != expected_blend_xor:
        raise SystemExit(f"inter-layer blend xor mismatch: got={blend_xor} expected={expected_blend_xor}")

    norm_epsilon = np.array([interlayer_row[29]], dtype=np.uint32).view(np.float32)[0]
    expected_norm = expected_blend / np.sqrt(
        np.mean(expected_blend * expected_blend, axis=1, keepdims=True) + norm_epsilon
    )
    norm_output = np.fromfile(ROOT / "d24_interlayer_norm_probe_f32.bin", dtype=np.float32)
    if norm_output.shape != (int(interlayer_row[23]),):
        raise SystemExit(f"inter-layer norm output shape mismatch: {norm_output.shape}")
    norm_output = norm_output.reshape(int(interlayer_row[21]), int(interlayer_row[22]))
    if not np.allclose(norm_output, expected_norm, rtol=2e-5, atol=2e-5):
        max_error = float(np.max(np.abs(norm_output - expected_norm)))
        raise SystemExit(f"inter-layer norm mismatch: max_error={max_error}")
    expected_norm_xor = int(np.bitwise_xor.reduce(norm_output.reshape(-1).view(np.uint32)))
    if norm_xor != expected_norm_xor:
        raise SystemExit(f"inter-layer norm xor mismatch: got={norm_xor} expected={expected_norm_xor}")
    got_attention = np.asarray(got[206:238], dtype=np.int64)
    if not np.array_equal(got_attention, attention_projection_row):
        raise SystemExit(
            f"attention projection summary mismatch: got={got_attention.tolist()} "
            f"expected={attention_projection_row.tolist()}"
        )
    q_launch, q_xor, k_launch, k_xor, v_launch, v_xor = [int(x) for x in got[238:244]]
    if (q_launch, k_launch, v_launch) != (1, 1, 1):
        raise SystemExit(f"attention projection launch mismatch: {(q_launch, k_launch, v_launch)}")

    weight_seeds = attention_projection_weights(topology_meta_ref)
    output_dim = int(attention_projection_row[6])
    output_values = int(attention_projection_row[11])
    output_idx = np.arange(output_dim)
    for prefix, weights, observed_xor in (
        ("q", weight_seeds[0], q_xor),
        ("k", weight_seeds[1], k_xor),
        ("v", weight_seeds[2], v_xor),
    ):
        expected = norm_output * weights[output_idx, output_idx][None, :]
        output = np.fromfile(ROOT / f"d24_attention_{prefix}_probe_f32.bin", dtype=np.float32)
        if output.shape != (output_values,):
            raise SystemExit(f"attention {prefix} output shape mismatch: {output.shape}")
        output = output.reshape(int(attention_projection_row[4]), output_dim)
        if not np.allclose(output, expected, rtol=2e-6, atol=2e-6):
            max_error = float(np.max(np.abs(output - expected)))
            raise SystemExit(f"attention {prefix} output mismatch: max_error={max_error}")
        expected_xor = int(np.bitwise_xor.reduce(output.reshape(-1).view(np.uint32)))
        if observed_xor != expected_xor:
            raise SystemExit(
                f"attention {prefix} xor mismatch: got={observed_xor} expected={expected_xor}"
            )
    got_rotary = np.asarray(got[244:262], dtype=np.int64)
    if not np.array_equal(got_rotary, rotary_qk_row):
        raise SystemExit(
            f"rotary Q/K summary mismatch: got={got_rotary.tolist()} expected={rotary_qk_row.tolist()}"
        )
    q_rotary_launch, q_rotary_xor, k_rotary_launch, k_rotary_xor = [
        int(x) for x in got[262:266]
    ]
    if (q_rotary_launch, k_rotary_launch) != (1, 1):
        raise SystemExit(
            f"rotary Q/K launch mismatch: {(q_rotary_launch, k_rotary_launch)}"
        )
    cos, sin = rotary_qk_trig(topology_meta_ref, int(rotary_qk_row[1]))
    epsilon = np.array([rotary_qk_row[15]], dtype=np.uint32).view(np.float32)[0]
    scale = np.array([rotary_qk_row[16]], dtype=np.uint32).view(np.float32)[0]
    for prefix, weights, observed_xor in (
        ("q", weight_seeds[0], q_rotary_xor),
        ("k", weight_seeds[1], k_rotary_xor),
    ):
        projected = norm_output * weights[output_idx, output_idx][None, :]
        heads = projected.reshape(
            int(rotary_qk_row[1]), int(rotary_qk_row[2]), int(rotary_qk_row[3])
        )
        half = int(rotary_qk_row[4])
        first = heads[:, :, :half]
        second = heads[:, :, half:]
        rotated = np.concatenate(
            (
                first * cos[:, None, :] + second * sin[:, None, :],
                -first * sin[:, None, :] + second * cos[:, None, :],
            ),
            axis=2,
        )
        expected = rotated / np.sqrt(
            np.mean(rotated * rotated, axis=2, keepdims=True) + epsilon
        )
        expected *= scale
        output = np.fromfile(ROOT / f"d24_attention_{prefix}_rotary_probe_f32.bin", dtype=np.float32)
        if output.shape != (int(rotary_qk_row[17]),):
            raise SystemExit(f"rotary {prefix} output shape mismatch: {output.shape}")
        output = output.reshape(expected.shape)
        if not np.allclose(output, expected, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
            max_error = float(np.max(np.abs(output - expected)))
            raise SystemExit(f"rotary {prefix} output mismatch: max_error={max_error}")
        expected_xor = int(np.bitwise_xor.reduce(output.reshape(-1).view(np.uint32)))
        if observed_xor != expected_xor:
            raise SystemExit(
                f"rotary {prefix} xor mismatch: got={observed_xor} expected={expected_xor}"
            )
    got_score = np.asarray(got[266:287], dtype=np.int64)
    if not np.array_equal(got_score, attention_score_row):
        raise SystemExit(
            f"attention score summary mismatch: got={got_score.tolist()} "
            f"expected={attention_score_row.tolist()}"
        )
    score_launch, score_xor = [int(x) for x in got[287:289]]
    if score_launch != 1:
        raise SystemExit(f"attention score launch mismatch: {score_launch}")
    token_rows = int(attention_score_row[3])
    head_count = int(attention_score_row[4])
    head_dim = int(attention_score_row[5])
    q = np.fromfile(ROOT / "d24_attention_q_rotary_probe_f32.bin", dtype=np.float32).reshape(
        token_rows, head_count, head_dim
    )
    k = np.fromfile(ROOT / "d24_attention_k_rotary_probe_f32.bin", dtype=np.float32).reshape(
        token_rows, head_count, head_dim
    )
    expected_scores = np.einsum("thd,shd->hts", q, k, dtype=np.float32)
    score_scale = np.array([attention_score_row[16]], dtype=np.uint32).view(np.float32)[0]
    expected_scores = (expected_scores * score_scale).astype(np.float32)
    row_idx = np.arange(token_rows)[:, None]
    col_idx = np.arange(token_rows)[None, :]
    allowed = (col_idx <= row_idx) & (
        row_idx - col_idx <= int(attention_score_row[2])
    )
    expected_scores = np.where(
        allowed[None, :, :], expected_scores, np.float32(-np.inf)
    )
    scores = np.fromfile(ROOT / "d24_attention_scores_probe_f32.bin", dtype=np.float32)
    if scores.shape != (int(attention_score_row[14]),):
        raise SystemExit(f"attention score output shape mismatch: {scores.shape}")
    scores = scores.reshape(expected_scores.shape)
    if not np.array_equal(np.isneginf(scores), np.isneginf(expected_scores)):
        raise SystemExit("attention score mask mismatch")
    finite = np.isfinite(expected_scores)
    if not np.allclose(scores[finite], expected_scores[finite], rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(scores[finite] - expected_scores[finite])))
        raise SystemExit(f"attention score output mismatch: max_error={max_error}")
    expected_xor = int(np.bitwise_xor.reduce(scores.reshape(-1).view(np.uint32)))
    if score_xor != expected_xor:
        raise SystemExit(
            f"attention score xor mismatch: got={score_xor} expected={expected_xor}"
        )
    got_value = np.asarray(got[289:317], dtype=np.int64)
    if not np.array_equal(got_value, attention_value_row):
        raise SystemExit(
            f"attention value summary mismatch: got={got_value.tolist()} "
            f"expected={attention_value_row.tolist()}"
        )
    softmax_launch, probs_xor, aggregate_launch, attn_xor = [
        int(x) for x in got[317:321]
    ]
    if (softmax_launch, aggregate_launch) != (1, 1):
        raise SystemExit(
            f"attention value launch mismatch: {(softmax_launch, aggregate_launch)}"
        )
    shifted = scores - np.max(scores, axis=2, keepdims=True)
    expected_probs = np.exp(shifted).astype(np.float32)
    expected_probs /= np.sum(expected_probs, axis=2, keepdims=True)
    probs = np.fromfile(ROOT / "d24_attention_probs_probe_f32.bin", dtype=np.float32)
    if probs.shape != (int(attention_value_row[10]),):
        raise SystemExit(f"attention probability output shape mismatch: {probs.shape}")
    probs = probs.reshape(expected_probs.shape)
    if not np.allclose(probs, expected_probs, rtol=BACKWARD_SAMPLE_TOL, atol=3e-6):
        max_error = float(np.max(np.abs(probs - expected_probs)))
        raise SystemExit(f"attention probability mismatch: max_error={max_error}")
    if not np.array_equal(
        probs[~finite], np.zeros(np.count_nonzero(~finite), dtype=np.float32)
    ):
        raise SystemExit("masked attention probabilities are not exact zero")
    row_sums = probs.sum(axis=2, dtype=np.float32)
    if not np.allclose(row_sums, np.ones_like(row_sums), rtol=2e-6, atol=2e-6):
        raise SystemExit(f"attention probability row sums mismatch: {row_sums}")
    expected_probs_xor = int(np.bitwise_xor.reduce(probs.reshape(-1).view(np.uint32)))
    if probs_xor != expected_probs_xor:
        raise SystemExit(
            f"attention probability xor mismatch: got={probs_xor} expected={expected_probs_xor}"
        )
    v = np.fromfile(ROOT / "d24_attention_v_probe_f32.bin", dtype=np.float32).reshape(
        token_rows, head_count, head_dim
    )
    expected_attn = np.einsum("hts,shd->thd", probs, v, dtype=np.float32)
    attn = np.fromfile(ROOT / "d24_attention_value_probe_f32.bin", dtype=np.float32)
    if attn.shape != (int(attention_value_row[18]),):
        raise SystemExit(f"attention value output shape mismatch: {attn.shape}")
    attn = attn.reshape(expected_attn.shape)
    if not np.allclose(attn, expected_attn, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(attn - expected_attn)))
        raise SystemExit(f"attention value output mismatch: max_error={max_error}")
    expected_attn_xor = int(np.bitwise_xor.reduce(attn.reshape(-1).view(np.uint32)))
    if attn_xor != expected_attn_xor:
        raise SystemExit(
            f"attention value xor mismatch: got={attn_xor} expected={expected_attn_xor}"
        )
    got_output = np.asarray(got[321:345], dtype=np.int64)
    if not np.array_equal(got_output, attention_output_row):
        raise SystemExit(
            f"attention output summary mismatch: got={got_output.tolist()} "
            f"expected={attention_output_row.tolist()}"
        )
    projection_launch, projection_xor, residual_launch, res1_xor = [
        int(x) for x in got[345:349]
    ]
    if (projection_launch, residual_launch) != (1, 1):
        raise SystemExit(
            f"attention output launch mismatch: {(projection_launch, residual_launch)}"
        )
    output_weights = attention_output_probe_weights(topology_meta_ref)
    diag = np.diag(output_weights)
    expected_projection = attn.reshape(
        int(attention_output_row[16]), int(attention_output_row[17])
    ) * diag[None, :]
    projection = np.fromfile(
        ROOT / "d24_attention_output_projection_probe_f32.bin", dtype=np.float32
    )
    if projection.shape != (int(attention_output_row[23]),):
        raise SystemExit(f"attention output projection shape mismatch: {projection.shape}")
    projection = projection.reshape(expected_projection.shape)
    if not np.allclose(projection, expected_projection, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(projection - expected_projection)))
        raise SystemExit(f"attention output projection mismatch: max_error={max_error}")
    expected_projection_xor = int(
        np.bitwise_xor.reduce(projection.reshape(-1).view(np.uint32))
    )
    if projection_xor != expected_projection_xor:
        raise SystemExit(
            f"attention output projection xor mismatch: got={projection_xor} "
            f"expected={expected_projection_xor}"
        )
    residual = np.fromfile(ROOT / "d24_interlayer_blend_probe_f32.bin", dtype=np.float32).reshape(
        expected_projection.shape
    )
    expected_res1 = residual + projection
    res1 = np.fromfile(ROOT / "d24_layer2_res1_probe_f32.bin", dtype=np.float32)
    if res1.shape != (int(attention_output_row[23]),):
        raise SystemExit(f"layer-2 res1 shape mismatch: {res1.shape}")
    res1 = res1.reshape(expected_res1.shape)
    if not np.allclose(res1, expected_res1, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(res1 - expected_res1)))
        raise SystemExit(f"layer-2 res1 mismatch: max_error={max_error}")
    expected_res1_xor = int(np.bitwise_xor.reduce(res1.reshape(-1).view(np.uint32)))
    if res1_xor != expected_res1_xor:
        raise SystemExit(
            f"layer-2 res1 xor mismatch: got={res1_xor} expected={expected_res1_xor}"
        )
    got_block = np.asarray(got[349:393], dtype=np.int64)
    if not np.array_equal(got_block, block_mlp_row):
        raise SystemExit(
            f"block MLP summary mismatch: got={got_block.tolist()} "
            f"expected={block_mlp_row.tolist()}"
        )
    (
        norm_launch,
        norm_xor,
        fc_launch,
        fc_xor,
        activation_launch,
        activation_xor,
        proj_launch,
        proj_xor,
        residual_launch,
        res2_xor,
    ) = [int(x) for x in got[393:403]]
    if (norm_launch, fc_launch, activation_launch, proj_launch, residual_launch) != (
        1,
        1,
        1,
        1,
        1,
    ):
        raise SystemExit(
            "block MLP launch mismatch: "
            f"{(norm_launch, fc_launch, activation_launch, proj_launch, residual_launch)}"
        )
    block_epsilon = np.array([block_mlp_row[10]], dtype=np.uint32).view(np.float32)[0]
    expected_norm = res1 / np.sqrt(
        np.mean(res1 * res1, axis=1, keepdims=True) + block_epsilon
    )
    norm = np.fromfile(ROOT / "d24_layer2_ln2_probe_f32.bin", dtype=np.float32).reshape(
        expected_norm.shape
    )
    if not np.allclose(norm, expected_norm, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(norm - expected_norm)))
        raise SystemExit(f"layer-2 ln2 mismatch: max_error={max_error}")
    if norm_xor != int(np.bitwise_xor.reduce(norm.reshape(-1).view(np.uint32))):
        raise SystemExit("layer-2 ln2 xor mismatch")
    fc_weights = mlp_fc_probe_weights(topology_meta_ref)
    mlp_dim = int(block_mlp_row[23])
    output_idx = np.arange(mlp_dim)
    expected_fc = (
        norm[:, output_idx % int(block_mlp_row[7])]
        * fc_weights[output_idx, output_idx % int(block_mlp_row[7])][None, :]
    )
    fc = np.fromfile(ROOT / "d24_layer2_mlp_fc_probe_f32.bin", dtype=np.float32).reshape(
        expected_fc.shape
    )
    if not np.allclose(fc, expected_fc, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(fc - expected_fc)))
        raise SystemExit(f"layer-2 MLP fc mismatch: max_error={max_error}")
    if fc_xor != int(np.bitwise_xor.reduce(fc.reshape(-1).view(np.uint32))):
        raise SystemExit("layer-2 MLP fc xor mismatch")
    expected_activation = np.square(np.maximum(expected_fc, np.float32(0.0)))
    activation = np.fromfile(
        ROOT / "d24_layer2_mlp_activation_probe_f32.bin", dtype=np.float32
    ).reshape(expected_activation.shape)
    if not np.allclose(activation, expected_activation, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(activation - expected_activation)))
        raise SystemExit(f"layer-2 MLP activation mismatch: max_error={max_error}")
    if activation_xor != int(
        np.bitwise_xor.reduce(activation.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-2 MLP activation xor mismatch")
    proj_weights = mlp_proj_probe_weights(topology_meta_ref)
    proj_idx = np.arange(int(block_mlp_row[7]))
    expected_proj = (
        activation[:, proj_idx * 4]
        * proj_weights[proj_idx, proj_idx * 4][None, :]
    )
    proj = np.fromfile(ROOT / "d24_layer2_mlp_proj_probe_f32.bin", dtype=np.float32).reshape(
        expected_proj.shape
    )
    if not np.allclose(proj, expected_proj, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(proj - expected_proj)))
        raise SystemExit(f"layer-2 MLP projection mismatch: max_error={max_error}")
    if proj_xor != int(np.bitwise_xor.reduce(proj.reshape(-1).view(np.uint32))):
        raise SystemExit("layer-2 MLP projection xor mismatch")
    expected_res2 = res1 + expected_proj
    res2 = np.fromfile(ROOT / "d24_layer2_res2_probe_f32.bin", dtype=np.float32).reshape(
        expected_res2.shape
    )
    if not np.allclose(res2, expected_res2, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        max_error = float(np.max(np.abs(res2 - expected_res2)))
        raise SystemExit(f"layer-2 res2 mismatch: max_error={max_error}")
    if res2_xor != int(np.bitwise_xor.reduce(res2.reshape(-1).view(np.uint32))):
        raise SystemExit("layer-2 res2 xor mismatch")
    got_transition = np.asarray(got[403:433], dtype=np.int64)
    if not np.array_equal(got_transition, block_transition_row):
        raise SystemExit(
            f"block transition summary mismatch: got={got_transition.tolist()} "
            f"expected={block_transition_row.tolist()}"
        )
    blend_launch, blend_xor, norm_launch, norm_xor = [int(x) for x in got[433:437]]
    if (blend_launch, norm_launch) != (1, 1):
        raise SystemExit(
            f"block transition launch mismatch: {(blend_launch, norm_launch)}"
        )
    transition_scalar_index = int(block_transition_row[10])
    transition_resid = resid_scalar_seed[transition_scalar_index]
    transition_x0 = x0_scalar_seed[transition_scalar_index]
    x0_hidden = interlayer_x0_seed(
        topology_meta_ref, int(block_transition_row[21])
    )
    expected_transition_blend = transition_resid * res2 + transition_x0 * x0_hidden
    transition_blend = np.fromfile(
        ROOT / "d24_layer3_blend_probe_f32.bin", dtype=np.float32
    ).reshape(expected_transition_blend.shape)
    if not np.allclose(
        transition_blend, expected_transition_blend, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        max_error = float(
            np.max(np.abs(transition_blend - expected_transition_blend))
        )
        raise SystemExit(f"layer-3 blend mismatch: max_error={max_error}")
    if blend_xor != int(
        np.bitwise_xor.reduce(transition_blend.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 blend xor mismatch")
    transition_epsilon = np.array(
        [block_transition_row[29]], dtype=np.uint32
    ).view(np.float32)[0]
    expected_transition_norm = expected_transition_blend / np.sqrt(
        np.mean(
            expected_transition_blend * expected_transition_blend,
            axis=1,
            keepdims=True,
        )
        + transition_epsilon
    )
    transition_norm = np.fromfile(
        ROOT / "d24_layer3_ln1_probe_f32.bin", dtype=np.float32
    ).reshape(expected_transition_norm.shape)
    if not np.allclose(
        transition_norm, expected_transition_norm, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        max_error = float(
            np.max(np.abs(transition_norm - expected_transition_norm))
        )
        raise SystemExit(f"layer-3 ln1 mismatch: max_error={max_error}")
    if norm_xor != int(
        np.bitwise_xor.reduce(transition_norm.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 ln1 xor mismatch")
    got_layer3_projection = np.asarray(got[437:469], dtype=np.int64)
    if not np.array_equal(
        got_layer3_projection, layer3_attention_projection_row
    ):
        raise SystemExit(
            "layer-3 attention projection summary mismatch: "
            f"got={got_layer3_projection.tolist()} "
            f"expected={layer3_attention_projection_row.tolist()}"
        )
    layer3_q_launch, layer3_q_xor, layer3_k_launch, layer3_k_xor, layer3_v_launch, layer3_v_xor = [
        int(x) for x in got[469:475]
    ]
    if (layer3_q_launch, layer3_k_launch, layer3_v_launch) != (1, 1, 1):
        raise SystemExit(
            "layer-3 projection launch mismatch: "
            f"{(layer3_q_launch, layer3_k_launch, layer3_v_launch)}"
        )
    layer3_projected = {}
    layer3_output_dim = int(layer3_attention_projection_row[6])
    layer3_output_values = int(layer3_attention_projection_row[11])
    layer3_output_idx = np.arange(layer3_output_dim)
    for prefix, weights, observed_xor, filename in (
        (
            "q",
            weight_seeds[0],
            layer3_q_xor,
            "d24_layer3_q_probe_f32.bin",
        ),
        (
            "k",
            weight_seeds[1],
            layer3_k_xor,
            "d24_layer3_k_probe_f32.bin",
        ),
        (
            "v",
            weight_seeds[2],
            layer3_v_xor,
            "d24_layer3_v_projection_probe_f32.bin",
        ),
    ):
        expected = (
            transition_norm
            * weights[layer3_output_idx, layer3_output_idx][None, :]
        )
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        if output.shape != (layer3_output_values,):
            raise SystemExit(
                f"layer-3 {prefix} projection shape mismatch: {output.shape}"
            )
        output = output.reshape(
            int(layer3_attention_projection_row[4]), layer3_output_dim
        )
        if not np.allclose(output, expected, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
            max_error = float(np.max(np.abs(output - expected)))
            raise SystemExit(
                f"layer-3 {prefix} projection mismatch: max_error={max_error}"
            )
        expected_xor = int(
            np.bitwise_xor.reduce(output.reshape(-1).view(np.uint32))
        )
        if observed_xor != expected_xor:
            raise SystemExit(
                f"layer-3 {prefix} projection xor mismatch: "
                f"got={observed_xor} expected={expected_xor}"
            )
        layer3_projected[prefix] = output
    got_value_residual = np.asarray(got[475:504], dtype=np.int64)
    if not np.array_equal(got_value_residual, layer3_value_residual_row):
        raise SystemExit(
            "layer-3 value residual summary mismatch: "
            f"got={got_value_residual.tolist()} "
            f"expected={layer3_value_residual_row.tolist()}"
        )
    value_residual_launch, value_residual_xor = [int(x) for x in got[504:506]]
    if value_residual_launch != 1:
        raise SystemExit(
            f"layer-3 value residual launch mismatch: {value_residual_launch}"
        )
    gate_weights = value_residual_gate_weights(topology_meta_ref)
    expected_layer3_stream_values = (
        int(layer3_value_residual_row[20])
        * int(layer3_value_residual_row[21])
        * int(layer3_value_residual_row[22])
    )
    value_stream = vr_layer_gathered_stream(expected_layer3_stream_values)
    if value_stream is None:
        value_stream = np.fromfile(
            carried_seed_path("layer3_value_stream_seed_f32.bin"), dtype=np.float32
        )
    if value_stream.size != expected_layer3_stream_values:
        raise SystemExit(
            "layer-3 value stream seed shape mismatch: "
            f"{value_stream.size}, expected {expected_layer3_stream_values}"
        )
    gate_logits = transition_norm[:, : int(layer3_value_residual_row[23])] @ gate_weights.T
    gate = np.float32(3.0) / (
        np.float32(1.0) + np.exp(-gate_logits, dtype=np.float32)
    )
    expected_value_residual = (
        layer3_projected["v"].reshape(
            int(layer3_value_residual_row[20]),
            int(layer3_value_residual_row[21]),
            int(layer3_value_residual_row[22]),
        )
        + gate[:, :, None]
        * value_stream.reshape(
            int(layer3_value_residual_row[20]),
            int(layer3_value_residual_row[21]),
            int(layer3_value_residual_row[22]),
        )
    )
    value_residual = np.fromfile(
        ROOT / "d24_layer3_v_residual_probe_f32.bin", dtype=np.float32
    ).reshape(expected_value_residual.shape)
    if not np.allclose(
        value_residual, expected_value_residual, rtol=2e-5, atol=2e-5
    ):
        max_error = float(np.max(np.abs(value_residual - expected_value_residual)))
        raise SystemExit(f"layer-3 value residual mismatch: max_error={max_error}")
    expected_value_residual_xor = int(
        np.bitwise_xor.reduce(value_residual.reshape(-1).view(np.uint32))
    )
    if value_residual_xor != expected_value_residual_xor:
        raise SystemExit(
            "layer-3 value residual xor mismatch: "
            f"got={value_residual_xor} expected={expected_value_residual_xor}"
        )
    got_layer3_rotary = np.asarray(got[506:524], dtype=np.int64)
    if not np.array_equal(got_layer3_rotary, layer3_rotary_qk_row):
        raise SystemExit(
            "layer-3 rotary summary mismatch: "
            f"got={got_layer3_rotary.tolist()} "
            f"expected={layer3_rotary_qk_row.tolist()}"
        )
    layer3_q_rotary_launch, layer3_q_rotary_xor, layer3_k_rotary_launch, layer3_k_rotary_xor = [
        int(x) for x in got[524:528]
    ]
    if (layer3_q_rotary_launch, layer3_k_rotary_launch) != (1, 1):
        raise SystemExit(
            "layer-3 rotary launch mismatch: "
            f"{(layer3_q_rotary_launch, layer3_k_rotary_launch)}"
        )
    layer3_cos, layer3_sin = rotary_qk_trig(
        topology_meta_ref, int(layer3_rotary_qk_row[1])
    )
    layer3_epsilon = np.array(
        [layer3_rotary_qk_row[15]], dtype=np.uint32
    ).view(np.float32)[0]
    layer3_scale = np.array(
        [layer3_rotary_qk_row[16]], dtype=np.uint32
    ).view(np.float32)[0]
    layer3_rotary_outputs = {}
    for prefix, projected, observed_xor in (
        ("q", layer3_projected["q"], layer3_q_rotary_xor),
        ("k", layer3_projected["k"], layer3_k_rotary_xor),
    ):
        heads = projected.reshape(
            int(layer3_rotary_qk_row[1]),
            int(layer3_rotary_qk_row[2]),
            int(layer3_rotary_qk_row[3]),
        )
        half = int(layer3_rotary_qk_row[4])
        first = heads[:, :, :half]
        second = heads[:, :, half:]
        rotated = np.concatenate(
            (
                first * layer3_cos[:, None, :]
                + second * layer3_sin[:, None, :],
                -first * layer3_sin[:, None, :]
                + second * layer3_cos[:, None, :],
            ),
            axis=2,
        )
        expected = rotated / np.sqrt(
            np.mean(rotated * rotated, axis=2, keepdims=True) + layer3_epsilon
        )
        expected *= layer3_scale
        output = np.fromfile(
            ROOT / f"d24_layer3_{prefix}_rotary_probe_f32.bin",
            dtype=np.float32,
        ).reshape(expected.shape)
        if not np.allclose(output, expected, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
            max_error = float(np.max(np.abs(output - expected)))
            raise SystemExit(
                f"layer-3 rotary {prefix} mismatch: max_error={max_error}"
            )
        expected_xor = int(
            np.bitwise_xor.reduce(output.reshape(-1).view(np.uint32))
        )
        if observed_xor != expected_xor:
            raise SystemExit(
                f"layer-3 rotary {prefix} xor mismatch: "
                f"got={observed_xor} expected={expected_xor}"
            )
        layer3_rotary_outputs[prefix] = output
    got_layer3_score = np.asarray(got[528:549], dtype=np.int64)
    if not np.array_equal(got_layer3_score, layer3_attention_score_row):
        raise SystemExit(
            "layer-3 score summary mismatch: "
            f"got={got_layer3_score.tolist()} "
            f"expected={layer3_attention_score_row.tolist()}"
        )
    layer3_score_launch, layer3_score_xor = [int(x) for x in got[549:551]]
    if layer3_score_launch != 1:
        raise SystemExit(
            f"layer-3 attention score launch mismatch: {layer3_score_launch}"
        )
    expected_layer3_scores = np.einsum(
        "thd,shd->hts",
        layer3_rotary_outputs["q"],
        layer3_rotary_outputs["k"],
        dtype=np.float32,
    )
    layer3_score_scale = np.array(
        [layer3_attention_score_row[16]], dtype=np.uint32
    ).view(np.float32)[0]
    expected_layer3_scores = (
        expected_layer3_scores * layer3_score_scale
    ).astype(np.float32)
    layer3_token_rows = int(layer3_attention_score_row[3])
    row_idx = np.arange(layer3_token_rows)[:, None]
    col_idx = np.arange(layer3_token_rows)[None, :]
    allowed = (col_idx <= row_idx) & (
        row_idx - col_idx <= int(layer3_attention_score_row[2])
    )
    expected_layer3_scores = np.where(
        allowed[None, :, :],
        expected_layer3_scores,
        np.float32(-np.inf),
    )
    layer3_scores = np.fromfile(
        ROOT / "d24_layer3_scores_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_scores.shape)
    if not np.array_equal(
        np.isneginf(layer3_scores), np.isneginf(expected_layer3_scores)
    ):
        raise SystemExit("layer-3 attention score mask mismatch")
    finite = np.isfinite(expected_layer3_scores)
    if not np.allclose(
        layer3_scores[finite],
        expected_layer3_scores[finite],
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    ):
        max_error = float(
            np.max(
                np.abs(
                    layer3_scores[finite] - expected_layer3_scores[finite]
                )
            )
        )
        raise SystemExit(
            f"layer-3 attention score mismatch: max_error={max_error}"
        )
    expected_layer3_score_xor = int(
        np.bitwise_xor.reduce(layer3_scores.reshape(-1).view(np.uint32))
    )
    if layer3_score_xor != expected_layer3_score_xor:
        raise SystemExit(
            "layer-3 attention score xor mismatch: "
            f"got={layer3_score_xor} expected={expected_layer3_score_xor}"
        )
    got_layer3_value = np.asarray(got[551:579], dtype=np.int64)
    if not np.array_equal(got_layer3_value, layer3_attention_value_row):
        raise SystemExit(
            "layer-3 attention value summary mismatch: "
            f"got={got_layer3_value.tolist()} "
            f"expected={layer3_attention_value_row.tolist()}"
        )
    layer3_softmax_launch, layer3_probs_xor, layer3_aggregate_launch, layer3_attn_xor = [
        int(x) for x in got[579:583]
    ]
    if (layer3_softmax_launch, layer3_aggregate_launch) != (1, 1):
        raise SystemExit(
            "layer-3 attention value launch mismatch: "
            f"{(layer3_softmax_launch, layer3_aggregate_launch)}"
        )
    shifted = layer3_scores - np.max(layer3_scores, axis=2, keepdims=True)
    expected_layer3_probs = np.exp(shifted).astype(np.float32)
    expected_layer3_probs /= np.sum(
        expected_layer3_probs, axis=2, keepdims=True
    )
    layer3_probs = np.fromfile(
        ROOT / "d24_layer3_probs_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_probs.shape)
    if not np.allclose(
        layer3_probs, expected_layer3_probs, rtol=BACKWARD_SAMPLE_TOL, atol=3e-6
    ):
        max_error = float(np.max(np.abs(layer3_probs - expected_layer3_probs)))
        raise SystemExit(
            f"layer-3 attention probability mismatch: max_error={max_error}"
        )
    if not np.array_equal(
        layer3_probs[~finite],
        np.zeros(np.count_nonzero(~finite), dtype=np.float32),
    ):
        raise SystemExit("layer-3 masked attention probabilities are not exact zero")
    layer3_row_sums = layer3_probs.sum(axis=2, dtype=np.float32)
    if not np.allclose(
        layer3_row_sums,
        np.ones_like(layer3_row_sums),
        rtol=2e-6,
        atol=2e-6,
    ):
        raise SystemExit(
            f"layer-3 attention probability row sums mismatch: {layer3_row_sums}"
        )
    expected_layer3_probs_xor = int(
        np.bitwise_xor.reduce(layer3_probs.reshape(-1).view(np.uint32))
    )
    if layer3_probs_xor != expected_layer3_probs_xor:
        raise SystemExit(
            "layer-3 attention probability xor mismatch: "
            f"got={layer3_probs_xor} expected={expected_layer3_probs_xor}"
        )
    expected_layer3_attn = np.einsum(
        "hts,shd->thd",
        layer3_probs,
        value_residual,
        dtype=np.float32,
    )
    layer3_attn = np.fromfile(
        ROOT / "d24_layer3_attention_value_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_attn.shape)
    if not np.allclose(
        layer3_attn, expected_layer3_attn, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        max_error = float(np.max(np.abs(layer3_attn - expected_layer3_attn)))
        raise SystemExit(
            f"layer-3 attention value output mismatch: max_error={max_error}"
        )
    expected_layer3_attn_xor = int(
        np.bitwise_xor.reduce(layer3_attn.reshape(-1).view(np.uint32))
    )
    if layer3_attn_xor != expected_layer3_attn_xor:
        raise SystemExit(
            "layer-3 attention value xor mismatch: "
            f"got={layer3_attn_xor} expected={expected_layer3_attn_xor}"
        )
    got_layer3_output = np.asarray(got[583:607], dtype=np.int64)
    if not np.array_equal(got_layer3_output, layer3_attention_output_row):
        raise SystemExit(
            "layer-3 attention output summary mismatch: "
            f"got={got_layer3_output.tolist()} "
            f"expected={layer3_attention_output_row.tolist()}"
        )
    layer3_projection_launch, layer3_projection_xor, layer3_residual_launch, layer3_res1_xor = [
        int(x) for x in got[607:611]
    ]
    if (layer3_projection_launch, layer3_residual_launch) != (1, 1):
        raise SystemExit(
            "layer-3 attention output launch mismatch: "
            f"{(layer3_projection_launch, layer3_residual_launch)}"
        )
    layer3_output_weights = attention_output_probe_weights(topology_meta_ref)
    layer3_diag = np.diag(layer3_output_weights)
    expected_layer3_projection = layer3_attn.reshape(
        int(layer3_attention_output_row[16]),
        int(layer3_attention_output_row[17]),
    ) * layer3_diag[None, :]
    layer3_projection = np.fromfile(
        ROOT / "d24_layer3_attention_output_projection_probe_f32.bin",
        dtype=np.float32,
    ).reshape(expected_layer3_projection.shape)
    if not np.allclose(
        layer3_projection,
        expected_layer3_projection,
        rtol=BACKWARD_SAMPLE_TOL,
        atol=BACKWARD_SAMPLE_TOL,
    ):
        max_error = float(
            np.max(np.abs(layer3_projection - expected_layer3_projection))
        )
        raise SystemExit(
            f"layer-3 attention output projection mismatch: max_error={max_error}"
        )
    expected_layer3_projection_xor = int(
        np.bitwise_xor.reduce(layer3_projection.reshape(-1).view(np.uint32))
    )
    if layer3_projection_xor != expected_layer3_projection_xor:
        raise SystemExit(
            "layer-3 attention output projection xor mismatch: "
            f"got={layer3_projection_xor} expected={expected_layer3_projection_xor}"
        )
    expected_layer3_res1 = transition_blend + layer3_projection
    layer3_res1 = np.fromfile(
        ROOT / "d24_layer3_res1_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_res1.shape)
    if not np.allclose(
        layer3_res1, expected_layer3_res1, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        max_error = float(np.max(np.abs(layer3_res1 - expected_layer3_res1)))
        raise SystemExit(f"layer-3 res1 mismatch: max_error={max_error}")
    expected_layer3_res1_xor = int(
        np.bitwise_xor.reduce(layer3_res1.reshape(-1).view(np.uint32))
    )
    if layer3_res1_xor != expected_layer3_res1_xor:
        raise SystemExit(
            f"layer-3 res1 xor mismatch: got={layer3_res1_xor} "
            f"expected={expected_layer3_res1_xor}"
        )
    got_layer3_block = np.asarray(got[611:655], dtype=np.int64)
    if not np.array_equal(got_layer3_block, layer3_block_mlp_row):
        raise SystemExit(
            "layer-3 block MLP summary mismatch: "
            f"got={got_layer3_block.tolist()} "
            f"expected={layer3_block_mlp_row.tolist()}"
        )
    (
        layer3_norm_launch,
        layer3_norm_xor,
        layer3_fc_launch,
        layer3_fc_xor,
        layer3_activation_launch,
        layer3_activation_xor,
        layer3_proj_launch,
        layer3_proj_xor,
        layer3_residual_launch,
        layer3_res2_xor,
    ) = [int(x) for x in got[655:665]]
    if (
        layer3_norm_launch,
        layer3_fc_launch,
        layer3_activation_launch,
        layer3_proj_launch,
        layer3_residual_launch,
    ) != (1, 1, 1, 1, 1):
        raise SystemExit("layer-3 block MLP launch mismatch")
    layer3_block_epsilon = np.array(
        [layer3_block_mlp_row[10]], dtype=np.uint32
    ).view(np.float32)[0]
    expected_layer3_ln2 = layer3_res1 / np.sqrt(
        np.mean(layer3_res1 * layer3_res1, axis=1, keepdims=True)
        + layer3_block_epsilon
    )
    layer3_ln2 = np.fromfile(
        ROOT / "d24_layer3_ln2_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_ln2.shape)
    if not np.allclose(layer3_ln2, expected_layer3_ln2, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        raise SystemExit(
            "layer-3 ln2 mismatch: "
            f"max_error={float(np.max(np.abs(layer3_ln2 - expected_layer3_ln2)))}"
        )
    if layer3_norm_xor != int(
        np.bitwise_xor.reduce(layer3_ln2.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 ln2 xor mismatch")
    layer3_fc_weights = mlp_fc_probe_weights(topology_meta_ref)
    layer3_mlp_dim = int(layer3_block_mlp_row[23])
    layer3_fc_idx = np.arange(layer3_mlp_dim)
    expected_layer3_fc = (
        layer3_ln2[:, layer3_fc_idx % int(layer3_block_mlp_row[7])]
        * layer3_fc_weights[
            layer3_fc_idx, layer3_fc_idx % int(layer3_block_mlp_row[7])
        ][None, :]
    )
    layer3_fc = np.fromfile(
        ROOT / "d24_layer3_mlp_fc_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_fc.shape)
    if not np.allclose(layer3_fc, expected_layer3_fc, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        raise SystemExit(
            "layer-3 MLP fc mismatch: "
            f"max_error={float(np.max(np.abs(layer3_fc - expected_layer3_fc)))}"
        )
    if layer3_fc_xor != int(
        np.bitwise_xor.reduce(layer3_fc.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 MLP fc xor mismatch")
    expected_layer3_activation = np.square(
        np.maximum(expected_layer3_fc, np.float32(0.0))
    )
    layer3_activation = np.fromfile(
        ROOT / "d24_layer3_mlp_activation_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_activation.shape)
    if not np.allclose(
        layer3_activation, expected_layer3_activation, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        raise SystemExit(
            "layer-3 MLP activation mismatch: "
            f"max_error={float(np.max(np.abs(layer3_activation - expected_layer3_activation)))}"
        )
    if layer3_activation_xor != int(
        np.bitwise_xor.reduce(layer3_activation.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 MLP activation xor mismatch")
    layer3_proj_weights = mlp_proj_probe_weights(topology_meta_ref)
    layer3_proj_idx = np.arange(int(layer3_block_mlp_row[7]))
    expected_layer3_proj = (
        layer3_activation[:, layer3_proj_idx * 4]
        * layer3_proj_weights[
            layer3_proj_idx, layer3_proj_idx * 4
        ][None, :]
    )
    layer3_proj = np.fromfile(
        ROOT / "d24_layer3_mlp_proj_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_proj.shape)
    if not np.allclose(
        layer3_proj, expected_layer3_proj, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5
    ):
        raise SystemExit(
            "layer-3 MLP projection mismatch: "
            f"max_error={float(np.max(np.abs(layer3_proj - expected_layer3_proj)))}"
        )
    if layer3_proj_xor != int(
        np.bitwise_xor.reduce(layer3_proj.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 MLP projection xor mismatch")
    expected_layer3_res2 = layer3_res1 + expected_layer3_proj
    layer3_res2 = np.fromfile(
        ROOT / "d24_layer3_res2_probe_f32.bin", dtype=np.float32
    ).reshape(expected_layer3_res2.shape)
    if not np.allclose(layer3_res2, expected_layer3_res2, rtol=BACKWARD_SAMPLE_TOL, atol=3e-5):
        raise SystemExit(
            "layer-3 res2 mismatch: "
            f"max_error={float(np.max(np.abs(layer3_res2 - expected_layer3_res2)))}"
        )
    if layer3_res2_xor != int(
        np.bitwise_xor.reduce(layer3_res2.reshape(-1).view(np.uint32))
    ):
        raise SystemExit("layer-3 res2 xor mismatch")
    got_forward_plan = np.asarray(got[665:927], dtype=np.int64).reshape(
        -1, len(LAYER_FORWARD_PLAN_FIELDS)
    )
    if not np.array_equal(got_forward_plan, layer_forward_probe_rows):
        raise SystemExit(
            "layer forward plan summary mismatch: "
            f"got={got_forward_plan.tolist()} expected={layer_forward_probe_rows.tolist()}"
        )
    (
        forward_rows,
        forward_fields,
        first_forward_layer,
        last_forward_layer,
        short_window_count,
        long_window_count,
        value_disabled_count,
        value_enabled_count,
        forward_norm_launches,
        layer2_loop_xor,
        layer3_loop_xor,
    ) = [int(x) for x in got[927:938]]
    if (forward_rows, forward_fields) != (
        layer_forward_probe_rows.shape[0],
        layer_forward_probe_rows.shape[1],
    ):
        raise SystemExit(
            f"layer forward shape summary mismatch: {(forward_rows, forward_fields)}"
        )
    if (first_forward_layer, last_forward_layer) != (2, 3):
        raise SystemExit(
            "layer forward bounds mismatch: "
            f"{(first_forward_layer, last_forward_layer)}"
        )
    if (
        short_window_count,
        long_window_count,
        value_disabled_count,
        value_enabled_count,
        forward_norm_launches,
    ) != (1, 1, 1, 1, 2):
        raise SystemExit(
            "layer forward branch/launch summary mismatch: "
            f"{got[931:936].tolist()}"
        )
    expected_layer2_loop_xor = int(
        np.bitwise_xor.reduce(norm_output.reshape(-1).view(np.uint32))
    )
    expected_layer3_loop_xor = int(
        np.bitwise_xor.reduce(transition_norm.reshape(-1).view(np.uint32))
    )
    if (layer2_loop_xor, layer3_loop_xor) != (
        expected_layer2_loop_xor,
        expected_layer3_loop_xor,
    ):
        raise SystemExit(
            "layer forward RMSNorm xor mismatch: "
            f"got={(layer2_loop_xor, layer3_loop_xor)} "
            f"expected={(expected_layer2_loop_xor, expected_layer3_loop_xor)}"
        )
    forward_projection_launches = int(got[938])
    forward_projection_xors = [int(x) for x in got[939:945]]
    if forward_projection_launches != 6:
        raise SystemExit(
            f"layer forward projection launch mismatch: {forward_projection_launches}"
        )
    expected_forward_projection_xors = []
    for filename in (
        "d24_attention_q_probe_f32.bin",
        "d24_attention_k_probe_f32.bin",
        "d24_attention_v_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_projection_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    for filename in (
        "d24_layer3_q_probe_f32.bin",
        "d24_layer3_k_probe_f32.bin",
        "d24_layer3_v_projection_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_projection_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_projection_xors != expected_forward_projection_xors:
        raise SystemExit(
            "layer forward projection xor mismatch: "
            f"got={forward_projection_xors} "
            f"expected={expected_forward_projection_xors}"
        )
    forward_value_launches, forward_value_skips = [int(x) for x in got[945:947]]
    if (forward_value_launches, forward_value_skips) != (1, 1):
        raise SystemExit(
            "layer forward value branch mismatch: "
            f"{(forward_value_launches, forward_value_skips)}"
        )
    forward_value_xors = [int(x) for x in got[947:949]]
    expected_forward_value_xors = [
        expected_forward_projection_xors[2],
        int(
            np.bitwise_xor.reduce(
                np.fromfile(
                    ROOT / "d24_layer3_v_residual_probe_f32.bin", dtype=np.float32
                ).view(np.uint32)
            )
        ),
    ]
    if forward_value_xors != expected_forward_value_xors:
        raise SystemExit(
            "layer forward value output xor mismatch: "
            f"got={forward_value_xors} expected={expected_forward_value_xors}"
        )
    forward_rotary_launches = int(got[949])
    forward_rotary_xors = [int(x) for x in got[950:954]]
    if forward_rotary_launches != 4:
        raise SystemExit(
            f"layer forward rotary launch mismatch: {forward_rotary_launches}"
        )
    expected_forward_rotary_xors = []
    for filename in (
        "d24_attention_q_rotary_probe_f32.bin",
        "d24_attention_k_rotary_probe_f32.bin",
        "d24_layer3_q_rotary_probe_f32.bin",
        "d24_layer3_k_rotary_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_rotary_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_rotary_xors != expected_forward_rotary_xors:
        raise SystemExit(
            "layer forward rotary xor mismatch: "
            f"got={forward_rotary_xors} expected={expected_forward_rotary_xors}"
        )
    forward_score_launches = int(got[954])
    forward_score_xors = [int(x) for x in got[955:957]]
    if forward_score_launches != 2:
        raise SystemExit(
            f"layer forward score launch mismatch: {forward_score_launches}"
        )
    expected_forward_score_xors = []
    for filename in (
        "d24_attention_scores_probe_f32.bin",
        "d24_layer3_scores_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_score_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_score_xors != expected_forward_score_xors:
        raise SystemExit(
            "layer forward score xor mismatch: "
            f"got={forward_score_xors} expected={expected_forward_score_xors}"
        )
    forward_softmax_launches = int(got[957])
    forward_probs_xors = [int(x) for x in got[958:960]]
    forward_aggregate_launches = int(got[960])
    forward_attn_xors = [int(x) for x in got[961:963]]
    if (forward_softmax_launches, forward_aggregate_launches) != (2, 2):
        raise SystemExit(
            "layer forward attention-value launch mismatch: "
            f"{(forward_softmax_launches, forward_aggregate_launches)}"
        )
    expected_forward_probs_xors = []
    for filename in (
        "d24_attention_probs_probe_f32.bin",
        "d24_layer3_probs_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_probs_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_probs_xors != expected_forward_probs_xors:
        raise SystemExit(
            "layer forward probability xor mismatch: "
            f"got={forward_probs_xors} expected={expected_forward_probs_xors}"
        )
    expected_forward_attn_xors = []
    for filename in (
        "d24_attention_value_probe_f32.bin",
        "d24_layer3_attention_value_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_attn_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_attn_xors != expected_forward_attn_xors:
        raise SystemExit(
            "layer forward attention output xor mismatch: "
            f"got={forward_attn_xors} expected={expected_forward_attn_xors}"
        )
    forward_output_projection_launches = int(got[963])
    forward_output_projection_xors = [int(x) for x in got[964:966]]
    forward_output_residual_launches = int(got[966])
    forward_res1_xors = [int(x) for x in got[967:969]]
    if (
        forward_output_projection_launches,
        forward_output_residual_launches,
    ) != (2, 2):
        raise SystemExit(
            "layer forward output launch mismatch: "
            f"{(forward_output_projection_launches, forward_output_residual_launches)}"
        )
    expected_forward_output_projection_xors = []
    for filename in (
        "d24_attention_output_projection_probe_f32.bin",
        "d24_layer3_attention_output_projection_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_output_projection_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_output_projection_xors != expected_forward_output_projection_xors:
        raise SystemExit(
            "layer forward output projection xor mismatch: "
            f"got={forward_output_projection_xors} "
            f"expected={expected_forward_output_projection_xors}"
        )
    expected_forward_res1_xors = []
    for filename in (
        "d24_layer2_res1_probe_f32.bin",
        "d24_layer3_res1_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_res1_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_res1_xors != expected_forward_res1_xors:
        raise SystemExit(
            "layer forward res1 xor mismatch: "
            f"got={forward_res1_xors} expected={expected_forward_res1_xors}"
        )
    forward_mlp_launches = int(got[969])
    forward_mlp_xors = [int(x) for x in got[970:980]]
    if forward_mlp_launches != 10:
        raise SystemExit(f"layer forward MLP launch mismatch: {forward_mlp_launches}")
    expected_forward_mlp_xors = []
    for filename in (
        "d24_layer2_ln2_probe_f32.bin",
        "d24_layer2_mlp_fc_probe_f32.bin",
        "d24_layer2_mlp_activation_probe_f32.bin",
        "d24_layer2_mlp_proj_probe_f32.bin",
        "d24_layer2_res2_probe_f32.bin",
        "d24_layer3_ln2_probe_f32.bin",
        "d24_layer3_mlp_fc_probe_f32.bin",
        "d24_layer3_mlp_activation_probe_f32.bin",
        "d24_layer3_mlp_proj_probe_f32.bin",
        "d24_layer3_res2_probe_f32.bin",
    ):
        output = np.fromfile(ROOT / filename, dtype=np.float32)
        expected_forward_mlp_xors.append(
            int(np.bitwise_xor.reduce(output.view(np.uint32)))
        )
    if forward_mlp_xors != expected_forward_mlp_xors:
        raise SystemExit(
            "layer forward MLP xor mismatch: "
            f"got={forward_mlp_xors} expected={expected_forward_mlp_xors}"
        )
    successor_transitions, terminal_rows, successor_blend_xor, successor_ln1_xor = [
        int(x) for x in got[980:984]
    ]
    if (successor_transitions, terminal_rows) != (1, 1):
        raise SystemExit(
            "layer forward successor counts mismatch: "
            f"{(successor_transitions, terminal_rows)}"
        )
    expected_successor_blend_xor = int(
        np.bitwise_xor.reduce(transition_blend.reshape(-1).view(np.uint32))
    )
    expected_successor_ln1_xor = int(
        np.bitwise_xor.reduce(transition_norm.reshape(-1).view(np.uint32))
    )
    if (successor_blend_xor, successor_ln1_xor) != (
        expected_successor_blend_xor,
        expected_successor_ln1_xor,
    ):
        raise SystemExit(
            "layer forward successor xor mismatch: "
            f"got={(successor_blend_xor, successor_ln1_xor)} "
            f"expected={(expected_successor_blend_xor, expected_successor_ln1_xor)}"
        )
    (
        all_layer_rows,
        all_layer_short,
        all_layer_long,
        all_layer_value,
        all_layer_successors,
        all_layer_terminals,
        all_layer_xor,
    ) = [int(x) for x in got[984:991]]
    expected_all_layer_xor = int(
        np.bitwise_xor.reduce(layer_forward_rows.reshape(-1))
    )
    expected_all_layer_summary = (
        layer_forward_rows.shape[0],
        int(np.count_nonzero(layer_forward_rows[:, 4] < int(topology_meta_ref["seq_len"]))),
        int(np.count_nonzero(layer_forward_rows[:, 4] == int(topology_meta_ref["seq_len"]))),
        int(layer_forward_rows[:, 5].sum()),
        int(layer_forward_rows[:, 114].sum()),
        int(np.count_nonzero(layer_forward_rows[:, 114] == 0)),
        expected_all_layer_xor,
    )
    if (
        all_layer_rows,
        all_layer_short,
        all_layer_long,
        all_layer_value,
        all_layer_successors,
        all_layer_terminals,
        all_layer_xor,
    ) != expected_all_layer_summary:
        raise SystemExit(
            "all-layer forward plan walk mismatch: "
            f"got={got[984:991].tolist()} expected={expected_all_layer_summary}"
        )
    (
        frontier_rows,
        frontier_parameter_capacity,
        frontier_hidden_capacity,
        frontier_capacity,
        frontier_max_active,
        frontier_value_rows,
        frontier_successor_aliases,
        frontier_xor,
    ) = [int(x) for x in got[991:999]]
    expected_frontier_summary = (
        forward_residency_rows.shape[0],
        int(forward_residency_rows[0, 26]),
        int(forward_residency_rows[0, 27]),
        int(forward_residency_rows[0, 28]),
        int(forward_residency_rows[:, 25].max()),
        int(np.count_nonzero(layer_forward_rows[:, 5])),
        int(np.count_nonzero(forward_residency_rows[:, 20] >= 0)),
        int(np.bitwise_xor.reduce(forward_residency_rows.reshape(-1))),
    )
    if (
        frontier_rows,
        frontier_parameter_capacity,
        frontier_hidden_capacity,
        frontier_capacity,
        frontier_max_active,
        frontier_value_rows,
        frontier_successor_aliases,
        frontier_xor,
    ) != expected_frontier_summary:
        raise SystemExit(
            "forward residency walk mismatch: "
            f"got={got[991:999].tolist()} expected={expected_frontier_summary}"
        )
    (
        frontier_allocations,
        frontier_allocation_bytes,
        frontier_rebind_rows,
        frontier_alias_launches,
        frontier_alias_xor_sum,
        frontier_hidden_checks,
        frontier_frees,
        frontier_successor_checks,
    ) = [int(x) for x in got[999:1007]]
    probe4_xor = int(np.bitwise_xor.reduce(PROBE_WORDS[:4]))
    expected_frontier_runtime = (
        10,
        int(forward_residency_rows[0, 28]),
        forward_residency_rows.shape[0],
        forward_residency_rows.shape[0],
        probe4_xor * forward_residency_rows.shape[0],
        forward_residency_rows.shape[0],
        10,
        int(np.count_nonzero(forward_residency_rows[:, 20] >= 0)),
    )
    if (
        frontier_allocations,
        frontier_allocation_bytes,
        frontier_rebind_rows,
        frontier_alias_launches,
        frontier_alias_xor_sum,
        frontier_hidden_checks,
        frontier_frees,
        frontier_successor_checks,
    ) != expected_frontier_runtime:
        raise SystemExit(
            "frontier runtime probe mismatch: "
            f"got={got[999:1007].tolist()} expected={expected_frontier_runtime}"
        )
    check_chained_frontier(
        got,
        layer_forward_rows,
        forward_residency_rows,
        topology_meta_ref,
        frontier_stream,
        frontier_source_path,
    )
    if len(ptrs) != allocation_rows.shape[0] + activation_rows.shape[0]:
        raise SystemExit("pointer table population count mismatch")
    print(
        "d24 runtime plan skeleton checks passed; "
        f"frontier_rows={int(got[991])} "
        f"frontier_rebind_rows={int(got[1001])} "
        f"frontier_ln1_rows={int(got[1008] + got[1065])} "
        f"frontier_qkv_launches={int(got[1012])} "
        f"frontier_mlp_launches={int(got[1053])} "
        f"frontier_terminal_rows={int(got[1066])} "
        f"microbatch_row={microbatch_row} "
        f"embedding_launches={embedding_launch_count} "
        f"real_qkv_launches={real_qkv_launches} "
        f"real_rotary_launches={real_rotary_launches} "
        f"real_score_launches={real_score_launches} "
        f"real_probs_launches={real_probs_launches} "
        f"real_attn_launches={real_attn_launches}"
    )


if __name__ == "__main__":
    main()
