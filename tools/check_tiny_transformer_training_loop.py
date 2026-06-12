from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import (
    ALLOCATION_PLAN_FIELDS,
    BUFFER_KIND,
    CHANNELS,
    CHECKPOINT_INDEX_FIELDS,
    CHECKPOINT_STATES,
    DEVICE_BATCH_SIZE,
    DEVICE_SLOT_INDEX_FIELDS,
    MID,
    PARAM_NAMES,
    RUNTIME_SCHEDULE_FIELDS,
    SEQ_LEN,
    STEPS,
    VAL_STEPS,
    VOCAB,
    allocation_plan,
    checkpoint_index,
    checkpoint_meta,
    dataset_shard,
    device_slot_index,
    flat_shard,
    init_params,
    optimizer_schedule,
    pack_param_group,
    pack_checkpoint,
    run_loop,
    run_validation,
    runtime_schedule,
    split_meta,
    val_shard,
)


ROOT = Path("tests/tiny_transformer_training_loop")
THRESHOLD = 1e-6
SHAPES = {
    "wte": (VOCAB, CHANNELS),
    "wpe": (SEQ_LEN, CHANNELS),
    "ln1_w": (CHANNELS,),
    "ln1_b": (CHANNELS,),
    "qkv_w": (CHANNELS, 3 * CHANNELS),
    "qkv_b": (3 * CHANNELS,),
    "proj_w": (CHANNELS, CHANNELS),
    "proj_b": (CHANNELS,),
    "ln2_w": (CHANNELS,),
    "ln2_b": (CHANNELS,),
    "fc_w": (CHANNELS, MID),
    "fc_b": (MID,),
    "mlp_w": (MID, CHANNELS),
    "mlp_b": (CHANNELS,),
}


def read_f32(name, shape=None):
    values = np.fromfile(ROOT / name, dtype=np.float32)
    if shape is None:
        return values
    return values.reshape(shape)


def read_i32(name):
    return np.fromfile(ROOT / name, dtype=np.int32)


def read_i64(name):
    return np.fromfile(ROOT / name, dtype=np.int64)


def check_array(name, ref, got):
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    meta = read_i32("meta_i32.bin")
    expected_meta = np.array([STEPS, SEQ_LEN, VOCAB, CHANNELS, MID], dtype=np.int32)
    if not np.array_equal(meta, expected_meta):
        raise SystemExit(f"meta mismatch ref={expected_meta.tolist()} got={meta.tolist()}")

    shard = read_i32("shard_i32.bin")
    if not np.array_equal(shard, flat_shard()):
        raise SystemExit("shard_i32.bin does not match deterministic shard")

    dataset = read_i32("dataset_i32.bin")
    if not np.array_equal(dataset, dataset_shard()):
        raise SystemExit("dataset_i32.bin does not match deterministic split dataset")

    split = read_i32("split_meta_i32.bin")
    if not np.array_equal(split, split_meta()):
        raise SystemExit(
            f"split_meta_i32.bin mismatch ref={split_meta().tolist()} got={split.tolist()}"
        )

    schedule = read_i64("runtime_schedule_i64.bin")
    expected_schedule = runtime_schedule()
    if not np.array_equal(schedule, expected_schedule):
        raise SystemExit(
            "runtime_schedule_i64.bin mismatch "
            f"ref={expected_schedule.tolist()} got={schedule.tolist()}"
        )
    schedule_values = dict(zip(RUNTIME_SCHEDULE_FIELDS, schedule.tolist()))

    opt_schedule = read_f32("optimizer_schedule_f32.bin")
    expected_opt_schedule = optimizer_schedule().reshape(-1)
    if not np.array_equal(opt_schedule, expected_opt_schedule):
        raise SystemExit(
            "optimizer_schedule_f32.bin mismatch "
            f"ref={expected_opt_schedule.tolist()} got={opt_schedule.tolist()}"
        )
    if schedule_values["optimizer_schedule_bytes"] != (ROOT / "optimizer_schedule_f32.bin").stat().st_size:
        raise SystemExit("optimizer_schedule_f32.bin byte size does not match runtime schedule")

    cp_meta = read_i32("checkpoint_meta_i32.bin")
    if not np.array_equal(cp_meta, checkpoint_meta()):
        raise SystemExit(
            f"checkpoint_meta_i32.bin mismatch ref={checkpoint_meta().tolist()} got={cp_meta.tolist()}"
        )
    if schedule_values["checkpoint_magic"] != int(cp_meta[0]):
        raise SystemExit("checkpoint magic mismatch in runtime schedule")
    if schedule_values["checkpoint_version"] != int(cp_meta[1]):
        raise SystemExit("checkpoint version mismatch in runtime schedule")
    if schedule_values["checkpoint_tensor_count"] != int(cp_meta[2]):
        raise SystemExit("checkpoint tensor count mismatch in runtime schedule")
    if schedule_values["checkpoint_state_count"] != int(cp_meta[3]):
        raise SystemExit("checkpoint state count mismatch in runtime schedule")
    if schedule_values["checkpoint_index_rows"] != int(cp_meta[4]):
        raise SystemExit("checkpoint index row count mismatch in runtime schedule")
    if schedule_values["checkpoint_values"] != int(cp_meta[5]):
        raise SystemExit("checkpoint value count mismatch in runtime schedule")
    if schedule_values["checkpoint_bytes"] != (ROOT / "checkpoint_final_ref.bin").stat().st_size:
        raise SystemExit("checkpoint_final_ref.bin byte size does not match runtime schedule")
    cp_index = read_i64("checkpoint_index_i64.bin").reshape(-1, len(CHECKPOINT_INDEX_FIELDS))
    if not np.array_equal(cp_index, checkpoint_index()):
        raise SystemExit("checkpoint_index_i64.bin mismatch")
    if cp_index.shape != (schedule_values["checkpoint_index_rows"], len(CHECKPOINT_INDEX_FIELDS)):
        raise SystemExit("checkpoint index shape does not match runtime schedule")
    expected_tensor_ids = np.tile(np.arange(len(PARAM_NAMES), dtype=np.int64), len(CHECKPOINT_STATES))
    expected_state_ids = np.repeat(np.arange(len(CHECKPOINT_STATES), dtype=np.int64), len(PARAM_NAMES))
    if not np.array_equal(cp_index[:, 0], expected_tensor_ids):
        raise SystemExit("checkpoint tensor-id order mismatch")
    if not np.array_equal(cp_index[:, 1], expected_state_ids):
        raise SystemExit("checkpoint state-id order mismatch")
    if not np.array_equal(cp_index[:, 2], expected_tensor_ids):
        raise SystemExit("checkpoint topology-row order mismatch")
    counts = cp_index[:, 5]
    if np.any(counts <= 0):
        raise SystemExit("checkpoint index contains a non-positive count")
    param_counts = counts[: len(PARAM_NAMES)]
    expected_param_offsets = np.concatenate(
        [np.array([0], dtype=np.int64), np.cumsum(param_counts, dtype=np.int64)[:-1]]
    )
    param_values = int(param_counts.sum())
    for state_id in range(len(CHECKPOINT_STATES)):
        start = state_id * len(PARAM_NAMES)
        end = start + len(PARAM_NAMES)
        state_rows = cp_index[start:end]
        if not np.array_equal(state_rows[:, 3], expected_param_offsets):
            raise SystemExit(f"checkpoint param offsets are not contiguous for state {state_id}")
        if not np.array_equal(state_rows[:, 4], expected_param_offsets + state_id * param_values):
            raise SystemExit(f"checkpoint offsets are not contiguous for state {state_id}")
    expected_offsets = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)[:-1]])
    if not np.array_equal(cp_index[:, 4], expected_offsets):
        raise SystemExit("checkpoint offsets are not contiguous")
    if int(counts.sum()) != schedule_values["checkpoint_values"]:
        raise SystemExit("checkpoint value count does not match runtime schedule")
    param_values = int(param_counts.sum())
    if schedule_values["checkpoint_values"] != param_values * len(CHECKPOINT_STATES):
        raise SystemExit("checkpoint value count does not match parameter/state product")

    device_slots = read_i64("device_slot_index_i64.bin").reshape(-1, len(DEVICE_SLOT_INDEX_FIELDS))
    expected_device_slots = device_slot_index()
    if not np.array_equal(device_slots, expected_device_slots):
        raise SystemExit(
            "device_slot_index_i64.bin mismatch "
            f"ref={expected_device_slots.tolist()} got={device_slots.tolist()}"
        )
    if device_slots.shape[0] != schedule_values["checkpoint_tensor_count"]:
        raise SystemExit("device slot index row count does not match runtime schedule")
    if np.any(device_slots % 8 != 0):
        raise SystemExit("device slot index contains a non-pointer-aligned slot")

    allocation_rows = read_i64("allocation_plan_i64.bin").reshape(-1, len(ALLOCATION_PLAN_FIELDS))
    expected_allocation_rows = allocation_plan()
    if not np.array_equal(allocation_rows, expected_allocation_rows):
        raise SystemExit(
            "allocation_plan_i64.bin mismatch "
            f"ref={expected_allocation_rows.tolist()} got={allocation_rows.tolist()}"
        )
    if allocation_rows.shape != (len(PARAM_NAMES) * len(DEVICE_SLOT_INDEX_FIELDS), len(ALLOCATION_PLAN_FIELDS)):
        raise SystemExit("allocation plan shape mismatch")
    if np.any(allocation_rows[:, 4] % 8 != 0):
        raise SystemExit("allocation plan contains a non-pointer-aligned slot")
    if np.unique(allocation_rows[:, 4]).shape[0] != allocation_rows.shape[0]:
        raise SystemExit("allocation plan contains duplicate device slots")
    if np.any(allocation_rows[:, 7] <= 0):
        raise SystemExit("allocation plan contains a non-positive count")
    if not np.array_equal(allocation_rows[:, 8], allocation_rows[:, 7] * 4):
        raise SystemExit("allocation plan byte counts do not match f32 counts")
    expected_buffer_kinds = np.tile(
        np.arange(len(DEVICE_SLOT_INDEX_FIELDS), dtype=np.int64),
        len(PARAM_NAMES),
    )
    if not np.array_equal(allocation_rows[:, 1], expected_buffer_kinds):
        raise SystemExit("allocation plan buffer-kind order mismatch")
    if not np.array_equal(allocation_rows[:, 4], device_slots.reshape(-1)):
        raise SystemExit("allocation plan device slots do not match device_slot_index_i64.bin")
    param_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["param"]]
    m_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["optim_m"]]
    v_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["optim_v"]]
    if not np.array_equal(param_allocation_rows[:, 6], cp_index[: len(PARAM_NAMES), 4]):
        raise SystemExit("allocation plan parameter checkpoint offsets mismatch")
    if not np.array_equal(m_allocation_rows[:, 6], cp_index[len(PARAM_NAMES) : 2 * len(PARAM_NAMES), 4]):
        raise SystemExit("allocation plan first-moment checkpoint offsets mismatch")
    if not np.array_equal(v_allocation_rows[:, 6], cp_index[2 * len(PARAM_NAMES) :, 4]):
        raise SystemExit("allocation plan second-moment checkpoint offsets mismatch")
    grad_allocation_rows = allocation_rows[
        (allocation_rows[:, 1] == BUFFER_KIND["accum_grad"])
        | (allocation_rows[:, 1] == BUFFER_KIND["scratch_grad"])
    ]
    if np.any(grad_allocation_rows[:, 3] != -1):
        raise SystemExit("gradient allocation rows should not carry checkpoint state")
    if np.any(grad_allocation_rows[:, 6] != -1):
        raise SystemExit("gradient allocation rows should not carry checkpoint offsets")

    initial_params = read_f32("initial_params_f32.bin")
    expected_initial_params = pack_param_group(init_params())
    check_array("initial_params", expected_initial_params, initial_params)
    if initial_params.nbytes != param_values * np.dtype(np.float32).itemsize:
        raise SystemExit("initial_params_f32.bin byte size does not match checkpoint param values")

    zero_params = read_f32("zero_params_f32.bin")
    check_array("zero_params", np.zeros(param_values, dtype=np.float32), zero_params)

    val_meta = read_i32("val_meta_i32.bin")
    expected_val_meta = np.array([VAL_STEPS, DEVICE_BATCH_SIZE, SEQ_LEN], dtype=np.int32)
    if not np.array_equal(val_meta, expected_val_meta):
        raise SystemExit(
            f"val meta mismatch ref={expected_val_meta.tolist()} got={val_meta.tolist()}"
        )

    validation_shard = read_i32("val_shard_i32.bin")
    if not np.array_equal(validation_shard, val_shard()):
        raise SystemExit("val_shard_i32.bin does not match deterministic validation shard")

    final_params, final_m, final_v, tokens, targets, losses = run_loop(init_params(), shard)
    val_tokens, val_targets, val_losses, val_bpb = run_validation(
        final_params, validation_shard
    )

    if not np.array_equal(read_i32("tokens_ref.bin"), tokens):
        raise SystemExit("tokens_ref.bin mismatch")
    if not np.array_equal(read_i32("targets_ref.bin"), targets):
        raise SystemExit("targets_ref.bin mismatch")
    if not np.array_equal(read_i32("val_tokens_ref.bin"), val_tokens):
        raise SystemExit("val_tokens_ref.bin mismatch")
    if not np.array_equal(read_i32("val_targets_ref.bin"), val_targets):
        raise SystemExit("val_targets_ref.bin mismatch")

    check_array("loss_ref", losses.reshape(-1), read_f32("loss_ref.bin"))
    check_array("val_loss_ref", val_losses, read_f32("val_loss_ref.bin"))
    check_array("val_bpb_ref", val_bpb, read_f32("val_bpb_ref.bin"))
    check_array(
        "val_loss_mean_ref",
        np.array([val_losses.mean()], dtype=np.float32),
        read_f32("val_loss_mean_ref.bin"),
    )
    check_array(
        "val_bpb_mean_ref",
        np.array([val_bpb.mean()], dtype=np.float32),
        read_f32("val_bpb_mean_ref.bin"),
    )
    check_array(
        "checkpoint_final_ref",
        pack_checkpoint(final_params, final_m, final_v),
        read_f32("checkpoint_final_ref.bin"),
    )
    for step, (before, after) in enumerate(losses, start=1):
        status = "PASS" if after < before else "FAIL"
        print(f"step_{step}_loss_decrease: {status} before={before:.6f} after={after:.6f}")
        if status != "PASS":
            raise SystemExit(1)

    for name in PARAM_NAMES:
        shape = SHAPES[name]
        check_array(f"{name}_final", final_params[name], read_f32(f"{name}_final_ref.bin", shape))
        check_array(f"{name}_m_final", final_m[name], read_f32(f"{name}_m_final_ref.bin", shape))
        check_array(f"{name}_v_final", final_v[name], read_f32(f"{name}_v_final_ref.bin", shape))


if __name__ == "__main__":
    main()
