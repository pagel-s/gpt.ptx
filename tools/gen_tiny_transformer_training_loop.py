from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_step import backward, forward


OUT_DIR = Path("tests/tiny_transformer_training_loop")
PARAM_NAMES = [
    "wte",
    "wpe",
    "ln1_w",
    "ln1_b",
    "qkv_w",
    "qkv_b",
    "proj_w",
    "proj_b",
    "ln2_w",
    "ln2_b",
    "fc_w",
    "fc_b",
    "mlp_w",
    "mlp_b",
]
STEPS = 3
VAL_STEPS = 1
SEQ_LEN = 4
VOCAB = 6
CHANNELS = 4
MID = 5
DEVICE_BATCH_SIZE = 2
WORLD_SIZE = 1
GRAD_ACCUM_STEPS = 2
HEADS = 2
HEAD_DIM = CHANNELS // HEADS
PARAM_SHAPES = {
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
PARAM_SLOT_BYTES = [16 + idx * 8 for idx in range(len(PARAM_NAMES))]
ACCUM_GRAD_SLOT_BYTES = [800 + idx * 8 for idx in range(len(PARAM_NAMES))]
SCRATCH_GRAD_SLOT_BYTES = [
    296,  # wte
    304,  # wpe
    520,  # ln1_w
    528,  # ln1_b
    496,  # qkv_w
    504,  # qkv_b
    408,  # proj_w
    416,  # proj_b
    376,  # ln2_w
    384,  # ln2_b
    352,  # fc_w
    360,  # fc_b
    320,  # mlp_w
    328,  # mlp_b
]
OPTIM_M_SLOT_BYTES = [544 + idx * 16 for idx in range(len(PARAM_NAMES))]
OPTIM_V_SLOT_BYTES = [552 + idx * 16 for idx in range(len(PARAM_NAMES))]
CHECKPOINT_STATES = ["param", "m", "v"]
CHECKPOINT_INDEX_FIELDS = [
    "tensor_id",
    "state_id",
    "topology_row",
    "param_offset",
    "checkpoint_offset",
    "count",
    "kind_id",
    "layer_idx",
    "optimizer_group_id",
    "dim0",
    "dim1",
]
DEVICE_SLOT_INDEX_FIELDS = [
    "param_slot",
    "accum_grad_slot",
    "scratch_grad_slot",
    "optim_m_slot",
    "optim_v_slot",
]
ALLOCATION_PLAN_FIELDS = [
    "tensor_id",
    "buffer_kind_id",
    "topology_row",
    "state_id",
    "device_slot",
    "param_offset",
    "checkpoint_offset",
    "count",
    "byte_count",
    "kind_id",
    "layer_idx",
    "optimizer_group_id",
    "dim0",
    "dim1",
]
BUFFER_KIND = {
    "param": 0,
    "accum_grad": 1,
    "scratch_grad": 2,
    "optim_m": 3,
    "optim_v": 4,
}
OPTIMIZER_SCHEDULE_FIELDS = [
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "bias_correction1",
    "bias_correction2",
]
RUNTIME_SCHEDULE_FIELDS = [
    "num_iterations",
    "eval_steps",
    "seq_len",
    "vocab_size",
    "model_dim",
    "mlp_dim",
    "device_batch_size",
    "world_size",
    "grad_accum_steps",
    "total_batch_size",
    "total_tokens",
    "eval_tokens",
    "train_offset",
    "train_stream_tokens",
    "val_offset",
    "val_stream_tokens",
    "loss_values",
    "val_loss_values",
    "checkpoint_values",
    "tokens_per_fwdbwd",
    "world_tokens_per_fwdbwd",
    "loss_bytes",
    "val_loss_bytes",
    "checkpoint_magic",
    "checkpoint_version",
    "checkpoint_tensor_count",
    "checkpoint_state_count",
    "checkpoint_index_rows",
    "checkpoint_bytes",
    "optimizer_schedule_rows",
    "optimizer_schedule_fields",
    "optimizer_schedule_bytes",
    "n_head",
    "head_dim",
    "qkv_dim",
    "attention_rows",
    "model_elements",
    "mlp_elements",
    "logit_elements",
    "attention_score_elements",
    "qkv_elements",
    "batch_attention_rows",
    "batch_model_elements",
    "batch_mlp_elements",
    "batch_logit_elements",
    "batch_attention_score_elements",
    "batch_qkv_elements",
]
LR = np.float32(0.005)
BETA1 = np.float32(0.9)
BETA2 = np.float32(0.999)
EPS = np.float32(1e-8)
WEIGHT_DECAY = np.float32(0.01)
OPTIMIZER_WARMUP_STEPS = 1
OPTIMIZER_WARMDOWN_ITERS = STEPS
LR_BATCH_SCALE = np.float32(1.0)
LR_WARMDOWN_FLOOR = np.float32(0.8)
WEIGHT_DECAY_SCALED = np.float32(WEIGHT_DECAY)
WEIGHT_DECAY_WARMDOWN_FLOOR = np.float32(0.5)
TRAIN_STREAM_TOKENS = STEPS * GRAD_ACCUM_STEPS * DEVICE_BATCH_SIZE * SEQ_LEN + 1
VAL_STREAM_TOKENS = VAL_STEPS * DEVICE_BATCH_SIZE * SEQ_LEN + 1
TRAIN_OFFSET = 0
VAL_OFFSET = TRAIN_STREAM_TOKENS


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(path)


def init_params():
    rng = np.random.default_rng(20260527)
    return {
        "wte": rng.normal(0.0, 0.22, size=(VOCAB, CHANNELS)).astype(np.float32),
        "wpe": rng.normal(0.0, 0.22, size=(SEQ_LEN, CHANNELS)).astype(np.float32),
        "ln1_w": rng.normal(1.0, 0.03, size=(CHANNELS,)).astype(np.float32),
        "ln1_b": rng.normal(0.0, 0.03, size=(CHANNELS,)).astype(np.float32),
        "qkv_w": rng.normal(0.0, 0.22, size=(CHANNELS, 3 * CHANNELS)).astype(np.float32),
        "qkv_b": rng.normal(0.0, 0.04, size=(3 * CHANNELS,)).astype(np.float32),
        "proj_w": rng.normal(0.0, 0.22, size=(CHANNELS, CHANNELS)).astype(np.float32),
        "proj_b": rng.normal(0.0, 0.04, size=(CHANNELS,)).astype(np.float32),
        "ln2_w": rng.normal(1.0, 0.03, size=(CHANNELS,)).astype(np.float32),
        "ln2_b": rng.normal(0.0, 0.03, size=(CHANNELS,)).astype(np.float32),
        "fc_w": rng.normal(0.0, 0.22, size=(CHANNELS, MID)).astype(np.float32),
        "fc_b": rng.normal(0.0, 0.04, size=(MID,)).astype(np.float32),
        "mlp_w": rng.normal(0.0, 0.22, size=(MID, CHANNELS)).astype(np.float32),
        "mlp_b": rng.normal(0.0, 0.04, size=(CHANNELS,)).astype(np.float32),
    }


def train_stream():
    return np.array(
        [((i * 3) + (i // 2) + 1) % VOCAB for i in range(TRAIN_STREAM_TOKENS)],
        dtype=np.int32,
    )


def val_stream():
    return np.array([2, 5, 1, 3, 4, 0, 2, 5, 3], dtype=np.int32)


def dataset_shard():
    return np.concatenate([train_stream(), val_stream()]).astype(np.int32)


def split_meta():
    return np.array(
        [
            STEPS,
            VAL_STEPS,
            SEQ_LEN,
            TRAIN_OFFSET,
            TRAIN_STREAM_TOKENS,
            VAL_OFFSET,
            VAL_STREAM_TOKENS,
        ],
        dtype=np.int32,
    )


def checkpoint_index():
    param_rows = []
    param_offset = 0
    for tensor_id, name in enumerate(PARAM_NAMES):
        shape = PARAM_SHAPES[name]
        count = int(np.prod(shape))
        dim0 = int(shape[0])
        dim1 = int(shape[1]) if len(shape) > 1 else 1
        param_rows.append((tensor_id, name, param_offset, count, dim0, dim1))
        param_offset += count

    rows = []
    param_values = param_offset
    for state_id, _ in enumerate(CHECKPOINT_STATES):
        state_base = state_id * param_values
        for topology_row, (tensor_id, _name, offset, count, dim0, dim1) in enumerate(param_rows):
            rows.append(
                [
                    tensor_id,
                    state_id,
                    topology_row,
                    offset,
                    state_base + offset,
                    count,
                    tensor_id,
                    -1,
                    0,
                    dim0,
                    dim1,
                ]
            )
    return np.array(rows, dtype=np.int64)


def device_slot_index():
    rows = []
    for tensor_idx in range(len(PARAM_NAMES)):
        rows.append(
            [
                PARAM_SLOT_BYTES[tensor_idx],
                ACCUM_GRAD_SLOT_BYTES[tensor_idx],
                SCRATCH_GRAD_SLOT_BYTES[tensor_idx],
                OPTIM_M_SLOT_BYTES[tensor_idx],
                OPTIM_V_SLOT_BYTES[tensor_idx],
            ]
        )
    return np.array(rows, dtype=np.int64)


def allocation_plan():
    cp_index = checkpoint_index()
    device_slots = device_slot_index()
    tensor_count = len(PARAM_NAMES)
    rows = []
    for tensor_id in range(tensor_count):
        param_row = cp_index[tensor_id]
        _, _, topology_row, param_offset, _, count, kind_id, layer_idx, optimizer_group_id, dim0, dim1 = param_row
        for buffer_kind_id, device_slot in enumerate(device_slots[tensor_id].tolist()):
            if buffer_kind_id == BUFFER_KIND["param"]:
                state_id = 0
                checkpoint_offset = int(cp_index[tensor_id, 4])
            elif buffer_kind_id == BUFFER_KIND["optim_m"]:
                state_id = 1
                checkpoint_offset = int(cp_index[tensor_count + tensor_id, 4])
            elif buffer_kind_id == BUFFER_KIND["optim_v"]:
                state_id = 2
                checkpoint_offset = int(cp_index[2 * tensor_count + tensor_id, 4])
            else:
                state_id = -1
                checkpoint_offset = -1
            rows.append(
                [
                    tensor_id,
                    buffer_kind_id,
                    int(topology_row),
                    state_id,
                    int(device_slot),
                    int(param_offset),
                    checkpoint_offset,
                    int(count),
                    int(count) * 4,
                    int(kind_id),
                    int(layer_idx),
                    int(optimizer_group_id),
                    int(dim0),
                    int(dim1),
                ]
            )
    return np.array(rows, dtype=np.int64)


def checkpoint_meta():
    index = checkpoint_index()
    return np.array(
        [
            0x4D475043,  # MGPC
            1,
            len(PARAM_NAMES),
            len(CHECKPOINT_STATES),
            index.shape[0],
            int(index[:, 5].sum()),
        ],
        dtype=np.int32,
    )


def runtime_schedule():
    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * SEQ_LEN
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * WORLD_SIZE
    total_batch_size = world_tokens_per_fwdbwd * GRAD_ACCUM_STEPS
    total_tokens = STEPS * total_batch_size
    eval_tokens = VAL_STEPS * DEVICE_BATCH_SIZE * SEQ_LEN
    cp_meta = checkpoint_meta()
    checkpoint_values = int(cp_meta[5])
    optimizer_schedule_rows = STEPS
    optimizer_schedule_fields = len(OPTIMIZER_SCHEDULE_FIELDS)
    qkv_dim = 3 * CHANNELS
    attention_rows = HEADS * SEQ_LEN
    batch_attention_rows = DEVICE_BATCH_SIZE * attention_rows
    batch_rows = tokens_per_fwdbwd
    values = {
        "num_iterations": STEPS,
        "eval_steps": VAL_STEPS,
        "seq_len": SEQ_LEN,
        "vocab_size": VOCAB,
        "model_dim": CHANNELS,
        "mlp_dim": MID,
        "device_batch_size": DEVICE_BATCH_SIZE,
        "world_size": WORLD_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "total_batch_size": total_batch_size,
        "total_tokens": total_tokens,
        "eval_tokens": eval_tokens,
        "train_offset": TRAIN_OFFSET,
        "train_stream_tokens": TRAIN_STREAM_TOKENS,
        "val_offset": VAL_OFFSET,
        "val_stream_tokens": VAL_STREAM_TOKENS,
        "loss_values": STEPS,
        "val_loss_values": VAL_STEPS,
        "checkpoint_values": checkpoint_values,
        "tokens_per_fwdbwd": tokens_per_fwdbwd,
        "world_tokens_per_fwdbwd": world_tokens_per_fwdbwd,
        "loss_bytes": STEPS * np.dtype(np.float32).itemsize,
        "val_loss_bytes": VAL_STEPS * np.dtype(np.float32).itemsize,
        "checkpoint_magic": int(cp_meta[0]),
        "checkpoint_version": int(cp_meta[1]),
        "checkpoint_tensor_count": int(cp_meta[2]),
        "checkpoint_state_count": int(cp_meta[3]),
        "checkpoint_index_rows": int(cp_meta[4]),
        "checkpoint_bytes": checkpoint_values * np.dtype(np.float32).itemsize,
        "optimizer_schedule_rows": optimizer_schedule_rows,
        "optimizer_schedule_fields": optimizer_schedule_fields,
        "optimizer_schedule_bytes": optimizer_schedule_rows * optimizer_schedule_fields * np.dtype(np.float32).itemsize,
        "n_head": HEADS,
        "head_dim": HEAD_DIM,
        "qkv_dim": qkv_dim,
        "attention_rows": attention_rows,
        "model_elements": SEQ_LEN * CHANNELS,
        "mlp_elements": SEQ_LEN * MID,
        "logit_elements": SEQ_LEN * VOCAB,
        "attention_score_elements": HEADS * SEQ_LEN * SEQ_LEN,
        "qkv_elements": SEQ_LEN * qkv_dim,
        "batch_attention_rows": batch_attention_rows,
        "batch_model_elements": batch_rows * CHANNELS,
        "batch_mlp_elements": batch_rows * MID,
        "batch_logit_elements": batch_rows * VOCAB,
        "batch_attention_score_elements": batch_attention_rows * SEQ_LEN,
        "batch_qkv_elements": batch_rows * qkv_dim,
    }
    return np.array([values[name] for name in RUNTIME_SCHEDULE_FIELDS], dtype=np.int64)


def write_runtime_schedule_fields(schedule):
    lines = ["# i64"]
    for name, value in zip(RUNTIME_SCHEDULE_FIELDS, schedule.tolist()):
        lines.append(f"{name}={value}")
    lines.append("")
    (OUT_DIR / "runtime_schedule_fields.txt").write_text("\n".join(lines), encoding="utf-8")


def optimizer_schedule_config():
    return {
        "warmup_steps": OPTIMIZER_WARMUP_STEPS,
        "warmdown_iters": OPTIMIZER_WARMDOWN_ITERS,
        "lr": LR,
        "lr_batch_scale": LR_BATCH_SCALE,
        "lr_warmdown_floor": LR_WARMDOWN_FLOOR,
        "weight_decay_scaled": WEIGHT_DECAY_SCALED,
        "weight_decay_warmdown_floor": WEIGHT_DECAY_WARMDOWN_FLOOR,
    }


def linear_warmup_multiplier(step_number, warmup_steps):
    if warmup_steps <= 0:
        return np.float32(1.0)
    return np.float32(min(1.0, step_number / warmup_steps))


def linear_warmdown_multiplier(step_idx, warmdown_iters, floor):
    if warmdown_iters <= 1:
        return np.float32(1.0)
    progress = np.float32(step_idx / (warmdown_iters - 1))
    return np.float32(1.0) - np.float32(1.0 - floor) * progress


def optimizer_lr_for_step(step_idx):
    step_number = step_idx + 1
    warmup = linear_warmup_multiplier(step_number, OPTIMIZER_WARMUP_STEPS)
    warmdown = linear_warmdown_multiplier(
        step_idx,
        OPTIMIZER_WARMDOWN_ITERS,
        LR_WARMDOWN_FLOOR,
    )
    return np.float32(LR * LR_BATCH_SCALE * warmup * warmdown)


def optimizer_weight_decay_for_step(step_idx):
    warmdown = linear_warmdown_multiplier(
        step_idx,
        OPTIMIZER_WARMDOWN_ITERS,
        WEIGHT_DECAY_WARMDOWN_FLOOR,
    )
    return np.float32(WEIGHT_DECAY_SCALED * warmdown)


def optimizer_schedule():
    rows = []
    for step_idx in range(STEPS):
        adam_step = step_idx + 1
        rows.append(
            [
                optimizer_lr_for_step(step_idx),
                BETA1,
                BETA2,
                EPS,
                optimizer_weight_decay_for_step(step_idx),
                np.float32(1.0) - np.float32(BETA1 ** adam_step),
                np.float32(1.0) - np.float32(BETA2 ** adam_step),
            ]
        )
    return np.array(rows, dtype=np.float32)


def write_optimizer_schedule_fields(schedule):
    lines = ["# config"]
    for name, value in optimizer_schedule_config().items():
        lines.append(f"{name}={value}")
    lines.append("")
    lines.append("# f32 rows: one row per optimizer step")
    for step_idx, row in enumerate(schedule, start=1):
        values = ", ".join(
            f"{name}={value:.9g}" for name, value in zip(OPTIMIZER_SCHEDULE_FIELDS, row.tolist())
        )
        lines.append(f"step_{step_idx}: {values}")
    lines.append("")
    (OUT_DIR / "optimizer_schedule_fields.txt").write_text("\n".join(lines), encoding="utf-8")


def write_checkpoint_index_fields(index):
    lines = ["# rows: " + ",".join(CHECKPOINT_INDEX_FIELDS)]
    for row_idx, row in enumerate(index):
        lines.append(f"{row_idx}: " + ",".join(str(value) for value in row.tolist()))
    lines.append("")
    (OUT_DIR / "checkpoint_index_fields.txt").write_text("\n".join(lines), encoding="utf-8")


def write_device_slot_index_fields(index):
    lines = ["# rows: " + ",".join(DEVICE_SLOT_INDEX_FIELDS)]
    for row_idx, row in enumerate(index):
        lines.append(f"{row_idx}: " + ",".join(str(value) for value in row.tolist()))
    lines.append("")
    (OUT_DIR / "device_slot_index_fields.txt").write_text("\n".join(lines), encoding="utf-8")


def write_allocation_plan_fields(plan):
    lines = ["# rows: " + ",".join(ALLOCATION_PLAN_FIELDS)]
    for row_idx, row in enumerate(plan):
        lines.append(f"{row_idx}: " + ",".join(str(value) for value in row.tolist()))
    lines.append("")
    (OUT_DIR / "allocation_plan_fields.txt").write_text("\n".join(lines), encoding="utf-8")


def pack_checkpoint(final_params, final_m, final_v):
    groups = [final_params, final_m, final_v]
    chunks = []
    for group in groups:
        for name in PARAM_NAMES:
            chunks.append(group[name].astype(np.float32).reshape(-1))
    return np.concatenate(chunks).astype(np.float32)


def pack_param_group(group):
    return np.concatenate([group[name].astype(np.float32).reshape(-1) for name in PARAM_NAMES]).astype(np.float32)


def unpack_checkpoint(values):
    flat = values.astype(np.float32).reshape(-1)
    expected = int(checkpoint_meta()[5])
    if flat.shape != (expected,):
        raise ValueError(f"checkpoint length mismatch: expected {expected}, got {flat.shape[0]}")

    groups = [{}, {}, {}]
    index = checkpoint_index()
    for row in index:
        tensor_id, state_id, _, _, checkpoint_offset, count, _, _, _, _, _ = row
        name = PARAM_NAMES[int(tensor_id)]
        state = int(state_id)
        start = int(checkpoint_offset)
        end = start + int(count)
        groups[state][name] = flat[start:end].reshape(PARAM_SHAPES[name]).copy()
    return tuple(groups)


def flat_shard():
    dataset = dataset_shard()
    return dataset[TRAIN_OFFSET : TRAIN_OFFSET + TRAIN_STREAM_TOKENS].copy()


def val_shard():
    dataset = dataset_shard()
    return dataset[VAL_OFFSET : VAL_OFFSET + VAL_STREAM_TOKENS].copy()


def batch_from_shard(shard, step):
    offset = step * SEQ_LEN
    tokens = shard[offset : offset + SEQ_LEN]
    targets = shard[offset + 1 : offset + SEQ_LEN + 1]
    return tokens.astype(np.int32), targets.astype(np.int32)


def adamw_step(param, grad, m, v, schedule_row):
    lr, beta1, beta2, eps, weight_decay, bias_correction1, bias_correction2 = schedule_row

    m_new = beta1 * m + (np.float32(1.0) - beta1) * grad
    v_new = beta2 * v + (np.float32(1.0) - beta2) * grad * grad
    m_hat = m_new / bias_correction1
    v_hat = v_new / bias_correction2
    update = m_hat / (np.sqrt(v_hat).astype(np.float32) + eps)
    param_new = param - lr * (update + weight_decay * param)
    return param_new.astype(np.float32), m_new.astype(np.float32), v_new.astype(np.float32)


def run_loop(initial_params, shard):
    params = {name: value.copy() for name, value in initial_params.items()}
    moments = {name: np.zeros_like(value) for name, value in params.items()}
    velocities = {name: np.zeros_like(value) for name, value in params.items()}
    tokens_flat = []
    targets_flat = []
    losses = []
    opt_schedule = optimizer_schedule()

    for step in range(STEPS):
        accum_grads = {name: np.zeros_like(value) for name, value in params.items()}
        first_tokens = None
        first_targets = None
        first_before_loss = None

        divisor = np.float32(GRAD_ACCUM_STEPS * DEVICE_BATCH_SIZE)
        for accum_idx in range(GRAD_ACCUM_STEPS):
            for batch_idx in range(DEVICE_BATCH_SIZE):
                micro_step = (
                    step * GRAD_ACCUM_STEPS * DEVICE_BATCH_SIZE
                    + accum_idx * DEVICE_BATCH_SIZE
                    + batch_idx
                )
                tokens, targets = batch_from_shard(shard, micro_step)
                if accum_idx == 0 and batch_idx == 0:
                    first_tokens = tokens
                    first_targets = targets

                before_loss, cache = forward(params, tokens, targets)
                if accum_idx == 0 and batch_idx == 0:
                    first_before_loss = before_loss
                grads = backward(params, tokens, targets, cache)

                for name in PARAM_NAMES:
                    accum_grads[name] = (
                        accum_grads[name] + grads[name] / divisor
                    ).astype(np.float32)

        tokens_flat.append(first_tokens)
        targets_flat.append(first_targets)

        for name in PARAM_NAMES:
            params[name], moments[name], velocities[name] = adamw_step(
                params[name],
                accum_grads[name],
                moments[name],
                velocities[name],
                opt_schedule[step],
            )

        after_loss, _ = forward(params, first_tokens, first_targets)
        losses.append([first_before_loss, after_loss])

    return (
        params,
        moments,
        velocities,
        np.concatenate(tokens_flat).astype(np.int32),
        np.concatenate(targets_flat).astype(np.int32),
        np.array(losses, dtype=np.float32),
    )


def run_validation(params, shard):
    losses = []
    tokens_flat = []
    targets_flat = []

    for step in range(VAL_STEPS):
        batch_losses = []
        for batch_idx in range(DEVICE_BATCH_SIZE):
            micro_step = step * DEVICE_BATCH_SIZE + batch_idx
            tokens, targets = batch_from_shard(shard, micro_step)
            tokens_flat.append(tokens)
            targets_flat.append(targets)
            loss, _ = forward(params, tokens, targets)
            batch_losses.append(loss)
        losses.append(np.array(batch_losses, dtype=np.float32).mean())

    losses = np.array(losses, dtype=np.float32)
    bpb = (losses / np.float32(np.log(2.0))).astype(np.float32)
    return (
        np.concatenate(tokens_flat).astype(np.int32),
        np.concatenate(targets_flat).astype(np.int32),
        losses,
        bpb,
    )


def main():
    params = init_params()
    shard = flat_shard()
    validation_shard = val_shard()
    dataset = dataset_shard()
    meta = split_meta()
    needed = TRAIN_STREAM_TOKENS
    if shard.shape[0] != needed:
        raise SystemExit(f"shard length must be {needed}, got {shard.shape[0]}")
    val_needed = VAL_STREAM_TOKENS
    if validation_shard.shape[0] != val_needed:
        raise SystemExit(
            f"validation shard length must be {val_needed}, got {validation_shard.shape[0]}"
        )
    if dataset.shape[0] != TRAIN_STREAM_TOKENS + VAL_STREAM_TOKENS:
        raise SystemExit(f"dataset length mismatch: got {dataset.shape[0]}")

    final_params, final_m, final_v, tokens, targets, losses = run_loop(params, shard)
    val_tokens, val_targets, val_losses, val_bpb = run_validation(
        final_params, validation_shard
    )
    checkpoint = pack_checkpoint(final_params, final_m, final_v)
    cp_index = checkpoint_index()
    device_slots = device_slot_index()
    allocation_rows = allocation_plan()
    cp_meta = checkpoint_meta()
    schedule = runtime_schedule()
    opt_schedule = optimizer_schedule()

    save(
        OUT_DIR / "meta_i32.bin",
        np.array([STEPS, SEQ_LEN, VOCAB, CHANNELS, MID], dtype=np.int32),
    )
    save(
        OUT_DIR / "val_meta_i32.bin",
        np.array([VAL_STEPS, DEVICE_BATCH_SIZE, SEQ_LEN], dtype=np.int32),
    )
    save(OUT_DIR / "dataset_i32.bin", dataset)
    save(OUT_DIR / "split_meta_i32.bin", meta)
    save(OUT_DIR / "shard_i32.bin", shard)
    save(OUT_DIR / "val_shard_i32.bin", validation_shard)
    save(OUT_DIR / "tokens_ref.bin", tokens)
    save(OUT_DIR / "targets_ref.bin", targets)
    save(OUT_DIR / "loss_ref.bin", losses)
    save(OUT_DIR / "val_tokens_ref.bin", val_tokens)
    save(OUT_DIR / "val_targets_ref.bin", val_targets)
    save(OUT_DIR / "val_loss_ref.bin", val_losses)
    save(OUT_DIR / "val_bpb_ref.bin", val_bpb)
    save(OUT_DIR / "val_loss_mean_ref.bin", np.array([val_losses.mean()], dtype=np.float32))
    save(OUT_DIR / "val_bpb_mean_ref.bin", np.array([val_bpb.mean()], dtype=np.float32))
    save(OUT_DIR / "checkpoint_meta_i32.bin", cp_meta)
    save(OUT_DIR / "checkpoint_index_i64.bin", cp_index)
    save(OUT_DIR / "device_slot_index_i64.bin", device_slots)
    save(OUT_DIR / "allocation_plan_i64.bin", allocation_rows)
    save(OUT_DIR / "initial_params_f32.bin", pack_param_group(params))
    save(OUT_DIR / "zero_params_f32.bin", np.zeros(int(cp_meta[5] // len(CHECKPOINT_STATES)), dtype=np.float32))
    save(OUT_DIR / "checkpoint_final_ref.bin", checkpoint)
    save(OUT_DIR / "runtime_schedule_i64.bin", schedule)
    save(OUT_DIR / "optimizer_schedule_f32.bin", opt_schedule)
    write_runtime_schedule_fields(schedule)
    write_optimizer_schedule_fields(opt_schedule)
    write_checkpoint_index_fields(cp_index)
    write_device_slot_index_fields(device_slots)
    write_allocation_plan_fields(allocation_rows)

    for name in PARAM_NAMES:
        zeros = np.zeros_like(params[name])
        save(OUT_DIR / f"{name}.bin", params[name])
        save(OUT_DIR / f"{name}_m.bin", zeros)
        save(OUT_DIR / f"{name}_v.bin", zeros)
        save(OUT_DIR / f"{name}_final_ref.bin", final_params[name])
        save(OUT_DIR / f"{name}_m_final_ref.bin", final_m[name])
        save(OUT_DIR / f"{name}_v_final_ref.bin", final_v[name])
    save(OUT_DIR / "wte_grad_init.bin", np.zeros_like(params["wte"]))
    save(OUT_DIR / "wpe_grad_init.bin", np.zeros_like(params["wpe"]))

    before = ", ".join(f"{loss[0]:.6f}" for loss in losses)
    after = ", ".join(f"{loss[1]:.6f}" for loss in losses)
    print(
        "Tiny transformer training-loop vectors generated. "
        f"before=[{before}] after=[{after}] val_bpb={val_bpb.mean():.6f}"
    )


if __name__ == "__main__":
    main()
