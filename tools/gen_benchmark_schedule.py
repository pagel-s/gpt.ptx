import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/benchmark_schedule")
B_REF = 2**19
CORE_THRESHOLD = 0.256525
VE_GATE_CHANNELS = 12
SMEAR_GATE_CHANNELS = 24
CHECKPOINT_STATES = 3

TOPOLOGY_META_FIELDS = [
    "depth",
    "model_dim",
    "n_head",
    "n_kv_head",
    "head_dim",
    "seq_len",
    "vocab_size",
    "padded_vocab_size",
    "value_embed_layers",
    "tensor_count",
    "checkpoint_state_count",
    "checkpoint_index_rows",
    "param_values",
    "checkpoint_values",
    "optimizer_group_count",
    "wte_params",
    "value_embed_params",
    "lm_head_params",
    "transformer_matrix_params",
    "scalar_params",
    "total_params",
    "scaling_params",
]

TOPOLOGY_ROW_FIELDS = [
    "tensor_id",
    "kind_id",
    "layer_idx",
    "optimizer_group_id",
    "offset",
    "count",
    "dim0",
    "dim1",
]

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

LAYER_PARAM_INDEX_FIELDS = [
    "layer_idx",
    "attention_window",
    "has_value_embed",
    "q_topology_row",
    "k_topology_row",
    "v_topology_row",
    "proj_topology_row",
    "ve_gate_topology_row",
    "mlp_fc_topology_row",
    "mlp_proj_topology_row",
    "value_embed_topology_row",
    "q_param_slot",
    "k_param_slot",
    "v_param_slot",
    "proj_param_slot",
    "ve_gate_param_slot",
    "mlp_fc_param_slot",
    "mlp_proj_param_slot",
    "value_embed_param_slot",
    "resid_lambda_param_offset",
    "x0_lambda_param_offset",
]

ACTIVATION_WORKSPACE_PLAN_FIELDS = [
    "buffer_kind_id",
    "scope_kind_id",
    "layer_idx",
    "workspace_slot",
    "element_count",
    "byte_count",
    "dtype_id",
    "dim0",
    "dim1",
    "dim2",
]

BUFFER_KIND = {
    "param": 0,
    "accum_grad": 1,
    "scratch_grad": 2,
    "optim_m": 3,
    "optim_v": 4,
}

ACTIVATION_SCOPE = {
    "global": 0,
    "saved": 1,
    "reusable": 2,
}

DTYPE = {
    "f32": 0,
    "i32": 1,
}

ACTIVATION_KIND = {
    "tokens": 0,
    "targets": 1,
    "loss": 2,
    "val_loss": 3,
    "saved_hidden": 4,
    "x": 5,
    "ln1": 6,
    "qkv": 7,
    "q": 8,
    "k": 9,
    "v": 10,
    "scores": 11,
    "masked": 12,
    "probs": 13,
    "attn_h": 14,
    "attn": 15,
    "attn_proj": 16,
    "res1": 17,
    "ln2": 18,
    "fc": 19,
    "gelu": 20,
    "mlp_out": 21,
    "res2": 22,
    "logits": 23,
    "dlogits": 24,
    "dres2": 25,
    "dgelu": 26,
    "dfc": 27,
    "dln2": 28,
    "dres1_ln2": 29,
    "dres1": 30,
    "dattn": 31,
    "dattn_h": 32,
    "dprobs": 33,
    "dv": 34,
    "dmasked": 35,
    "dscores": 36,
    "dq": 37,
    "dk": 38,
    "dqkv": 39,
    "dln1": 40,
    "dx_ln1": 41,
    "dx_total": 42,
}

KIND = {
    "wte": 0,
    "lm_head": 1,
    "attn_c_q": 2,
    "attn_c_k": 3,
    "attn_c_v": 4,
    "attn_c_proj": 5,
    "mlp_c_fc": 6,
    "mlp_c_proj": 7,
    "attn_ve_gate": 8,
    "value_embed": 9,
    "resid_lambdas": 10,
    "x0_lambdas": 11,
    "smear_gate": 12,
    "smear_lambda": 13,
    "backout_lambda": 14,
}

OPT_GROUP = {
    "lm_head": 0,
    "wte": 1,
    "value_embed": 2,
    "resid_lambdas": 3,
    "x0_lambdas": 4,
    "smear": 5,
}

I64_FIELDS = [
    "depth",
    "aspect_ratio",
    "head_dim",
    "seq_len",
    "vocab_size",
    "padded_vocab_size",
    "model_dim",
    "n_head",
    "n_kv_head",
    "n_layer",
    "value_embed_layers",
    "wte_params",
    "value_embed_params",
    "lm_head_params",
    "transformer_matrix_params",
    "scalar_params",
    "total_params",
    "scaling_params",
    "target_tokens",
    "total_batch_size",
    "num_iterations",
    "total_tokens",
    "device_batch_size",
    "world_size",
    "grad_accum_steps",
    "eval_tokens",
    "eval_steps",
    "warmup_steps",
    "warmdown_iters",
]

F64_FIELDS = [
    "target_param_data_ratio",
    "actual_tokens_per_scaling_param",
    "predicted_batch_size",
    "batch_lr_scale",
    "weight_decay_scaled",
    "num_flops_per_token",
    "total_training_flops",
    "core_threshold",
]


@dataclass(frozen=True)
class ScheduleConfig:
    name: str
    depth: int
    aspect_ratio: int = 64
    head_dim: int = 128
    seq_len: int = 2048
    vocab_size: int = 32768
    window_pattern: str = "SSSL"
    target_param_data_ratio: float = 8.0
    device_batch_size: int = 16
    world_size: int = 8
    total_batch_size: int = -1
    eval_tokens: int = 80 * 524288
    warmup_steps: int = 40
    warmdown_ratio: float = 0.65
    weight_decay: float = 0.28


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(path)


def padded_vocab_size(vocab_size, multiple=64):
    return ((vocab_size + multiple - 1) // multiple) * multiple


def model_dim(depth, aspect_ratio, head_dim):
    base_dim = depth * aspect_ratio
    return ((base_dim + head_dim - 1) // head_dim) * head_dim


def value_embed_layer_count(depth):
    return (depth + 1) // 2


def has_value_embed(layer_idx, depth):
    return layer_idx % 2 == (depth - 1) % 2


def short_window(seq_len):
    short = seq_len // 3
    return ((short + 127) // 128) * 128


def layer_windows(depth, seq_len, pattern):
    values = []
    for layer_idx in range(depth):
        char = pattern[layer_idx % len(pattern)].upper()
        if char == "L":
            window = seq_len
        elif char == "S":
            window = short_window(seq_len)
        else:
            raise ValueError(f"unsupported window pattern character: {char}")
        values.append(window)
    values[-1] = seq_len
    return values


def parameter_counts(config):
    dim = model_dim(config.depth, config.aspect_ratio, config.head_dim)
    heads = dim // config.head_dim
    padded_vocab = padded_vocab_size(config.vocab_size)
    ve_layers = value_embed_layer_count(config.depth)
    kv_dim = heads * config.head_dim

    wte = padded_vocab * dim
    value_embeds = ve_layers * padded_vocab * kv_dim
    lm_head = dim * padded_vocab
    per_layer = (
        4 * dim * dim  # q, k, v, output projection
        + 8 * dim * dim  # MLP c_fc and c_proj
    )
    transformer_matrices = config.depth * per_layer + ve_layers * VE_GATE_CHANNELS * heads
    scalars = 2 * config.depth + SMEAR_GATE_CHANNELS + 2
    total = wte + value_embeds + lm_head + transformer_matrices + scalars
    scaling = transformer_matrices + lm_head
    return {
        "padded_vocab_size": padded_vocab,
        "model_dim": dim,
        "n_head": heads,
        "n_kv_head": heads,
        "n_layer": config.depth,
        "value_embed_layers": ve_layers,
        "wte_params": wte,
        "value_embed_params": value_embeds,
        "lm_head_params": lm_head,
        "transformer_matrix_params": transformer_matrices,
        "scalar_params": scalars,
        "total_params": total,
        "scaling_params": scaling,
    }


def muon_optimizer_groups(dim, n_kv_head):
    shapes = sorted(
        {
            (n_kv_head, VE_GATE_CHANNELS),
            (dim, dim),
            (dim, 4 * dim),
            (4 * dim, dim),
        }
    )
    return {shape: idx + len(OPT_GROUP) for idx, shape in enumerate(shapes)}


def topology(config):
    counts = parameter_counts(config)
    dim = counts["model_dim"]
    head_dim_value = config.head_dim
    padded_vocab = counts["padded_vocab_size"]
    heads = counts["n_head"]
    kv_heads = counts["n_kv_head"]
    kv_dim = kv_heads * head_dim_value
    muon_groups = muon_optimizer_groups(dim, kv_heads)

    rows = []
    names = []
    offset = 0

    def add(name, kind, layer_idx, optimizer_group, dim0, dim1=1):
        nonlocal offset
        count = dim0 * dim1
        rows.append(
            [
                len(rows),
                KIND[kind],
                layer_idx,
                optimizer_group,
                offset,
                count,
                dim0,
                dim1,
            ]
        )
        names.append(name)
        offset += count

    add("transformer.wte.weight", "wte", -1, OPT_GROUP["wte"], padded_vocab, dim)
    for layer_idx in range(config.depth):
        prefix = f"transformer.h.{layer_idx}"
        add(
            f"{prefix}.attn.c_q.weight",
            "attn_c_q",
            layer_idx,
            muon_groups[(dim, dim)],
            dim,
            dim,
        )
        add(
            f"{prefix}.attn.c_k.weight",
            "attn_c_k",
            layer_idx,
            muon_groups[(dim, dim)],
            dim,
            dim,
        )
        add(
            f"{prefix}.attn.c_v.weight",
            "attn_c_v",
            layer_idx,
            muon_groups[(dim, dim)],
            dim,
            dim,
        )
        add(
            f"{prefix}.attn.c_proj.weight",
            "attn_c_proj",
            layer_idx,
            muon_groups[(dim, dim)],
            dim,
            dim,
        )
        if has_value_embed(layer_idx, config.depth):
            add(
                f"{prefix}.attn.ve_gate.weight",
                "attn_ve_gate",
                layer_idx,
                muon_groups[(kv_heads, VE_GATE_CHANNELS)],
                kv_heads,
                VE_GATE_CHANNELS,
            )
        add(
            f"{prefix}.mlp.c_fc.weight",
            "mlp_c_fc",
            layer_idx,
            muon_groups[(4 * dim, dim)],
            4 * dim,
            dim,
        )
        add(
            f"{prefix}.mlp.c_proj.weight",
            "mlp_c_proj",
            layer_idx,
            muon_groups[(dim, 4 * dim)],
            dim,
            4 * dim,
        )
    add("lm_head.weight", "lm_head", -1, OPT_GROUP["lm_head"], padded_vocab, dim)
    add("resid_lambdas", "resid_lambdas", -1, OPT_GROUP["resid_lambdas"], config.depth)
    add("x0_lambdas", "x0_lambdas", -1, OPT_GROUP["x0_lambdas"], config.depth)
    add("smear_gate.weight", "smear_gate", -1, OPT_GROUP["smear"], 1, SMEAR_GATE_CHANNELS)
    add("smear_lambda", "smear_lambda", -1, OPT_GROUP["smear"], 1)
    add("backout_lambda", "backout_lambda", -1, OPT_GROUP["smear"], 1)
    for layer_idx in range(config.depth):
        if has_value_embed(layer_idx, config.depth):
            add(
                f"value_embeds.{layer_idx}.weight",
                "value_embed",
                layer_idx,
                OPT_GROUP["value_embed"],
                padded_vocab,
                kv_dim,
            )

    rows = np.array(rows, dtype=np.int64)
    meta = {
        "depth": config.depth,
        "model_dim": dim,
        "n_head": heads,
        "n_kv_head": kv_heads,
        "head_dim": head_dim_value,
        "seq_len": config.seq_len,
        "vocab_size": config.vocab_size,
        "padded_vocab_size": padded_vocab,
        "value_embed_layers": counts["value_embed_layers"],
        "tensor_count": int(rows.shape[0]),
        "checkpoint_state_count": CHECKPOINT_STATES,
        "checkpoint_index_rows": int(rows.shape[0]) * CHECKPOINT_STATES,
        "param_values": int(rows[:, 5].sum()),
        "checkpoint_values": int(rows[:, 5].sum()) * CHECKPOINT_STATES,
        "optimizer_group_count": len(OPT_GROUP) + len(muon_groups),
        **counts,
    }
    if meta["param_values"] != counts["total_params"]:
        raise ValueError(
            f"topology parameter count mismatch: rows={meta['param_values']} counts={counts['total_params']}"
        )
    return meta, rows, names


def checkpoint_index(topology_meta, topology_rows):
    rows = []
    param_values = topology_meta["param_values"]
    state_count = topology_meta["checkpoint_state_count"]
    for state_id in range(state_count):
        state_base = state_id * param_values
        for topology_row_idx, row in enumerate(topology_rows.tolist()):
            tensor_id, kind_id, layer_idx, optimizer_group_id, param_offset, count, dim0, dim1 = row
            rows.append(
                [
                    tensor_id,
                    state_id,
                    topology_row_idx,
                    param_offset,
                    state_base + param_offset,
                    count,
                    kind_id,
                    layer_idx,
                    optimizer_group_id,
                    dim0,
                    dim1,
                ]
            )
    index = np.array(rows, dtype=np.int64)
    if index.shape[0] != topology_meta["checkpoint_index_rows"]:
        raise ValueError(
            f"checkpoint index row mismatch: rows={index.shape[0]} "
            f"meta={topology_meta['checkpoint_index_rows']}"
        )
    if int(index[:, 5].sum()) != topology_meta["checkpoint_values"]:
        raise ValueError("checkpoint index value sum mismatch")
    last_end = int(index[-1, 4] + index[-1, 5])
    if last_end != topology_meta["checkpoint_values"]:
        raise ValueError(
            f"checkpoint index final offset mismatch: end={last_end} "
            f"meta={topology_meta['checkpoint_values']}"
        )
    return index


def device_slot_index(topology_meta, topology_rows):
    tensor_count = topology_meta["tensor_count"]
    rows = []
    for row in topology_rows.tolist():
        tensor_id = int(row[0])
        rows.append(
            [
                tensor_id * 8,
                (tensor_count + tensor_id) * 8,
                (2 * tensor_count + tensor_id) * 8,
                (3 * tensor_count + tensor_id) * 8,
                (4 * tensor_count + tensor_id) * 8,
            ]
        )
    index = np.array(rows, dtype=np.int64)
    if index.shape != (tensor_count, len(DEVICE_SLOT_INDEX_FIELDS)):
        raise ValueError(f"device slot index shape mismatch: {index.shape}")
    if np.any(index % 8 != 0):
        raise ValueError("device slot index contains unaligned slots")
    if np.unique(index.reshape(-1)).shape[0] != index.size:
        raise ValueError("device slot index contains duplicate slots")
    return index


def allocation_plan(topology_meta, topology_rows, checkpoint_rows, device_slot_rows):
    tensor_count = topology_meta["tensor_count"]
    rows = []
    for topology_row_idx, topology_row in enumerate(topology_rows.tolist()):
        tensor_id, kind_id, layer_idx, optimizer_group_id, param_offset, count, dim0, dim1 = topology_row
        slots = device_slot_rows[topology_row_idx].tolist()
        for buffer_kind_id, slot in enumerate(slots):
            if buffer_kind_id == BUFFER_KIND["param"]:
                state_id = 0
                checkpoint_offset = int(checkpoint_rows[tensor_id, 4])
            elif buffer_kind_id == BUFFER_KIND["optim_m"]:
                state_id = 1
                checkpoint_offset = int(checkpoint_rows[tensor_count + tensor_id, 4])
            elif buffer_kind_id == BUFFER_KIND["optim_v"]:
                state_id = 2
                checkpoint_offset = int(checkpoint_rows[2 * tensor_count + tensor_id, 4])
            else:
                state_id = -1
                checkpoint_offset = -1
            rows.append(
                [
                    tensor_id,
                    buffer_kind_id,
                    topology_row_idx,
                    state_id,
                    slot,
                    param_offset,
                    checkpoint_offset,
                    count,
                    count * 4,
                    kind_id,
                    layer_idx,
                    optimizer_group_id,
                    dim0,
                    dim1,
                ]
            )
    plan = np.array(rows, dtype=np.int64)
    expected_shape = (tensor_count * len(DEVICE_SLOT_INDEX_FIELDS), len(ALLOCATION_PLAN_FIELDS))
    if plan.shape != expected_shape:
        raise ValueError(f"allocation plan shape mismatch: {plan.shape}")
    if np.any(plan[:, 4] % 8 != 0):
        raise ValueError("allocation plan contains unaligned device slots")
    if np.any(plan[:, 7] <= 0):
        raise ValueError("allocation plan contains non-positive allocation counts")
    if np.any(plan[:, 8] != plan[:, 7] * 4):
        raise ValueError("allocation plan byte counts do not match f32 counts")
    if np.unique(plan[:, 4]).shape[0] != plan.shape[0]:
        raise ValueError("allocation plan contains duplicate device slots")
    return plan


def layer_param_index(config, topology_rows, device_slot_rows):
    by_kind_layer = {}
    for row_idx, row in enumerate(topology_rows.tolist()):
        tensor_id, kind_id, layer_idx, *_ = row
        by_kind_layer[(kind_id, layer_idx)] = row_idx

    resid_row = by_kind_layer[(KIND["resid_lambdas"], -1)]
    x0_row = by_kind_layer[(KIND["x0_lambdas"], -1)]
    resid_base = int(topology_rows[resid_row, 4])
    x0_base = int(topology_rows[x0_row, 4])
    windows = layer_windows(config.depth, config.seq_len, config.window_pattern)

    def layer_row(kind, layer_idx, required=True):
        value = by_kind_layer.get((KIND[kind], layer_idx), -1)
        if required and value == -1:
            raise ValueError(f"missing layer row: kind={kind} layer={layer_idx}")
        return value

    rows = []
    for layer_idx in range(config.depth):
        q_row = layer_row("attn_c_q", layer_idx)
        k_row = layer_row("attn_c_k", layer_idx)
        v_row = layer_row("attn_c_v", layer_idx)
        proj_row = layer_row("attn_c_proj", layer_idx)
        ve_gate_row = layer_row("attn_ve_gate", layer_idx, required=False)
        mlp_fc_row = layer_row("mlp_c_fc", layer_idx)
        mlp_proj_row = layer_row("mlp_c_proj", layer_idx)
        value_embed_row = layer_row("value_embed", layer_idx, required=False)
        topology_row_ids = [
            q_row,
            k_row,
            v_row,
            proj_row,
            ve_gate_row,
            mlp_fc_row,
            mlp_proj_row,
            value_embed_row,
        ]
        param_slots = [
            int(device_slot_rows[row_id, BUFFER_KIND["param"]]) if row_id >= 0 else -1
            for row_id in topology_row_ids
        ]
        has_ve = int(has_value_embed(layer_idx, config.depth))
        if has_ve != int(ve_gate_row >= 0) or has_ve != int(value_embed_row >= 0):
            raise ValueError(f"value-embed row mismatch for layer {layer_idx}")
        rows.append(
            [
                layer_idx,
                windows[layer_idx],
                has_ve,
                *topology_row_ids,
                *param_slots,
                resid_base + layer_idx,
                x0_base + layer_idx,
            ]
        )
    index = np.array(rows, dtype=np.int64)
    expected_shape = (config.depth, len(LAYER_PARAM_INDEX_FIELDS))
    if index.shape != expected_shape:
        raise ValueError(f"layer param index shape mismatch: {index.shape}")
    if np.any(index[:, 0] != np.arange(config.depth)):
        raise ValueError("layer param index has bad layer order")
    return index


def activation_workspace_plan(config, topology_meta, schedule_i64):
    dim = topology_meta["model_dim"]
    mlp_dim = 4 * dim
    qkv_dim = 3 * dim
    seq_len = topology_meta["seq_len"]
    heads = topology_meta["n_head"]
    padded_vocab = topology_meta["padded_vocab_size"]
    batch_rows = config.device_batch_size * seq_len
    attention_rows = config.device_batch_size * heads * seq_len
    batch_model = batch_rows * dim
    batch_mlp = batch_rows * mlp_dim
    batch_qkv = batch_rows * qkv_dim
    attention_scores = attention_rows * seq_len
    batch_logits = batch_rows * padded_vocab
    slot_base = len(DEVICE_SLOT_INDEX_FIELDS) * topology_meta["tensor_count"] * 8
    rows = []

    def add(kind, scope, layer_idx, count, dtype, dim0, dim1=1, dim2=1):
        row_idx = len(rows)
        dtype_size = 4
        rows.append(
            [
                ACTIVATION_KIND[kind],
                ACTIVATION_SCOPE[scope],
                layer_idx,
                slot_base + row_idx * 8,
                count,
                count * dtype_size,
                DTYPE[dtype],
                dim0,
                dim1,
                dim2,
            ]
        )

    add("tokens", "global", -1, batch_rows, "i32", config.device_batch_size, seq_len)
    add("targets", "global", -1, batch_rows, "i32", config.device_batch_size, seq_len)
    add("loss", "global", -1, schedule_i64["num_iterations"], "f32", schedule_i64["num_iterations"])
    add("val_loss", "global", -1, schedule_i64["eval_steps"], "f32", schedule_i64["eval_steps"])

    for layer_idx in range(config.depth + 1):
        add("saved_hidden", "saved", layer_idx, batch_model, "f32", batch_rows, dim)

    reusable_specs = [
        ("x", batch_model, batch_rows, dim, 1),
        ("ln1", batch_model, batch_rows, dim, 1),
        ("qkv", batch_qkv, batch_rows, qkv_dim, 1),
        ("q", batch_model, batch_rows, dim, 1),
        ("k", batch_model, batch_rows, dim, 1),
        ("v", batch_model, batch_rows, dim, 1),
        ("scores", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("masked", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("probs", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("attn_h", batch_model, batch_rows, dim, 1),
        ("attn", batch_model, batch_rows, dim, 1),
        ("attn_proj", batch_model, batch_rows, dim, 1),
        ("res1", batch_model, batch_rows, dim, 1),
        ("ln2", batch_model, batch_rows, dim, 1),
        ("fc", batch_mlp, batch_rows, mlp_dim, 1),
        ("gelu", batch_mlp, batch_rows, mlp_dim, 1),
        ("mlp_out", batch_model, batch_rows, dim, 1),
        ("res2", batch_model, batch_rows, dim, 1),
        ("logits", batch_logits, batch_rows, padded_vocab, 1),
        ("dlogits", batch_logits, batch_rows, padded_vocab, 1),
        ("dres2", batch_model, batch_rows, dim, 1),
        ("dgelu", batch_mlp, batch_rows, mlp_dim, 1),
        ("dfc", batch_mlp, batch_rows, mlp_dim, 1),
        ("dln2", batch_model, batch_rows, dim, 1),
        ("dres1_ln2", batch_model, batch_rows, dim, 1),
        ("dres1", batch_model, batch_rows, dim, 1),
        ("dattn", batch_model, batch_rows, dim, 1),
        ("dattn_h", batch_model, batch_rows, dim, 1),
        ("dprobs", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("dv", batch_model, batch_rows, dim, 1),
        ("dmasked", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("dscores", attention_scores, config.device_batch_size * heads, seq_len, seq_len),
        ("dq", batch_model, batch_rows, dim, 1),
        ("dk", batch_model, batch_rows, dim, 1),
        ("dqkv", batch_qkv, batch_rows, qkv_dim, 1),
        ("dln1", batch_model, batch_rows, dim, 1),
        ("dx_ln1", batch_model, batch_rows, dim, 1),
        ("dx_total", batch_model, batch_rows, dim, 1),
    ]
    for name, count, dim0, dim1, dim2 in reusable_specs:
        add(name, "reusable", -1, count, "f32", dim0, dim1, dim2)

    plan = np.array(rows, dtype=np.int64)
    if plan.shape[1] != len(ACTIVATION_WORKSPACE_PLAN_FIELDS):
        raise ValueError(f"activation workspace field mismatch: {plan.shape}")
    if np.any(plan[:, 3] % 8 != 0):
        raise ValueError("activation workspace plan contains unaligned slots")
    if np.unique(plan[:, 3]).shape[0] != plan.shape[0]:
        raise ValueError("activation workspace plan contains duplicate slots")
    if np.any(plan[:, 4] <= 0):
        raise ValueError("activation workspace plan contains non-positive counts")
    if np.any(plan[:, 5] != plan[:, 4] * 4):
        raise ValueError("activation workspace byte counts do not match dtype size")
    return plan


def flops_per_token(config, counts):
    matmul_params = (
        counts["total_params"]
        - counts["wte_params"]
        - counts["value_embed_params"]
        - counts["scalar_params"]
    )
    head_dim_value = counts["model_dim"] // counts["n_head"]
    attn_flops = sum(
        12 * counts["n_head"] * head_dim_value * min(window, config.seq_len)
        for window in layer_windows(config.depth, config.seq_len, config.window_pattern)
    )
    return 6 * matmul_params + attn_flops


def schedule(config):
    counts = parameter_counts(config)
    ref_counts = parameter_counts(
        ScheduleConfig(name="d12_ref", depth=12, target_param_data_ratio=config.target_param_data_ratio)
    )
    target_tokens = int(config.target_param_data_ratio * counts["scaling_params"])
    d_ref = config.target_param_data_ratio * ref_counts["scaling_params"]

    if config.total_batch_size == -1:
        batch_size_ratio = target_tokens / d_ref
        predicted_batch_size = B_REF * batch_size_ratio**0.383
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))
    else:
        predicted_batch_size = float(config.total_batch_size)
        total_batch_size = config.total_batch_size

    num_iterations = target_tokens // total_batch_size
    total_tokens = num_iterations * total_batch_size
    tokens_per_fwdbwd = config.device_batch_size * config.seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * config.world_size
    if total_batch_size % world_tokens_per_fwdbwd != 0:
        raise ValueError(
            f"total batch {total_batch_size} not divisible by world microbatch {world_tokens_per_fwdbwd}"
        )
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    eval_steps = config.eval_tokens // world_tokens_per_fwdbwd
    warmdown_iters = round(config.warmdown_ratio * num_iterations)
    batch_lr_scale = math.sqrt(total_batch_size / B_REF)
    weight_decay_scaled = config.weight_decay * math.sqrt(total_batch_size / B_REF) * (d_ref / target_tokens)
    flops = flops_per_token(config, counts)

    i64 = {
        "depth": config.depth,
        "aspect_ratio": config.aspect_ratio,
        "head_dim": config.head_dim,
        "seq_len": config.seq_len,
        "vocab_size": config.vocab_size,
        **counts,
        "target_tokens": target_tokens,
        "total_batch_size": total_batch_size,
        "num_iterations": num_iterations,
        "total_tokens": total_tokens,
        "device_batch_size": config.device_batch_size,
        "world_size": config.world_size,
        "grad_accum_steps": grad_accum_steps,
        "eval_tokens": config.eval_tokens,
        "eval_steps": eval_steps,
        "warmup_steps": config.warmup_steps,
        "warmdown_iters": warmdown_iters,
    }
    f64 = {
        "target_param_data_ratio": config.target_param_data_ratio,
        "actual_tokens_per_scaling_param": total_tokens / counts["scaling_params"],
        "predicted_batch_size": predicted_batch_size,
        "batch_lr_scale": batch_lr_scale,
        "weight_decay_scaled": weight_decay_scaled,
        "num_flops_per_token": float(flops),
        "total_training_flops": float(flops * total_tokens),
        "core_threshold": CORE_THRESHOLD,
    }
    return i64, f64


def write_case(config):
    i64, f64 = schedule(config)
    topology_meta, topology_rows, topology_names = topology(config)
    checkpoint_rows = checkpoint_index(topology_meta, topology_rows)
    device_slot_rows = device_slot_index(topology_meta, topology_rows)
    allocation_rows = allocation_plan(topology_meta, topology_rows, checkpoint_rows, device_slot_rows)
    layer_param_rows = layer_param_index(config, topology_rows, device_slot_rows)
    activation_rows = activation_workspace_plan(config, topology_meta, i64)
    i64_values = np.array([i64[name] for name in I64_FIELDS], dtype=np.int64)
    f64_values = np.array([f64[name] for name in F64_FIELDS], dtype=np.float64)
    save(OUT_DIR / f"{config.name}_schedule_i64.bin", i64_values)
    save(OUT_DIR / f"{config.name}_schedule_f64.bin", f64_values)
    save(
        OUT_DIR / f"{config.name}_topology_meta_i64.bin",
        np.array([topology_meta[name] for name in TOPOLOGY_META_FIELDS], dtype=np.int64),
    )
    save(OUT_DIR / f"{config.name}_topology_rows_i64.bin", topology_rows)
    save(OUT_DIR / f"{config.name}_checkpoint_index_i64.bin", checkpoint_rows)
    save(OUT_DIR / f"{config.name}_device_slot_index_i64.bin", device_slot_rows)
    save(OUT_DIR / f"{config.name}_allocation_plan_i64.bin", allocation_rows)
    save(OUT_DIR / f"{config.name}_layer_param_index_i64.bin", layer_param_rows)
    save(OUT_DIR / f"{config.name}_activation_workspace_plan_i64.bin", activation_rows)
    (OUT_DIR / f"{config.name}_schedule_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [f"{name}={i64[name]}" for name in I64_FIELDS]
            + ["# f64"]
            + [f"{name}={f64[name]:.17g}" for name in F64_FIELDS]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_topology_fields.txt").write_text(
        "\n".join(
            ["# meta"]
            + [f"{name}={topology_meta[name]}" for name in TOPOLOGY_META_FIELDS]
            + ["", "# rows: " + ",".join(TOPOLOGY_ROW_FIELDS)]
            + [
                f"{idx}: {name} "
                + ",".join(str(value) for value in topology_rows[idx].tolist())
                for idx, name in enumerate(topology_names)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_checkpoint_index_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(CHECKPOINT_INDEX_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(checkpoint_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_device_slot_index_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(DEVICE_SLOT_INDEX_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(device_slot_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_allocation_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(ALLOCATION_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(allocation_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer_param_index_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(LAYER_PARAM_INDEX_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(layer_param_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_activation_workspace_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(ACTIVATION_WORKSPACE_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(activation_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    return i64, f64


def main():
    cases = [
        ScheduleConfig(
            name="tiny",
            depth=4,
            seq_len=512,
            device_batch_size=1,
            world_size=1,
            total_batch_size=512,
            target_param_data_ratio=2.0,
            eval_tokens=512,
        ),
        ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        ),
    ]
    for config in cases:
        i64, f64 = write_case(config)
        print(
            f"{config.name}: depth={i64['depth']} dim={i64['model_dim']} "
            f"scaling_params={i64['scaling_params']} total_batch={i64['total_batch_size']} "
            f"steps={i64['num_iterations']} ratio={f64['actual_tokens_per_scaling_param']:.4f}"
        )


if __name__ == "__main__":
    main()
