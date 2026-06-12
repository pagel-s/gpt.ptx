from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ACTIVATION_KIND,
    ACTIVATION_SCOPE,
    ACTIVATION_WORKSPACE_PLAN_FIELDS,
    ALLOCATION_PLAN_FIELDS,
    BUFFER_KIND,
    CHECKPOINT_INDEX_FIELDS,
    DEVICE_SLOT_INDEX_FIELDS,
    F64_FIELDS,
    I64_FIELDS,
    LAYER_PARAM_INDEX_FIELDS,
    TOPOLOGY_META_FIELDS,
    TOPOLOGY_ROW_FIELDS,
    ScheduleConfig,
    activation_workspace_plan,
    allocation_plan,
    checkpoint_index,
    device_slot_index,
    has_value_embed,
    layer_param_index,
    layer_windows,
    schedule,
    topology,
)


ROOT = Path("tests/benchmark_schedule")


CASES = [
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


def read_i64(path):
    return np.fromfile(path, dtype=np.int64)


def read_f64(path):
    return np.fromfile(path, dtype=np.float64)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_case(config):
    i64_ref, f64_ref = schedule(config)
    topology_meta_ref, topology_rows_ref, _ = topology(config)
    checkpoint_index_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
    device_slot_index_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
    allocation_plan_ref = allocation_plan(topology_meta_ref, topology_rows_ref, checkpoint_index_ref, device_slot_index_ref)
    layer_param_index_ref = layer_param_index(config, topology_rows_ref, device_slot_index_ref)
    activation_workspace_ref = activation_workspace_plan(config, topology_meta_ref, i64_ref)
    i64_path = ROOT / f"{config.name}_schedule_i64.bin"
    f64_path = ROOT / f"{config.name}_schedule_f64.bin"
    topology_meta_path = ROOT / f"{config.name}_topology_meta_i64.bin"
    topology_rows_path = ROOT / f"{config.name}_topology_rows_i64.bin"
    checkpoint_index_path = ROOT / f"{config.name}_checkpoint_index_i64.bin"
    device_slot_index_path = ROOT / f"{config.name}_device_slot_index_i64.bin"
    allocation_plan_path = ROOT / f"{config.name}_allocation_plan_i64.bin"
    layer_param_index_path = ROOT / f"{config.name}_layer_param_index_i64.bin"
    activation_workspace_path = ROOT / f"{config.name}_activation_workspace_plan_i64.bin"
    fields_path = ROOT / f"{config.name}_schedule_fields.txt"

    require(fields_path.exists(), f"missing field dump: {fields_path}")
    i64 = read_i64(i64_path)
    f64 = read_f64(f64_path)
    topology_meta = read_i64(topology_meta_path)
    topology_rows = read_i64(topology_rows_path).reshape(-1, len(TOPOLOGY_ROW_FIELDS))
    checkpoint_rows = read_i64(checkpoint_index_path).reshape(-1, len(CHECKPOINT_INDEX_FIELDS))
    device_slot_rows = read_i64(device_slot_index_path).reshape(-1, len(DEVICE_SLOT_INDEX_FIELDS))
    allocation_rows = read_i64(allocation_plan_path).reshape(-1, len(ALLOCATION_PLAN_FIELDS))
    layer_param_rows = read_i64(layer_param_index_path).reshape(-1, len(LAYER_PARAM_INDEX_FIELDS))
    activation_rows = read_i64(activation_workspace_path).reshape(-1, len(ACTIVATION_WORKSPACE_PLAN_FIELDS))
    require(i64.shape == (len(I64_FIELDS),), f"{i64_path} shape mismatch: {i64.shape}")
    require(f64.shape == (len(F64_FIELDS),), f"{f64_path} shape mismatch: {f64.shape}")
    require(
        topology_meta.shape == (len(TOPOLOGY_META_FIELDS),),
        f"{topology_meta_path} shape mismatch: {topology_meta.shape}",
    )
    require(
        topology_rows.shape == topology_rows_ref.shape,
        f"{topology_rows_path} shape mismatch: {topology_rows.shape}",
    )
    require(
        checkpoint_rows.shape == checkpoint_index_ref.shape,
        f"{checkpoint_index_path} shape mismatch: {checkpoint_rows.shape}",
    )
    require(
        device_slot_rows.shape == device_slot_index_ref.shape,
        f"{device_slot_index_path} shape mismatch: {device_slot_rows.shape}",
    )
    require(
        allocation_rows.shape == allocation_plan_ref.shape,
        f"{allocation_plan_path} shape mismatch: {allocation_rows.shape}",
    )
    require(
        layer_param_rows.shape == layer_param_index_ref.shape,
        f"{layer_param_index_path} shape mismatch: {layer_param_rows.shape}",
    )
    require(
        activation_rows.shape == activation_workspace_ref.shape,
        f"{activation_workspace_path} shape mismatch: {activation_rows.shape}",
    )

    expected_i64 = np.array([i64_ref[name] for name in I64_FIELDS], dtype=np.int64)
    expected_f64 = np.array([f64_ref[name] for name in F64_FIELDS], dtype=np.float64)
    expected_topology_meta = np.array(
        [topology_meta_ref[name] for name in TOPOLOGY_META_FIELDS], dtype=np.int64
    )
    require(np.array_equal(i64, expected_i64), f"{config.name} i64 schedule mismatch")
    require(np.allclose(f64, expected_f64, rtol=0.0, atol=0.0), f"{config.name} f64 schedule mismatch")
    require(np.array_equal(topology_meta, expected_topology_meta), f"{config.name} topology meta mismatch")
    require(np.array_equal(topology_rows, topology_rows_ref), f"{config.name} topology rows mismatch")
    require(np.array_equal(checkpoint_rows, checkpoint_index_ref), f"{config.name} checkpoint index mismatch")
    require(np.array_equal(device_slot_rows, device_slot_index_ref), f"{config.name} device slot index mismatch")
    require(np.array_equal(allocation_rows, allocation_plan_ref), f"{config.name} allocation plan mismatch")
    require(np.array_equal(layer_param_rows, layer_param_index_ref), f"{config.name} layer param index mismatch")
    require(np.array_equal(activation_rows, activation_workspace_ref), f"{config.name} activation workspace mismatch")

    values = dict(zip(I64_FIELDS, i64.tolist()))
    floats = dict(zip(F64_FIELDS, f64.tolist()))
    topology_values = dict(zip(TOPOLOGY_META_FIELDS, topology_meta.tolist()))
    world_tokens = values["device_batch_size"] * values["seq_len"] * values["world_size"]
    require(values["total_batch_size"] & (values["total_batch_size"] - 1) == 0, "batch is not power of two")
    require(values["total_batch_size"] % world_tokens == 0, "batch is not divisible by world microbatch")
    require(values["grad_accum_steps"] == values["total_batch_size"] // world_tokens, "bad grad_accum_steps")
    require(values["eval_steps"] == values["eval_tokens"] // world_tokens, "bad eval_steps")
    require(values["total_tokens"] == values["num_iterations"] * values["total_batch_size"], "bad total_tokens")
    require(floats["actual_tokens_per_scaling_param"] <= floats["target_param_data_ratio"], "actual ratio too high")
    require(topology_values["param_values"] == values["total_params"], "topology total param mismatch")
    require(topology_values["scaling_params"] == values["scaling_params"], "topology scaling param mismatch")
    checkpoint_states = topology_values["checkpoint_state_count"]
    require(
        topology_values["checkpoint_index_rows"] == topology_values["tensor_count"] * checkpoint_states,
        "bad checkpoint rows",
    )
    require(
        topology_values["checkpoint_values"] == topology_values["param_values"] * checkpoint_states,
        "bad checkpoint values",
    )
    require(np.array_equal(topology_rows[:, 0], np.arange(topology_rows.shape[0])), "bad tensor ids")
    require(np.array_equal(topology_rows[1:, 4], topology_rows[:-1, 4] + topology_rows[:-1, 5]), "non-contiguous offsets")
    require(int(topology_rows[:, 5].sum()) == topology_values["param_values"], "bad topology row sum")
    require(
        np.array_equal(checkpoint_rows[:, 4], np.r_[0, checkpoint_rows[:-1, 4] + checkpoint_rows[:-1, 5]]),
        "non-contiguous checkpoint offsets",
    )
    require(int(checkpoint_rows[:, 5].sum()) == topology_values["checkpoint_values"], "bad checkpoint row sum")
    require(
        int(checkpoint_rows[-1, 4] + checkpoint_rows[-1, 5]) == topology_values["checkpoint_values"],
        "bad checkpoint final offset",
    )
    for state_id in range(checkpoint_states):
        start = state_id * topology_values["tensor_count"]
        end = start + topology_values["tensor_count"]
        state_rows = checkpoint_rows[start:end]
        require(np.all(state_rows[:, 1] == state_id), f"bad checkpoint state {state_id}")
        require(np.array_equal(state_rows[:, 0], topology_rows[:, 0]), f"bad state {state_id} tensor ids")
        require(np.array_equal(state_rows[:, 2], topology_rows[:, 0]), f"bad state {state_id} topology rows")
        require(np.array_equal(state_rows[:, 3], topology_rows[:, 4]), f"bad state {state_id} param offsets")
        require(np.array_equal(state_rows[:, 5], topology_rows[:, 5]), f"bad state {state_id} counts")
        require(
            np.array_equal(state_rows[:, 6:], topology_rows[:, [1, 2, 3, 6, 7]]),
            f"bad state {state_id} row metadata",
        )
    require(np.all(device_slot_rows % 8 == 0), "unaligned device slot")
    require(
        np.unique(device_slot_rows.reshape(-1)).shape[0] == device_slot_rows.size,
        "duplicate device slot",
    )
    require(
        np.array_equal(device_slot_rows[:, 0], topology_rows[:, 0] * 8),
        "bad parameter device slots",
    )
    require(
        np.array_equal(device_slot_rows[:, -1], (4 * topology_values["tensor_count"] + topology_rows[:, 0]) * 8),
        "bad optimizer-v device slots",
    )
    require(
        allocation_rows.shape[0] == topology_values["tensor_count"] * len(DEVICE_SLOT_INDEX_FIELDS),
        "bad allocation plan row count",
    )
    require(np.all(allocation_rows[:, 4] % 8 == 0), "unaligned allocation plan slot")
    require(np.unique(allocation_rows[:, 4]).shape[0] == allocation_rows.shape[0], "duplicate allocation plan slot")
    require(np.all(allocation_rows[:, 7] > 0), "allocation plan contains non-positive counts")
    require(np.array_equal(allocation_rows[:, 8], allocation_rows[:, 7] * 4), "bad allocation byte counts")
    expected_buffer_kinds = np.tile(
        np.arange(len(DEVICE_SLOT_INDEX_FIELDS), dtype=np.int64),
        topology_values["tensor_count"],
    )
    require(np.array_equal(allocation_rows[:, 1], expected_buffer_kinds), "bad allocation buffer-kind order")
    param_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["param"]]
    m_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["optim_m"]]
    v_allocation_rows = allocation_rows[allocation_rows[:, 1] == BUFFER_KIND["optim_v"]]
    require(
        np.array_equal(param_allocation_rows[:, 6], checkpoint_rows[: topology_values["tensor_count"], 4]),
        "bad parameter allocation checkpoint offsets",
    )
    require(
        np.array_equal(
            m_allocation_rows[:, 6],
            checkpoint_rows[topology_values["tensor_count"] : 2 * topology_values["tensor_count"], 4],
        ),
        "bad first-moment allocation checkpoint offsets",
    )
    require(
        np.array_equal(
            v_allocation_rows[:, 6],
            checkpoint_rows[2 * topology_values["tensor_count"] :, 4],
        ),
        "bad second-moment allocation checkpoint offsets",
    )
    grad_allocation_rows = allocation_rows[
        (allocation_rows[:, 1] == BUFFER_KIND["accum_grad"])
        | (allocation_rows[:, 1] == BUFFER_KIND["scratch_grad"])
    ]
    require(np.all(grad_allocation_rows[:, 3] == -1), "gradient allocation rows should not have checkpoint state")
    require(np.all(grad_allocation_rows[:, 6] == -1), "gradient allocation rows should not have checkpoint offsets")
    require(layer_param_rows.shape[0] == values["depth"], "bad layer param row count")
    require(np.array_equal(layer_param_rows[:, 0], np.arange(values["depth"])), "bad layer param order")
    require(
        np.array_equal(layer_param_rows[:, 1], np.array(layer_windows(config.depth, config.seq_len, config.window_pattern))),
        "bad layer attention windows",
    )
    for layer_idx, row in enumerate(layer_param_rows.tolist()):
        has_ve = int(has_value_embed(layer_idx, config.depth))
        require(row[2] == has_ve, f"bad value-embed flag for layer {layer_idx}")
        topology_row_ids = row[3:11]
        param_slots = row[11:19]
        required_rows = topology_row_ids[:4] + topology_row_ids[5:7]
        require(all(row_id >= 0 for row_id in required_rows), f"missing required layer row {layer_idx}")
        if has_ve:
            require(topology_row_ids[4] >= 0, f"missing ve gate row {layer_idx}")
            require(topology_row_ids[7] >= 0, f"missing value embed row {layer_idx}")
        else:
            require(topology_row_ids[4] == -1, f"unexpected ve gate row {layer_idx}")
            require(topology_row_ids[7] == -1, f"unexpected value embed row {layer_idx}")
        for row_id, slot in zip(topology_row_ids, param_slots):
            expected_slot = int(device_slot_rows[row_id, 0]) if row_id >= 0 else -1
            require(slot == expected_slot, f"bad layer param slot layer={layer_idx} row={row_id}")
            if row_id >= 0:
                require(int(topology_rows[row_id, 2]) == layer_idx, f"bad topology layer mapping {layer_idx}")
        require(row[19] == int(topology_rows[topology_rows[:, 1] == 10][0, 4]) + layer_idx, "bad resid lambda offset")
        require(row[20] == int(topology_rows[topology_rows[:, 1] == 11][0, 4]) + layer_idx, "bad x0 lambda offset")
    require(np.all(activation_rows[:, 3] % 8 == 0), "unaligned activation workspace slot")
    require(np.unique(activation_rows[:, 3]).shape[0] == activation_rows.shape[0], "duplicate activation workspace slot")
    require(np.all(activation_rows[:, 4] > 0), "activation workspace contains non-positive counts")
    require(np.array_equal(activation_rows[:, 5], activation_rows[:, 4] * 4), "bad activation workspace byte counts")
    slot_base = len(DEVICE_SLOT_INDEX_FIELDS) * topology_values["tensor_count"] * 8
    require(int(activation_rows[0, 3]) == slot_base, "bad activation workspace slot base")
    require(
        np.array_equal(activation_rows[:, 3], slot_base + np.arange(activation_rows.shape[0], dtype=np.int64) * 8),
        "activation workspace slots are not contiguous",
    )
    global_rows = activation_rows[activation_rows[:, 1] == ACTIVATION_SCOPE["global"]]
    saved_rows = activation_rows[activation_rows[:, 1] == ACTIVATION_SCOPE["saved"]]
    reusable_rows = activation_rows[activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"]]
    require(global_rows.shape[0] == 4, "bad global activation row count")
    require(saved_rows.shape[0] == values["depth"] + 1, "bad saved activation row count")
    require(reusable_rows.shape[0] > 0, "missing reusable activation rows")
    require(np.array_equal(saved_rows[:, 2], np.arange(values["depth"] + 1)), "bad saved hidden layer order")
    batch_rows = values["device_batch_size"] * values["seq_len"]
    batch_model = batch_rows * values["model_dim"]
    batch_mlp = batch_rows * (4 * values["model_dim"])
    batch_qkv = batch_rows * (3 * values["model_dim"])
    attention_rows = batch_rows * values["n_head"]
    attention_scores = attention_rows * values["seq_len"]
    batch_logits = batch_rows * values["padded_vocab_size"]
    require(int(global_rows[global_rows[:, 0] == ACTIVATION_KIND["tokens"]][0, 4]) == batch_rows, "bad token buffer count")
    require(int(global_rows[global_rows[:, 0] == ACTIVATION_KIND["targets"]][0, 4]) == batch_rows, "bad target buffer count")
    require(
        int(global_rows[global_rows[:, 0] == ACTIVATION_KIND["loss"]][0, 4]) == values["num_iterations"],
        "bad loss buffer count",
    )
    require(
        int(global_rows[global_rows[:, 0] == ACTIVATION_KIND["val_loss"]][0, 4]) == values["eval_steps"],
        "bad val loss buffer count",
    )
    require(np.all(saved_rows[:, 4] == batch_model), "bad saved hidden counts")
    reusable_counts = {int(row[0]): int(row[4]) for row in reusable_rows}
    require(reusable_counts[ACTIVATION_KIND["x"]] == batch_model, "bad x workspace count")
    require(reusable_counts[ACTIVATION_KIND["fc"]] == batch_mlp, "bad fc workspace count")
    require(reusable_counts[ACTIVATION_KIND["qkv"]] == batch_qkv, "bad qkv workspace count")
    require(reusable_counts[ACTIVATION_KIND["scores"]] == attention_scores, "bad scores workspace count")
    require(reusable_counts[ACTIVATION_KIND["dprobs"]] == attention_scores, "bad dprobs workspace count")
    require(reusable_counts[ACTIVATION_KIND["logits"]] == batch_logits, "bad logits workspace count")

    if config.name == "nanochat_d24_speedrun":
        require(values["model_dim"] == 1536, "D24 model_dim mismatch")
        require(values["n_head"] == 12, "D24 n_head mismatch")
        require(values["wte_params"] == 50331648, "D24 wte count mismatch")
        require(values["value_embed_params"] == 603979776, "D24 value embedding count mismatch")
        require(values["lm_head_params"] == 50331648, "D24 lm_head count mismatch")
        require(values["transformer_matrix_params"] == 679478976, "D24 transformer matrix count mismatch")
        require(values["scalar_params"] == 74, "D24 scalar count mismatch")
        require(values["total_params"] == 1384122122, "D24 total parameter count mismatch")
        require(values["scaling_params"] == 729810624, "D24 scaling parameter count mismatch")
        require(topology_values["tensor_count"] == 175, "D24 tensor count mismatch")
        require(topology_values["optimizer_group_count"] == 10, "D24 optimizer group count mismatch")
        require(topology_values["checkpoint_values"] > np.iinfo(np.int32).max, "D24 checkpoint should require i64")
        require(
            int(device_slot_rows[-1, -1]) == (5 * topology_values["tensor_count"] - 1) * 8,
            "D24 final device slot mismatch",
        )
        require(allocation_rows.shape[0] == 875, "D24 allocation plan row count mismatch")
        require(int(allocation_rows[:, 7].sum()) == 5 * topology_values["param_values"], "D24 allocation count sum mismatch")
        require(layer_param_rows.shape[0] == 24, "D24 layer param row count mismatch")
        require(int(layer_param_rows[:, 2].sum()) == 12, "D24 value-embed layer count mismatch")
        require(activation_rows.shape[0] == 67, "D24 activation workspace row count mismatch")
        require(int(saved_rows[:, 4].sum()) == 25 * batch_model, "D24 saved hidden count mismatch")


def check_manifest():
    manifest_path = ROOT / "manifest_checked_i64.bin"
    if not manifest_path.exists():
        return
    manifest = read_i64(manifest_path)
    require(manifest.shape == (8,), f"manifest shape mismatch: {manifest.shape}")
    ref_i64, _ = schedule(
        ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
    )
    expected = np.array(
        [
            ref_i64["depth"],
            ref_i64["seq_len"],
            ref_i64["total_batch_size"],
            ref_i64["num_iterations"],
            ref_i64["total_tokens"],
            ref_i64["grad_accum_steps"],
            ref_i64["eval_steps"],
            ref_i64["warmdown_iters"],
        ],
        dtype=np.int64,
    )
    require(np.array_equal(manifest, expected), "assembly schedule manifest mismatch")

    topology_path = ROOT / "topology_checked_i64.bin"
    if topology_path.exists():
        topology_meta_ref, topology_rows_ref, _ = topology(
            ScheduleConfig(
                name="nanochat_d24_speedrun",
                depth=24,
                target_param_data_ratio=8.0,
                device_batch_size=16,
                world_size=8,
            )
        )
        topology_checked = read_i64(topology_path)
        require(topology_checked.shape == (8,), f"topology manifest shape mismatch: {topology_checked.shape}")
        expected_topology = np.array(
            [
                topology_meta_ref["tensor_count"],
                topology_meta_ref["param_values"],
                topology_meta_ref["checkpoint_index_rows"],
                topology_meta_ref["optimizer_group_count"],
                int(topology_rows_ref[0, 5]),
                topology_meta_ref["param_values"],
                topology_meta_ref["scaling_params"],
                topology_meta_ref["total_params"],
            ],
            dtype=np.int64,
        )
        require(np.array_equal(topology_checked, expected_topology), "assembly topology manifest mismatch")

    checkpoint_path = ROOT / "checkpoint_index_checked_i64.bin"
    if checkpoint_path.exists():
        topology_meta_ref, topology_rows_ref, _ = topology(
            ScheduleConfig(
                name="nanochat_d24_speedrun",
                depth=24,
                target_param_data_ratio=8.0,
                device_batch_size=16,
                world_size=8,
            )
        )
        checkpoint_rows_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
        checkpoint_checked = read_i64(checkpoint_path)
        require(checkpoint_checked.shape == (8,), f"checkpoint index manifest shape mismatch: {checkpoint_checked.shape}")
        expected_checkpoint = np.array(
            [
                topology_meta_ref["checkpoint_index_rows"],
                topology_meta_ref["checkpoint_values"],
                int(checkpoint_rows_ref[0, 4]),
                int(checkpoint_rows_ref[-1, 4]),
                int(checkpoint_rows_ref[-1, 5]),
                int(checkpoint_rows_ref[-1, 4] + checkpoint_rows_ref[-1, 5]),
                topology_meta_ref["param_values"],
                topology_meta_ref["checkpoint_state_count"],
            ],
            dtype=np.int64,
        )
        require(np.array_equal(checkpoint_checked, expected_checkpoint), "assembly checkpoint index mismatch")

    device_slot_path = ROOT / "device_slot_checked_i64.bin"
    if device_slot_path.exists():
        topology_meta_ref, topology_rows_ref, _ = topology(
            ScheduleConfig(
                name="nanochat_d24_speedrun",
                depth=24,
                target_param_data_ratio=8.0,
                device_batch_size=16,
                world_size=8,
            )
        )
        device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
        device_slot_checked = read_i64(device_slot_path)
        require(device_slot_checked.shape == (8,), f"device slot manifest shape mismatch: {device_slot_checked.shape}")
        expected_device_slot = np.array(
            [
                topology_meta_ref["tensor_count"],
                len(DEVICE_SLOT_INDEX_FIELDS),
                int(device_slot_rows_ref[0, 0]),
                int(device_slot_rows_ref[-1, 0]),
                int(device_slot_rows_ref[0, 1]),
                int(device_slot_rows_ref[0, 2]),
                int(device_slot_rows_ref[0, 3]),
                int(device_slot_rows_ref[-1, 4]),
            ],
            dtype=np.int64,
        )
        require(np.array_equal(device_slot_checked, expected_device_slot), "assembly device slot index mismatch")

    allocation_path = ROOT / "allocation_plan_checked_i64.bin"
    if allocation_path.exists():
        topology_meta_ref, topology_rows_ref, _ = topology(
            ScheduleConfig(
                name="nanochat_d24_speedrun",
                depth=24,
                target_param_data_ratio=8.0,
                device_batch_size=16,
                world_size=8,
            )
        )
        checkpoint_rows_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
        device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
        allocation_rows_ref = allocation_plan(
            topology_meta_ref,
            topology_rows_ref,
            checkpoint_rows_ref,
            device_slot_rows_ref,
        )
        allocation_checked = read_i64(allocation_path)
        require(allocation_checked.shape == (8,), f"allocation plan manifest shape mismatch: {allocation_checked.shape}")
        expected_allocation = np.array(
            [
                allocation_rows_ref.shape[0],
                len(ALLOCATION_PLAN_FIELDS),
                int(allocation_rows_ref[0, 4]),
                int(allocation_rows_ref[-1, 4]),
                int(allocation_rows_ref[:, 7].sum()),
                int(allocation_rows_ref[:, 8].sum()),
                int(checkpoint_rows_ref[-1, 4] + checkpoint_rows_ref[-1, 5]),
                topology_meta_ref["tensor_count"],
            ],
            dtype=np.int64,
        )
        require(np.array_equal(allocation_checked, expected_allocation), "assembly allocation plan mismatch")

    layer_param_path = ROOT / "layer_param_index_checked_i64.bin"
    if layer_param_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
        topology_meta_ref, topology_rows_ref, _ = topology(config)
        device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
        layer_param_rows_ref = layer_param_index(config, topology_rows_ref, device_slot_rows_ref)
        layer_param_checked = read_i64(layer_param_path)
        require(layer_param_checked.shape == (8,), f"layer param manifest shape mismatch: {layer_param_checked.shape}")
        expected_layer_param = np.array(
            [
                layer_param_rows_ref.shape[0],
                len(LAYER_PARAM_INDEX_FIELDS),
                int(layer_param_rows_ref[:, 2].sum()),
                int(layer_param_rows_ref[0, 3]),
                int(layer_param_rows_ref[-1, 9]),
                int(layer_param_rows_ref[-1, 1]),
                int(layer_param_rows_ref[0, 19]),
                int(layer_param_rows_ref[-1, 20]),
            ],
            dtype=np.int64,
        )
        require(np.array_equal(layer_param_checked, expected_layer_param), "assembly layer param index mismatch")

    activation_path = ROOT / "activation_workspace_plan_checked_i64.bin"
    if activation_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
        i64_ref, _ = schedule(config)
        topology_meta_ref, _, _ = topology(config)
        activation_rows_ref = activation_workspace_plan(config, topology_meta_ref, i64_ref)
        activation_checked = read_i64(activation_path)
        require(activation_checked.shape == (8,), f"activation workspace manifest shape mismatch: {activation_checked.shape}")
        expected_activation = np.array(
            [
                activation_rows_ref.shape[0],
                len(ACTIVATION_WORKSPACE_PLAN_FIELDS),
                int(activation_rows_ref[0, 3]),
                int(activation_rows_ref[-1, 3]),
                int(activation_rows_ref[:, 4].sum()),
                int(activation_rows_ref[:, 5].sum()),
                int(activation_rows_ref[:, 4].max()),
                int((activation_rows_ref[:, 1] == ACTIVATION_SCOPE["saved"]).sum()),
            ],
            dtype=np.int64,
        )
        require(np.array_equal(activation_checked, expected_activation), "assembly activation workspace mismatch")


def main():
    for config in CASES:
        check_case(config)
    check_manifest()
    print("benchmark schedule checks passed")


if __name__ == "__main__":
    main()
