import fcntl
import math
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ACTIVATION_KIND,
    ACTIVATION_SCOPE,
    ACTIVATION_WORKSPACE_PLAN_FIELDS,
    ADAMW_BOUNDED_SAMPLE_VALUES,
    ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES,
    ADAMW_COVERAGE_TRANSITION_SCALAR,
    ADAMW_COVERAGE_LM_HEAD_SAMPLE,
    ADAMW_COVERAGE_VALUE_STREAM_SAMPLE,
    ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE,
    ALLOCATION_PLAN_FIELDS,
    ATTENTION_PROJECTION_FIELDS,
    ATTENTION_OUTPUT_FIELDS,
    ATTENTION_SCORE_FIELDS,
    ATTENTION_VALUE_FIELDS,
    BLOCK_MLP_FIELDS,
    BUFFER_KIND,
    CHECKPOINT_INDEX_FIELDS,
    DEVICE_SLOT_INDEX_FIELDS,
    D24_ADAMW_GRADIENT_COVERAGE_FIELDS,
    D24_ADAMW_CHUNK_PLAN_FIELDS,
    D24_ADAMW_CHUNK_COVERAGE_FIELDS,
    D24_ADAMW_KIND_COVERAGE_FIELDS,
    D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS,
    D24_ADAMW_PLAN_FIELDS,
    D24_DATA_SPLIT_PLAN_FIELDS,
    D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS,
    D24_GRADIENT_CONTRIBUTION_PLAN_FIELDS,
    D24_GRADIENT_REDUCTION_PLAN_FIELDS,
    D24_MICROBATCH_PLAN_FIELDS,
    D24_MUON_GATE_PLAN_FIELDS,
    D24_BACKWARD_PLAN_FIELDS,
    F64_FIELDS,
    FORWARD_RESIDENCY_PLAN_FIELDS,
    GENERATOR_LOCK,
    I64_FIELDS,
    INTERLAYER_PROBE_FIELDS,
    KIND,
    LAYER_PARAM_INDEX_FIELDS,
    LAYER_FORWARD_PLAN_FIELDS,
    LAYER_PROBE_FIELDS,
    OPTIMIZER_ADAMW,
    OPTIMIZER_GROUP_FIELDS,
    OPTIMIZER_MUON,
    OPTIMIZER_SCHEDULE_FIELDS,
    OPTIMIZER_STATE_INDEX_FIELDS,
    PARAMETER_PROBE_FIELDS,
    PARAMETER_STAGE_PLAN_FIELDS,
    RUNTIME_POLICY_FIELDS,
    RUNTIME_POLICY_TIERS,
    ROTARY_QK_FIELDS,
    selected_schedule_cases,
    TOPOLOGY_META_FIELDS,
    TOPOLOGY_ROW_FIELDS,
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
    d24_backward_plan,
    d24_adamw_gradient_reduction_plan,
    d24_adamw_gradient_coverage_plan,
    d24_adamw_chunk_plan,
    d24_adamw_chunk_coverage_plan,
    d24_adamw_kind_coverage_plan,
    d24_adamw_kind_coverage_report,
    d24_adamw_plan,
    d24_data_split_plan,
    d24_gradient_contribution_materialization_plan,
    d24_gradient_contribution_materialization_report,
    d24_gradient_contribution_plan,
    d24_gradient_reduction_plan,
    d24_microbatch_plan,
    d24_muon_gate_plan,
    d24_muon_matrix_plan,
    forward_residency_plan,
    frontier_parameter_stream_plan,
    has_value_embed,
    interlayer_probe,
    interlayer_x0_seed,
    layer_param_index,
    layer_forward_plan,
    layer_probe,
    layer_windows,
    lm_head_probe_weights,
    mlp_fc_probe_weights,
    mlp_proj_probe_weights,
    optimizer_group_index,
    optimizer_schedule,
    optimizer_state_index,
    parameter_probe,
    parameter_stage_plan,
    runtime_policy,
    rmsnorm_probe_seeds,
    rotary_qk_probe,
    rotary_qk_trig,
    schedule,
    topology,
    value_embed_stream_probe,
    value_embed_layer_count,
    value_residual_gate_weights,
    value_residual_probe,
    value_residual_stream_seed,
)


ROOT = Path("tests/benchmark_schedule")


CASES = selected_schedule_cases()


def read_i64(path):
    return np.fromfile(path, dtype=np.int64)


def read_f64(path):
    return np.fromfile(path, dtype=np.float64)


def read_f32(path):
    return np.fromfile(path, dtype=np.float32)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_case(config):
    i64_ref, f64_ref = schedule(config)
    topology_meta_ref, topology_rows_ref, _ = topology(config)
    optimizer_group_ref = optimizer_group_index(config)
    optimizer_schedule_ref = optimizer_schedule(config, i64_ref, f64_ref)
    optimizer_state_ref = optimizer_state_index(topology_rows_ref, optimizer_group_ref)
    checkpoint_index_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
    device_slot_index_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
    allocation_plan_ref = allocation_plan(topology_meta_ref, topology_rows_ref, checkpoint_index_ref, device_slot_index_ref)
    layer_param_index_ref = layer_param_index(config, topology_rows_ref, device_slot_index_ref)
    frontier_stream_ref = frontier_parameter_stream_plan(
        layer_param_index_ref, topology_rows_ref, checkpoint_index_ref
    )
    muon_gate_ref = d24_muon_gate_plan(
        topology_rows_ref, frontier_stream_ref, optimizer_state_ref
    )
    muon_matrix_ref = d24_muon_matrix_plan(
        topology_rows_ref, frontier_stream_ref, optimizer_state_ref
    )
    gradient_reduction_ref = d24_gradient_reduction_plan(frontier_stream_ref, i64_ref)
    gradient_contribution_ref = d24_gradient_contribution_plan(
        i64_ref,
        int(np.max(gradient_reduction_ref[:, 4] + gradient_reduction_ref[:, 6])),
        real=config.real_gradient_contributions,
    )
    gradient_contribution_materialization_ref = (
        d24_gradient_contribution_materialization_plan(
            gradient_reduction_ref,
            gradient_contribution_ref,
            muon_matrix_ref,
        )
    )
    data_split_ref = d24_data_split_plan(i64_ref)
    microbatch_ref = d24_microbatch_plan(i64_ref, eval_windows=config.eval_windows)
    adamw_ref = d24_adamw_plan(
        topology_rows_ref, optimizer_group_ref, optimizer_state_ref
    )
    adamw_gradient_reduction_ref = d24_adamw_gradient_reduction_plan(
        adamw_ref, i64_ref
    )
    adamw_gradient_coverage_ref = d24_adamw_gradient_coverage_plan(
        adamw_ref, topology_meta_ref, config.bounded_token_rows,
        native_embeddings=config.native_embeddings,
    )
    adamw_chunk_ref = d24_adamw_chunk_plan(adamw_ref)
    adamw_chunk_coverage_ref = d24_adamw_chunk_coverage_plan(
        adamw_chunk_ref,
        adamw_gradient_coverage_ref,
    )
    adamw_kind_coverage_ref = d24_adamw_kind_coverage_plan(
        adamw_gradient_coverage_ref,
        adamw_chunk_coverage_ref,
    )
    activation_workspace_ref = activation_workspace_plan(config, topology_meta_ref, i64_ref)
    i64_path = ROOT / f"{config.name}_schedule_i64.bin"
    f64_path = ROOT / f"{config.name}_schedule_f64.bin"
    topology_meta_path = ROOT / f"{config.name}_topology_meta_i64.bin"
    topology_rows_path = ROOT / f"{config.name}_topology_rows_i64.bin"
    optimizer_group_path = ROOT / f"{config.name}_optimizer_group_index_i64.bin"
    optimizer_schedule_path = ROOT / f"{config.name}_optimizer_schedule_f32.bin"
    optimizer_state_path = ROOT / f"{config.name}_optimizer_state_index_i64.bin"
    muon_gate_path = ROOT / f"{config.name}_muon_gate_plan_i64.bin"
    muon_matrix_path = ROOT / f"{config.name}_muon_matrix_plan_i64.bin"
    gradient_reduction_path = ROOT / f"{config.name}_gradient_reduction_plan_i64.bin"
    gradient_scales_path = ROOT / f"{config.name}_gradient_contribution_scales_f32.bin"
    gradient_contribution_path = (
        ROOT / f"{config.name}_gradient_contribution_plan_i64.bin"
    )
    gradient_contribution_materialization_path = (
        ROOT / f"{config.name}_gradient_contribution_materialization_i64.bin"
    )
    gradient_contribution_materialization_report_path = (
        ROOT / f"{config.name}_gradient_contribution_materialization_report.txt"
    )
    data_split_path = ROOT / f"{config.name}_data_split_plan_i64.bin"
    microbatch_path = ROOT / f"{config.name}_microbatch_plan_i64.bin"
    adamw_plan_path = ROOT / f"{config.name}_adamw_plan_i64.bin"
    adamw_gradient_reduction_path = (
        ROOT / f"{config.name}_adamw_gradient_reduction_plan_i64.bin"
    )
    adamw_gradient_coverage_path = (
        ROOT / f"{config.name}_adamw_gradient_coverage_i64.bin"
    )
    adamw_chunk_path = ROOT / f"{config.name}_adamw_chunk_plan_i64.bin"
    adamw_chunk_coverage_path = (
        ROOT / f"{config.name}_adamw_chunk_coverage_i64.bin"
    )
    adamw_kind_coverage_path = (
        ROOT / f"{config.name}_adamw_kind_coverage_i64.bin"
    )
    adamw_kind_coverage_report_path = (
        ROOT / f"{config.name}_adamw_kind_coverage_report.txt"
    )
    checkpoint_index_path = ROOT / f"{config.name}_checkpoint_index_i64.bin"
    device_slot_index_path = ROOT / f"{config.name}_device_slot_index_i64.bin"
    allocation_plan_path = ROOT / f"{config.name}_allocation_plan_i64.bin"
    layer_param_index_path = ROOT / f"{config.name}_layer_param_index_i64.bin"
    activation_workspace_path = ROOT / f"{config.name}_activation_workspace_plan_i64.bin"
    runtime_policy_path = ROOT / f"{config.name}_runtime_policy_i64.bin"
    parameter_probe_path = ROOT / f"{config.name}_parameter_probe_i64.bin"
    parameter_stage_plan_path = ROOT / f"{config.name}_parameter_stage_plan_i64.bin"
    layer_probe_path = ROOT / f"{config.name}_layer_probe_i64.bin"
    value_stream_path = ROOT / f"{config.name}_value_embed_stream_i64.bin"
    interlayer_path = ROOT / f"{config.name}_interlayer_probe_i64.bin"
    block_transition_path = ROOT / f"{config.name}_block_transition_i64.bin"
    layer3_attention_projection_path = (
        ROOT / f"{config.name}_layer3_attention_projection_i64.bin"
    )
    layer3_value_residual_path = ROOT / f"{config.name}_layer3_value_residual_i64.bin"
    layer3_rotary_qk_path = ROOT / f"{config.name}_layer3_rotary_qk_i64.bin"
    layer3_attention_score_path = (
        ROOT / f"{config.name}_layer3_attention_score_i64.bin"
    )
    layer3_attention_value_path = (
        ROOT / f"{config.name}_layer3_attention_value_i64.bin"
    )
    layer3_attention_output_path = (
        ROOT / f"{config.name}_layer3_attention_output_i64.bin"
    )
    layer3_block_mlp_path = ROOT / f"{config.name}_layer3_block_mlp_i64.bin"
    layer_forward_plan_path = ROOT / f"{config.name}_layer_forward_plan_i64.bin"
    layer_forward_probe_plan_path = (
        ROOT / f"{config.name}_layer_forward_probe_plan_i64.bin"
    )
    forward_residency_plan_path = (
        ROOT / f"{config.name}_forward_residency_plan_i64.bin"
    )
    backward_plan_path = ROOT / f"{config.name}_backward_plan_i64.bin"
    attention_projection_path = ROOT / f"{config.name}_attention_projection_i64.bin"
    rotary_qk_path = ROOT / f"{config.name}_rotary_qk_i64.bin"
    attention_score_path = ROOT / f"{config.name}_attention_score_i64.bin"
    attention_value_path = ROOT / f"{config.name}_attention_value_i64.bin"
    attention_output_path = ROOT / f"{config.name}_attention_output_i64.bin"
    block_mlp_path = ROOT / f"{config.name}_block_mlp_i64.bin"
    fields_path = ROOT / f"{config.name}_schedule_fields.txt"

    require(fields_path.exists(), f"missing field dump: {fields_path}")
    i64 = read_i64(i64_path)
    f64 = read_f64(f64_path)
    topology_meta = read_i64(topology_meta_path)
    topology_rows = read_i64(topology_rows_path).reshape(-1, len(TOPOLOGY_ROW_FIELDS))
    optimizer_group_rows = read_i64(optimizer_group_path).reshape(
        -1, len(OPTIMIZER_GROUP_FIELDS)
    )
    optimizer_schedule_rows = read_f32(optimizer_schedule_path).reshape(
        i64_ref["num_iterations"], optimizer_group_ref.shape[0], len(OPTIMIZER_SCHEDULE_FIELDS)
    )
    optimizer_state_rows = read_i64(optimizer_state_path).reshape(
        -1, len(OPTIMIZER_STATE_INDEX_FIELDS)
    )
    muon_gate_rows = read_i64(muon_gate_path).reshape(
        -1, len(D24_MUON_GATE_PLAN_FIELDS)
    )
    muon_matrix_rows = read_i64(muon_matrix_path).reshape(
        -1, len(D24_MUON_GATE_PLAN_FIELDS)
    )
    gradient_reduction_rows = read_i64(gradient_reduction_path).reshape(
        -1, len(D24_GRADIENT_REDUCTION_PLAN_FIELDS)
    )
    gradient_scales = read_f32(gradient_scales_path)
    gradient_contribution_rows = read_i64(gradient_contribution_path).reshape(
        -1, len(D24_GRADIENT_CONTRIBUTION_PLAN_FIELDS)
    )
    gradient_contribution_materialization_rows = read_i64(
        gradient_contribution_materialization_path
    ).reshape(-1, len(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS))
    data_split_rows = read_i64(data_split_path).reshape(
        -1, len(D24_DATA_SPLIT_PLAN_FIELDS)
    )
    microbatch_rows = read_i64(microbatch_path).reshape(
        -1, len(D24_MICROBATCH_PLAN_FIELDS)
    )
    adamw_rows = read_i64(adamw_plan_path).reshape(-1, len(D24_ADAMW_PLAN_FIELDS))
    adamw_gradient_reduction_rows = read_i64(adamw_gradient_reduction_path).reshape(
        -1, len(D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS)
    )
    adamw_gradient_coverage_rows = read_i64(adamw_gradient_coverage_path).reshape(
        -1, len(D24_ADAMW_GRADIENT_COVERAGE_FIELDS)
    )
    adamw_chunk_rows = read_i64(adamw_chunk_path).reshape(
        -1, len(D24_ADAMW_CHUNK_PLAN_FIELDS)
    )
    adamw_chunk_coverage_rows = read_i64(adamw_chunk_coverage_path).reshape(
        -1, len(D24_ADAMW_CHUNK_COVERAGE_FIELDS)
    )
    adamw_kind_coverage_rows = read_i64(adamw_kind_coverage_path).reshape(
        -1, len(D24_ADAMW_KIND_COVERAGE_FIELDS)
    )
    checkpoint_rows = read_i64(checkpoint_index_path).reshape(-1, len(CHECKPOINT_INDEX_FIELDS))
    device_slot_rows = read_i64(device_slot_index_path).reshape(-1, len(DEVICE_SLOT_INDEX_FIELDS))
    allocation_rows = read_i64(allocation_plan_path).reshape(-1, len(ALLOCATION_PLAN_FIELDS))
    layer_param_rows = read_i64(layer_param_index_path).reshape(-1, len(LAYER_PARAM_INDEX_FIELDS))
    activation_rows = read_i64(activation_workspace_path).reshape(-1, len(ACTIVATION_WORKSPACE_PLAN_FIELDS))
    policy = read_i64(runtime_policy_path).reshape(-1, len(RUNTIME_POLICY_FIELDS))
    probe = read_i64(parameter_probe_path)
    stage_plan = read_i64(parameter_stage_plan_path).reshape(-1, len(PARAMETER_STAGE_PLAN_FIELDS))
    layer_probe_row = read_i64(layer_probe_path)
    value_stream_row = read_i64(value_stream_path)
    interlayer_row = read_i64(interlayer_path)
    block_transition_row = read_i64(block_transition_path)
    layer3_attention_projection_row = read_i64(layer3_attention_projection_path)
    layer3_value_residual_row = read_i64(layer3_value_residual_path)
    layer3_rotary_qk_row = read_i64(layer3_rotary_qk_path)
    layer3_attention_score_row = read_i64(layer3_attention_score_path)
    layer3_attention_value_row = read_i64(layer3_attention_value_path)
    layer3_attention_output_row = read_i64(layer3_attention_output_path)
    layer3_block_mlp_row = read_i64(layer3_block_mlp_path)
    layer_forward_rows = read_i64(layer_forward_plan_path).reshape(
        -1, len(LAYER_FORWARD_PLAN_FIELDS)
    )
    layer_forward_probe_rows = read_i64(layer_forward_probe_plan_path).reshape(
        -1, len(LAYER_FORWARD_PLAN_FIELDS)
    )
    forward_residency_rows = read_i64(forward_residency_plan_path).reshape(
        -1, len(FORWARD_RESIDENCY_PLAN_FIELDS)
    )
    backward_rows = read_i64(backward_plan_path).reshape(
        -1, len(D24_BACKWARD_PLAN_FIELDS)
    )
    attention_projection_row = read_i64(attention_projection_path)
    rotary_qk_row = read_i64(rotary_qk_path)
    attention_score_row = read_i64(attention_score_path)
    attention_value_row = read_i64(attention_value_path)
    attention_output_row = read_i64(attention_output_path)
    block_mlp_row = read_i64(block_mlp_path)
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
    require(
        policy.shape == (len(RUNTIME_POLICY_TIERS), len(RUNTIME_POLICY_FIELDS)),
        f"{runtime_policy_path} shape mismatch: {policy.shape}",
    )
    require(probe.shape == (len(PARAMETER_PROBE_FIELDS),), f"{parameter_probe_path} shape mismatch: {probe.shape}")
    require(stage_plan.shape[1] == len(PARAMETER_STAGE_PLAN_FIELDS), f"{parameter_stage_plan_path} shape mismatch: {stage_plan.shape}")
    require(layer_probe_row.shape == (len(LAYER_PROBE_FIELDS),), f"{layer_probe_path} shape mismatch: {layer_probe_row.shape}")
    require(
        value_stream_row.shape == (len(VALUE_EMBED_STREAM_FIELDS),),
        f"{value_stream_path} shape mismatch: {value_stream_row.shape}",
    )
    require(
        interlayer_row.shape == (len(INTERLAYER_PROBE_FIELDS),),
        f"{interlayer_path} shape mismatch: {interlayer_row.shape}",
    )
    require(
        block_transition_row.shape == (len(INTERLAYER_PROBE_FIELDS),),
        f"{block_transition_path} shape mismatch: {block_transition_row.shape}",
    )
    require(
        layer3_attention_projection_row.shape == (len(ATTENTION_PROJECTION_FIELDS),),
        f"{layer3_attention_projection_path} shape mismatch: {layer3_attention_projection_row.shape}",
    )
    require(
        layer3_value_residual_row.shape == (len(VALUE_RESIDUAL_FIELDS),),
        f"{layer3_value_residual_path} shape mismatch: {layer3_value_residual_row.shape}",
    )
    require(
        layer3_rotary_qk_row.shape == (len(ROTARY_QK_FIELDS),),
        f"{layer3_rotary_qk_path} shape mismatch: {layer3_rotary_qk_row.shape}",
    )
    require(
        layer3_attention_score_row.shape == (len(ATTENTION_SCORE_FIELDS),),
        f"{layer3_attention_score_path} shape mismatch: {layer3_attention_score_row.shape}",
    )
    require(
        layer3_attention_value_row.shape == (len(ATTENTION_VALUE_FIELDS),),
        f"{layer3_attention_value_path} shape mismatch: {layer3_attention_value_row.shape}",
    )
    require(
        layer3_attention_output_row.shape == (len(ATTENTION_OUTPUT_FIELDS),),
        f"{layer3_attention_output_path} shape mismatch: {layer3_attention_output_row.shape}",
    )
    require(
        layer3_block_mlp_row.shape == (len(BLOCK_MLP_FIELDS),),
        f"{layer3_block_mlp_path} shape mismatch: {layer3_block_mlp_row.shape}",
    )
    require(
        layer_forward_rows.shape == (config.depth, len(LAYER_FORWARD_PLAN_FIELDS)),
        f"{layer_forward_plan_path} shape mismatch: {layer_forward_rows.shape}",
    )
    require(
        layer_forward_probe_rows.shape == (2, len(LAYER_FORWARD_PLAN_FIELDS)),
        f"{layer_forward_probe_plan_path} shape mismatch: {layer_forward_probe_rows.shape}",
    )
    require(
        forward_residency_rows.shape
        == (config.depth, len(FORWARD_RESIDENCY_PLAN_FIELDS)),
        f"{forward_residency_plan_path} shape mismatch: {forward_residency_rows.shape}",
    )
    require(
        attention_projection_row.shape == (len(ATTENTION_PROJECTION_FIELDS),),
        f"{attention_projection_path} shape mismatch: {attention_projection_row.shape}",
    )
    require(
        rotary_qk_row.shape == (len(ROTARY_QK_FIELDS),),
        f"{rotary_qk_path} shape mismatch: {rotary_qk_row.shape}",
    )
    require(
        attention_score_row.shape == (len(ATTENTION_SCORE_FIELDS),),
        f"{attention_score_path} shape mismatch: {attention_score_row.shape}",
    )
    require(
        attention_value_row.shape == (len(ATTENTION_VALUE_FIELDS),),
        f"{attention_value_path} shape mismatch: {attention_value_row.shape}",
    )
    require(
        attention_output_row.shape == (len(ATTENTION_OUTPUT_FIELDS),),
        f"{attention_output_path} shape mismatch: {attention_output_row.shape}",
    )
    require(
        block_mlp_row.shape == (len(BLOCK_MLP_FIELDS),),
        f"{block_mlp_path} shape mismatch: {block_mlp_row.shape}",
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
    require(
        np.array_equal(optimizer_group_rows, optimizer_group_ref),
        f"{config.name} optimizer group index mismatch",
    )
    require(
        np.array_equal(optimizer_schedule_rows, optimizer_schedule_ref),
        f"{config.name} optimizer schedule mismatch",
    )
    require(
        np.array_equal(optimizer_state_rows, optimizer_state_ref),
        f"{config.name} optimizer state index mismatch",
    )
    require(
        np.array_equal(muon_gate_rows, muon_gate_ref),
        f"{config.name} Muon gate plan mismatch",
    )
    require(
        np.array_equal(muon_matrix_rows, muon_matrix_ref),
        f"{config.name} Muon matrix plan mismatch",
    )
    require(
        np.array_equal(gradient_reduction_rows, gradient_reduction_ref),
        f"{config.name} gradient reduction plan mismatch",
    )
    require(
        np.array_equal(gradient_contribution_rows, gradient_contribution_ref),
        f"{config.name} gradient contribution plan mismatch",
    )
    require(
        np.array_equal(
            gradient_contribution_materialization_rows,
            gradient_contribution_materialization_ref,
        ),
        f"{config.name} gradient contribution materialization mismatch",
    )
    require(
        gradient_contribution_materialization_report_path.read_text(encoding="utf-8")
        == d24_gradient_contribution_materialization_report(
            gradient_contribution_materialization_ref
        ),
        f"{config.name} gradient contribution materialization report mismatch",
    )
    require(
        data_split_rows.shape == data_split_ref.shape,
        f"{config.name} data split plan shape mismatch: {data_split_rows.shape}",
    )
    require(
        microbatch_rows.shape == microbatch_ref.shape,
        f"{config.name} microbatch plan shape mismatch: {microbatch_rows.shape}",
    )
    require(
        np.array_equal(data_split_rows, data_split_ref),
        f"{config.name} data split plan mismatch",
    )
    require(
        np.array_equal(microbatch_rows, microbatch_ref),
        f"{config.name} microbatch plan mismatch",
    )
    contribution_count = i64_ref["grad_accum_steps"] * i64_ref["world_size"]
    if config.real_gradient_contributions:
        expected_scales = np.ones(contribution_count, dtype=np.float32)
    else:
        expected_scales = (
            np.arange(contribution_count, dtype=np.float32)
            + np.float32(contribution_count / 2)
        ) / np.float32(contribution_count)
    require(
        np.array_equal(gradient_scales, expected_scales),
        f"{config.name} gradient contribution scales mismatch",
    )
    contribution_scale_bits = gradient_contribution_rows[:, 6].astype(np.uint32)
    require(
        np.array_equal(contribution_scale_bits.view(np.float32), gradient_scales),
        f"{config.name} contribution manifest scale bits mismatch",
    )
    require(
        np.array_equal(adamw_rows, adamw_ref),
        f"{config.name} AdamW plan mismatch",
    )
    require(
        np.array_equal(adamw_gradient_reduction_rows, adamw_gradient_reduction_ref),
        f"{config.name} AdamW gradient reduction plan mismatch",
    )
    require(
        np.array_equal(adamw_gradient_coverage_rows, adamw_gradient_coverage_ref),
        f"{config.name} AdamW gradient coverage manifest mismatch",
    )
    require(
        np.array_equal(adamw_chunk_rows, adamw_chunk_ref),
        f"{config.name} AdamW chunk plan mismatch",
    )
    require(
        np.array_equal(adamw_chunk_coverage_rows, adamw_chunk_coverage_ref),
        f"{config.name} AdamW chunk coverage mismatch",
    )
    require(
        np.array_equal(adamw_kind_coverage_rows, adamw_kind_coverage_ref),
        f"{config.name} AdamW kind coverage mismatch",
    )
    require(
        adamw_kind_coverage_report_path.read_text(encoding="utf-8")
        == d24_adamw_kind_coverage_report(adamw_kind_coverage_ref),
        f"{config.name} AdamW kind coverage report mismatch",
    )
    coverage_field = {
        name: idx for idx, name in enumerate(D24_ADAMW_GRADIENT_COVERAGE_FIELDS)
    }
    coverage_kind_col = coverage_field["coverage_kind"]
    kind_col = coverage_field["kind_id"]
    value_col = coverage_field["value_count"]
    real_col = coverage_field["real_value_count"]
    zero_col = coverage_field["zero_value_count"]
    source_count_col = coverage_field["source_value_count"]
    layer_col = coverage_field["layer_idx"]
    source_column_col = coverage_field["source_column"]
    transition_mask = np.isin(
        adamw_gradient_coverage_rows[:, kind_col],
        [KIND["resid_lambdas"], KIND["x0_lambdas"]],
    )
    x0_sample_mask = (
        adamw_gradient_coverage_rows[:, coverage_kind_col]
        == ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE
    )
    lm_head_sample_mask = (
        adamw_gradient_coverage_rows[:, coverage_kind_col]
        == ADAMW_COVERAGE_LM_HEAD_SAMPLE
    )
    value_stream_mask = (
        adamw_gradient_coverage_rows[:, coverage_kind_col]
        == ADAMW_COVERAGE_VALUE_STREAM_SAMPLE
    )
    x0_sample_rows = adamw_gradient_coverage_rows[x0_sample_mask]
    lm_head_sample_rows = adamw_gradient_coverage_rows[lm_head_sample_mask]
    value_stream_rows = adamw_gradient_coverage_rows[value_stream_mask]
    expected_bounded_sample_values = (
        int(config.bounded_token_rows) * int(i64_ref["model_dim"])
    )
    if config.native_embeddings:
        expected_bounded_sample_values = int(i64_ref["padded_vocab_size"]) * int(i64_ref["model_dim"])
    require(
        x0_sample_rows.shape[0] == 1
        and int(x0_sample_rows[0, kind_col]) == KIND["wte"]
        and int(x0_sample_rows[0, source_count_col]) == expected_bounded_sample_values,
        f"{config.name} AdamW WTE real-sample coverage mismatch",
    )
    lm_head_sample_ok = False
    if lm_head_sample_rows.shape[0] == 1:
        lm_head_sample_row = lm_head_sample_rows[0]
        expected_lm_head_sample_values = min(
            ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES,
            int(lm_head_sample_row[value_col]),
        )
        lm_head_sample_ok = (
            int(lm_head_sample_row[kind_col]) == KIND["lm_head"]
            and int(lm_head_sample_row[real_col]) == expected_lm_head_sample_values
            and int(lm_head_sample_row[source_count_col])
            == expected_lm_head_sample_values
        )
    require(
        lm_head_sample_ok,
        f"{config.name} AdamW lm-head real-sample coverage mismatch",
    )
    value_embed_rows = adamw_gradient_coverage_rows[
        adamw_gradient_coverage_rows[:, kind_col] == KIND["value_embed"]
    ]
    require(
        value_stream_rows.shape[0] == value_embed_rows.shape[0]
        and value_stream_rows.shape[0] == value_embed_layer_count(config.depth)
        and np.all(value_stream_rows[:, kind_col] == KIND["value_embed"])
        and np.all(
            value_stream_rows[:, source_count_col] == expected_bounded_sample_values
        )
        and np.array_equal(
            value_stream_rows[:, source_column_col], value_stream_rows[:, layer_col]
        ),
        f"{config.name} AdamW value-stream real-sample coverage mismatch",
    )
    require(
        int(np.sum(transition_mask)) == 2
        and np.all(
            adamw_gradient_coverage_rows[transition_mask, coverage_kind_col]
            == ADAMW_COVERAGE_TRANSITION_SCALAR
        )
        and np.all(adamw_gradient_coverage_rows[transition_mask, real_col] == config.depth - 1)
        and np.all(adamw_gradient_coverage_rows[transition_mask, zero_col] == 1),
        f"{config.name} AdamW transition-scalar coverage mismatch",
    )
    adamw_group_ids = {
        int(row[0]) for row in optimizer_group_ref if int(row[1]) == OPTIMIZER_ADAMW
    }
    adamw_topology = topology_rows_ref[
        np.isin(topology_rows_ref[:, 3], list(adamw_group_ids))
    ]
    require(
        adamw_rows.shape[0] == adamw_topology.shape[0]
        and int(np.sum(adamw_rows[:, 9])) == int(np.sum(adamw_topology[:, 5])),
        f"{config.name} AdamW plan coverage mismatch",
    )
    require(
        optimizer_state_rows.shape[0] == topology_rows.shape[0] * 3,
        f"{config.name} optimizer state row count mismatch",
    )
    require(
        np.array_equal(
            optimizer_state_rows[1:, 3],
            optimizer_state_rows[:-1, 3] + optimizer_state_rows[:-1, 4],
        ),
        f"{config.name} optimizer state offsets are not contiguous",
    )
    state2_rows = optimizer_state_rows[optimizer_state_rows[:, 1] == 2]
    for row in state2_rows:
        _, _, topology_row, _, count, _, _, group_id, dim0, dim1 = row.tolist()
        optimizer_kind = optimizer_group_rows[group_id, 1]
        expected_count = (
            max(dim0, dim1) if optimizer_kind == OPTIMIZER_MUON else topology_rows[topology_row, 5]
        )
        require(count == expected_count, f"{config.name} optimizer second-state count mismatch")
    require(
        np.array_equal(optimizer_group_rows[:, 0], np.arange(optimizer_group_rows.shape[0])),
        f"{config.name} optimizer group IDs are not contiguous",
    )
    require(
        np.all(optimizer_group_rows[:6, 1] == OPTIMIZER_ADAMW),
        f"{config.name} AdamW optimizer groups mismatch",
    )
    require(
        np.all(optimizer_group_rows[6:, 1] == OPTIMIZER_MUON),
        f"{config.name} Muon optimizer groups mismatch",
    )
    require(
        np.array_equal(
            np.unique(topology_rows[:, 3]), optimizer_group_rows[:, 0]
        ),
        f"{config.name} topology optimizer groups mismatch",
    )
    require(np.array_equal(device_slot_rows, device_slot_index_ref), f"{config.name} device slot index mismatch")
    require(np.array_equal(allocation_rows, allocation_plan_ref), f"{config.name} allocation plan mismatch")
    require(np.array_equal(layer_param_rows, layer_param_index_ref), f"{config.name} layer param index mismatch")
    require(np.array_equal(activation_rows, activation_workspace_ref), f"{config.name} activation workspace mismatch")
    policy_ref = runtime_policy(allocation_plan_ref, activation_workspace_ref)
    require(np.array_equal(policy, policy_ref), f"{config.name} runtime policy mismatch")
    probe_ref = parameter_probe(topology_rows_ref, checkpoint_index_ref, allocation_plan_ref)
    require(np.array_equal(probe, probe_ref), f"{config.name} parameter probe mismatch")
    stage_plan_ref = parameter_stage_plan(topology_rows_ref, checkpoint_index_ref, allocation_plan_ref)
    require(np.array_equal(stage_plan, stage_plan_ref), f"{config.name} parameter stage plan mismatch")
    layer_probe_ref = layer_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        allocation_plan_ref,
        activation_workspace_ref,
        stage_plan_ref,
    )
    value_stream_ref = value_embed_stream_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        layer_probe_ref,
        token_rows=config.bounded_token_rows,
    )
    interlayer_ref, resid_scalar_ref, x0_scalar_ref = interlayer_probe(
        topology_meta_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        device_slot_index_ref,
        activation_workspace_ref,
        token_rows=config.bounded_token_rows,
    )
    block_transition_ref, _, _ = block_transition_probe(
        topology_meta_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        device_slot_index_ref,
        activation_workspace_ref,
        source_layer_idx=2,
        token_rows=config.bounded_token_rows,
    )
    layer3_attention_projection_ref = attention_projection_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        block_transition_ref,
    )
    layer3_value_residual_ref = value_residual_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        layer3_attention_projection_ref,
    )
    layer3_rotary_qk_ref = rotary_qk_probe(
        topology_meta_ref, layer3_attention_projection_ref
    )
    layer3_attention_score_ref = attention_score_probe(
        layer_param_index_ref, activation_workspace_ref, layer3_rotary_qk_ref
    )
    layer3_attention_value_ref = attention_value_probe(
        activation_workspace_ref,
        layer3_attention_projection_ref,
        layer3_attention_score_ref,
    )
    layer3_attention_output_ref = attention_output_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        layer3_attention_value_ref,
    )
    layer3_block_mlp_ref = block_mlp_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        layer3_attention_output_ref,
    )
    attention_projection_ref = attention_projection_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        interlayer_ref,
    )
    rotary_qk_ref = rotary_qk_probe(topology_meta_ref, attention_projection_ref)
    attention_score_ref = attention_score_probe(
        layer_param_index_ref, activation_workspace_ref, rotary_qk_ref
    )
    attention_value_ref = attention_value_probe(
        activation_workspace_ref, attention_projection_ref, attention_score_ref
    )
    attention_output_ref = attention_output_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        attention_value_ref,
    )
    block_mlp_ref = block_mlp_probe(
        topology_meta_ref,
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        activation_workspace_ref,
        attention_output_ref,
    )
    layer_forward_probe_ref = layer_forward_plan(
        layer_param_index_ref,
        activation_workspace_ref,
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
        layer_param_index_ref,
        topology_rows_ref,
        checkpoint_index_ref,
        device_slot_index_ref,
        activation_workspace_ref,
        token_rows=config.bounded_token_rows,
    )
    forward_residency_ref = forward_residency_plan(
        layer_forward_ref, topology_rows_ref
    )
    backward_ref = d24_backward_plan(
        layer_param_index_ref, device_slot_index_ref, layer_forward_ref
    )
    require(np.array_equal(layer_probe_row, layer_probe_ref), f"{config.name} layer probe mismatch")
    require(np.array_equal(value_stream_row, value_stream_ref), f"{config.name} value stream mismatch")
    require(np.array_equal(interlayer_row, interlayer_ref), f"{config.name} inter-layer probe mismatch")
    require(
        np.array_equal(block_transition_row, block_transition_ref),
        f"{config.name} block transition mismatch",
    )
    require(
        np.array_equal(
            layer3_attention_projection_row, layer3_attention_projection_ref
        ),
        f"{config.name} layer-3 attention projection mismatch",
    )
    require(
        np.array_equal(layer3_value_residual_row, layer3_value_residual_ref),
        f"{config.name} layer-3 value residual mismatch",
    )
    require(
        np.array_equal(layer3_rotary_qk_row, layer3_rotary_qk_ref),
        f"{config.name} layer-3 rotary Q/K mismatch",
    )
    require(
        np.array_equal(layer3_attention_score_row, layer3_attention_score_ref),
        f"{config.name} layer-3 attention score mismatch",
    )
    require(
        np.array_equal(layer3_attention_value_row, layer3_attention_value_ref),
        f"{config.name} layer-3 attention value mismatch",
    )
    require(
        np.array_equal(layer3_attention_output_row, layer3_attention_output_ref),
        f"{config.name} layer-3 attention output mismatch",
    )
    require(
        np.array_equal(layer3_block_mlp_row, layer3_block_mlp_ref),
        f"{config.name} layer-3 block MLP mismatch",
    )
    require(
        np.array_equal(layer_forward_rows, layer_forward_ref),
        f"{config.name} layer forward plan mismatch",
    )
    require(
        np.array_equal(layer_forward_probe_rows, layer_forward_probe_ref),
        f"{config.name} layer forward probe plan mismatch",
    )
    require(
        np.array_equal(forward_residency_rows, forward_residency_ref),
        f"{config.name} forward residency plan mismatch",
    )
    require(
        np.array_equal(backward_rows, backward_ref),
        f"{config.name} backward plan mismatch",
    )
    require(
        np.unique(forward_residency_rows[:, 26]).shape == (1,),
        f"{config.name} parameter frontier capacity is not constant",
    )
    require(
        np.unique(forward_residency_rows[:, 28]).shape == (1,),
        f"{config.name} total frontier capacity is not constant",
    )
    require(
        np.array_equal(layer_forward_rows[:, 2], np.arange(config.depth)),
        f"{config.name} layer forward plan layers mismatch",
    )
    require(
        np.array_equal(layer_forward_rows[:, 4], layer_param_index_ref[:, 1]),
        f"{config.name} layer forward window mismatch",
    )
    require(
        np.array_equal(layer_forward_rows[:, 5], layer_param_index_ref[:, 2]),
        f"{config.name} layer forward value branches mismatch",
    )
    require(
        np.array_equal(
            layer_forward_rows[:, -1],
            np.where(layer_param_index_ref[:, 2] == 1, 0xFF, 0xFB),
        ),
        f"{config.name} layer forward stage masks mismatch",
    )
    layer3_gate_seed = np.fromfile(
        ROOT / f"{config.name}_layer3_value_gate_seed_f32.bin", dtype=np.float32
    )
    expected_layer3_gate_seed = value_residual_gate_weights(topology_meta_ref)
    require(
        layer3_gate_seed.shape == (layer3_value_residual_ref[6],),
        f"{config.name} layer-3 gate seed shape mismatch",
    )
    require(
        np.array_equal(layer3_gate_seed, expected_layer3_gate_seed.reshape(-1)),
        f"{config.name} layer-3 gate seed mismatch",
    )
    layer3_stream_seed = np.fromfile(
        ROOT / f"{config.name}_layer3_value_stream_seed_f32.bin", dtype=np.float32
    )
    expected_layer3_stream_seed = value_residual_stream_seed(
        topology_meta_ref, int(layer3_value_residual_ref[20])
    )
    require(
        layer3_stream_seed.shape == (layer3_value_residual_ref[24],),
        f"{config.name} layer-3 value stream seed shape mismatch",
    )
    require(
        np.array_equal(
            layer3_stream_seed, expected_layer3_stream_seed.reshape(-1)
        ),
        f"{config.name} layer-3 value stream seed mismatch",
    )
    lm_head_seed = np.fromfile(
        ROOT / f"{config.name}_lm_head_seed_f32.bin", dtype=np.float32
    )
    expected_lm_head_seed = lm_head_probe_weights(topology_meta_ref)
    require(
        lm_head_seed.shape == expected_lm_head_seed.reshape(-1).shape,
        f"{config.name} lm-head seed shape mismatch",
    )
    require(
        np.array_equal(lm_head_seed, expected_lm_head_seed.reshape(-1)),
        f"{config.name} lm-head seed mismatch",
    )
    require(
        np.array_equal(attention_projection_row, attention_projection_ref),
        f"{config.name} attention projection mismatch",
    )
    require(np.array_equal(rotary_qk_row, rotary_qk_ref), f"{config.name} rotary Q/K mismatch")
    require(
        np.array_equal(attention_score_row, attention_score_ref),
        f"{config.name} attention score mismatch",
    )
    require(
        np.array_equal(attention_value_row, attention_value_ref),
        f"{config.name} attention value mismatch",
    )
    require(
        np.array_equal(attention_output_row, attention_output_ref),
        f"{config.name} attention output mismatch",
    )
    require(np.array_equal(block_mlp_row, block_mlp_ref), f"{config.name} block MLP mismatch")

    values = dict(zip(I64_FIELDS, i64.tolist()))
    floats = dict(zip(F64_FIELDS, f64.tolist()))
    topology_values = dict(zip(TOPOLOGY_META_FIELDS, topology_meta.tolist()))
    world_tokens = values["device_batch_size"] * values["seq_len"] * values["world_size"]
    require(values["total_batch_size"] & (values["total_batch_size"] - 1) == 0, "batch is not power of two")
    require(values["total_batch_size"] % world_tokens == 0, "batch is not divisible by world microbatch")
    require(values["grad_accum_steps"] == values["total_batch_size"] // world_tokens, "bad grad_accum_steps")
    require(values["eval_steps"] == values["eval_tokens"] // world_tokens, "bad eval_steps")
    require(values["total_tokens"] == values["num_iterations"] * values["total_batch_size"], "bad total_tokens")
    train_split = data_split_rows[data_split_rows[:, 0] == 0][0]
    val_split = data_split_rows[data_split_rows[:, 0] == 1][0]
    microbatch_tokens = values["device_batch_size"] * values["seq_len"]
    require(train_split[1] == 0, "train stream must start at offset 0")
    require(train_split[2] == values["total_tokens"] + 1, "bad train stream token count")
    require(train_split[3] == values["total_tokens"], "bad train consumed token count")
    require(val_split[1] == train_split[2], "validation stream must follow train stream")
    require(val_split[2] == values["eval_steps"] * world_tokens + 1, "bad validation stream token count")
    require(val_split[3] == values["eval_steps"] * world_tokens, "bad validation consumed token count")
    require(train_split[7] == values["total_batch_size"], "bad train global batch token count")
    require(val_split[7] == world_tokens, "bad validation batch token count")
    require(train_split[8] == values["num_iterations"], "bad train step count")
    require(val_split[8] == values["eval_steps"], "bad validation step count")
    require(np.all(microbatch_rows[:, 1] == np.arange(microbatch_rows.shape[0])), "bad microbatch ordinals")
    require(np.all(microbatch_rows[:, 6] == microbatch_rows[:, 5] + 1), "targets are not next-token shifted")
    require(np.all(microbatch_rows[:, 7] == microbatch_tokens), "bad microbatch token count")
    require(np.all(microbatch_rows[:, 9] == values["device_batch_size"]), "bad microbatch sequence count")
    require(np.all(microbatch_rows[:, 10] == values["seq_len"]), "bad microbatch seq_len")
    train_microbatches = microbatch_rows[microbatch_rows[:, 0] == 0]
    val_microbatches = microbatch_rows[microbatch_rows[:, 0] == 1]
    require(train_microbatches.shape[0] == values["grad_accum_steps"] * values["world_size"], "bad train microbatch row count")
    expected_val_rows = config.eval_windows if config.eval_windows > 0 else values["world_size"]
    require(val_microbatches.shape[0] == expected_val_rows, "bad validation microbatch row count")
    require(
        np.array_equal(train_microbatches[:, 4], np.arange(train_microbatches.shape[0]) * microbatch_tokens),
        "train microbatch offsets are not contiguous",
    )
    require(
        np.array_equal(val_microbatches[:, 4], np.arange(val_microbatches.shape[0]) * microbatch_tokens),
        "validation microbatch offsets are not contiguous",
    )
    require(np.all(train_microbatches[:, 5] == train_microbatches[:, 4]), "bad train stream offsets")
    require(
        np.all(val_microbatches[:, 5] == val_split[1] + val_microbatches[:, 4]),
        "bad validation stream offsets",
    )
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
    require(np.all(policy[:, 0] == 1), "bad runtime policy version")
    require(np.all(policy[:, 1] > 0), "bad persistent row cap")
    require(np.all(policy[:, 2] > 0), "bad workspace row cap")
    require(np.all(policy[:, 3] > 0), "bad residency cap")
    require(np.all(policy[:, 1] <= policy[:, 3]), "persistent cap exceeds residency cap")
    require(np.all(policy[:, 2] <= policy[:, 3]), "workspace cap exceeds residency cap")
    require(np.all(policy[:, 4] == 1), "runtime policy must require cap to fit free memory")
    require(np.array_equal(policy[:, 5], np.arange(policy.shape[0])), "bad runtime policy tier ids")
    require(np.all(policy[1:, 3] > policy[:-1, 3]), "runtime policy caps must increase")
    require(np.all(policy[:, 6] == allocation_rows.shape[0]), "bad policy allocation row count")
    require(np.all(policy[:, 7] == activation_rows.shape[0]), "bad policy activation row count")
    probe_values = dict(zip(PARAMETER_PROBE_FIELDS, probe.tolist()))
    require(probe_values["topology_row"] >= 0, "bad parameter probe topology row")
    require(probe_values["param_allocation_row"] >= 0, "bad parameter probe param allocation row")
    require(probe_values["scratch_allocation_row"] >= 0, "bad parameter probe scratch allocation row")
    require(probe_values["param_slot"] % 8 == 0, "bad parameter probe param slot")
    require(probe_values["scratch_slot"] % 8 == 0, "bad parameter probe scratch slot")
    require(probe_values["checkpoint_row"] == probe_values["topology_row"], "bad parameter probe checkpoint row")
    require(probe_values["checkpoint_offset"] == probe_values["param_offset"], "bad parameter probe checkpoint offset")
    require(probe_values["byte_count"] == probe_values["count"] * 4, "bad parameter probe byte count")
    require(0 < probe_values["probe_values"] <= probe_values["count"], "bad parameter probe value count")
    require(stage_plan.shape[0] > 0, "missing parameter stage plan rows")
    require(np.all(stage_plan[:, 3] % 8 == 0), "bad parameter stage param slot")
    require(np.all(stage_plan[:, 4] % 8 == 0), "bad parameter stage scratch slot")
    require(np.array_equal(stage_plan[:, 5], stage_plan[:, 0]), "bad parameter stage checkpoint rows")
    require(np.array_equal(stage_plan[:, 6], stage_plan[:, 7]), "bad parameter stage checkpoint offsets")
    require(np.array_equal(stage_plan[:, 9], stage_plan[:, 8] * 4), "bad parameter stage byte counts")
    require(np.all((stage_plan[:, 14] > 0) & (stage_plan[:, 14] <= stage_plan[:, 8])), "bad parameter stage probe counts")
    layer_probe_values = dict(zip(LAYER_PROBE_FIELDS, layer_probe_row.tolist()))
    require(layer_probe_values["layer_idx"] >= 0, "bad layer probe layer")
    require(layer_probe_values["topology_row"] == int(stage_plan[layer_probe_values["stage_plan_row"], 0]), "layer probe stage row mismatch")
    require(layer_probe_values["param_slot"] == int(stage_plan[layer_probe_values["stage_plan_row"], 3]), "layer probe param slot mismatch")
    require(layer_probe_values["scratch_slot"] == int(stage_plan[layer_probe_values["stage_plan_row"], 4]), "layer probe scratch slot mismatch")
    require(
        0 <= layer_probe_values["activation_workspace_row"] < activation_rows.shape[0],
        "bad layer probe activation row",
    )
    require(
        layer_probe_values["activation_slot"] == int(activation_rows[layer_probe_values["activation_workspace_row"], 3]),
        "layer probe activation slot mismatch",
    )
    require(
        int(activation_rows[layer_probe_values["activation_workspace_row"], 0]) == 4
        and int(activation_rows[layer_probe_values["activation_workspace_row"], 1]) == 1
        and int(activation_rows[layer_probe_values["activation_workspace_row"], 2]) == layer_probe_values["layer_idx"],
        "layer probe activation row should be saved hidden for the probed layer",
    )
    require(layer_probe_values["byte_count"] == layer_probe_values["count"] * 4, "bad layer probe byte count")
    require(
        layer_probe_values["head_count"] == int(topology_rows[layer_probe_values["topology_row"], 6]),
        "layer probe head count mismatch",
    )
    require(
        layer_probe_values["gate_channels"] == int(topology_rows[layer_probe_values["topology_row"], 7]),
        "layer probe gate channel mismatch",
    )
    require(layer_probe_values["head_dim"] == topology_values["head_dim"], "layer probe head_dim mismatch")
    require(
        layer_probe_values["probe_values"] == layer_probe_values["head_count"] * layer_probe_values["gate_channels"],
        "layer probe tile size mismatch",
    )
    require(layer_probe_values["probe_values"] == layer_probe_values["count"], "layer probe should cover full gate tile")
    require(layer_probe_values["thread_count"] == 32, "layer probe thread count mismatch")
    require(
        layer_probe_values["grid_blocks"] == math.ceil(layer_probe_values["probe_values"] / layer_probe_values["thread_count"]),
        "layer probe grid block mismatch",
    )
    require(0 < layer_probe_values["probe_values"] <= layer_probe_values["count"], "bad layer probe value count")
    value_stream_values = dict(zip(VALUE_EMBED_STREAM_FIELDS, value_stream_row.tolist()))
    require(value_stream_values["layer_idx"] == layer_probe_values["layer_idx"], "stream layer mismatch")
    require(value_stream_values["layer_param_row"] == layer_probe_values["layer_param_row"], "stream layer row mismatch")
    require(
        value_stream_values["value_embed_topology_row"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 10]),
        "stream value-embed topology mismatch",
    )
    require(
        value_stream_values["value_embed_param_slot"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 18]),
        "stream value-embed slot mismatch",
    )
    require(
        value_stream_values["value_embed_checkpoint_offset"]
        == int(checkpoint_rows[value_stream_values["value_embed_topology_row"], 4]),
        "stream checkpoint offset mismatch",
    )
    require(value_stream_values["vocab_row"] == 0, "stream vocab row mismatch")
    require(value_stream_values["model_dim"] == topology_values["model_dim"], "stream model dim mismatch")
    require(
        value_stream_values["source_values"] == int(topology_rows[value_stream_values["value_embed_topology_row"], 5]),
        "stream source count mismatch",
    )
    require(value_stream_values["source_byte_count"] == value_stream_values["source_values"] * 4, "stream source bytes mismatch")
    require(value_stream_values["stream_values"] == layer_probe_values["probe_values"], "stream tile value count mismatch")
    require(value_stream_values["stream_byte_count"] == value_stream_values["stream_values"] * 4, "stream byte count mismatch")
    require(
        0 <= value_stream_values["stream_workspace_row"] < activation_rows.shape[0],
        "stream workspace row out of range",
    )
    require(
        value_stream_values["stream_slot"] == int(activation_rows[value_stream_values["stream_workspace_row"], 3]),
        "stream workspace slot mismatch",
    )
    require(value_stream_values["tile_slot"] == layer_probe_values["scratch_slot"], "stream input tile slot mismatch")
    require(value_stream_values["output_slot"] == layer_probe_values["scratch_slot"], "stream output slot mismatch")
    require(value_stream_values["thread_count"] == layer_probe_values["thread_count"], "stream thread count mismatch")
    require(value_stream_values["grid_blocks"] == layer_probe_values["grid_blocks"], "stream grid block mismatch")
    require(value_stream_values["source_resident_flag"] == 0, "stream source should be non-resident")
    require(value_stream_values["accum_activation_row"] == layer_probe_values["activation_workspace_row"], "accum activation row mismatch")
    require(value_stream_values["accum_activation_slot"] == layer_probe_values["activation_slot"], "accum activation slot mismatch")
    require(value_stream_values["accum_token_row"] == 0, "accum token row mismatch")
    require(
        value_stream_values["accum_token_rows"] == config.bounded_token_rows,
        "accum token row count mismatch",
    )
    require(value_stream_values["accum_row_stride"] == topology_values["model_dim"], "accum row stride mismatch")
    require(
        value_stream_values["accum_values"]
        == value_stream_values["stream_values"] * value_stream_values["accum_token_rows"],
        "accum value count mismatch",
    )
    require(value_stream_values["accum_byte_count"] == value_stream_values["accum_values"] * 4, "accum byte count mismatch")
    require(value_stream_values["accum_verify_slot"] == value_stream_values["stream_slot"], "accum verify slot mismatch")
    require(value_stream_values["accum_thread_count"] == value_stream_values["thread_count"], "accum thread count mismatch")
    require(
        value_stream_values["accum_grid_blocks"]
        == math.ceil(value_stream_values["accum_values"] / value_stream_values["accum_thread_count"]),
        "accum grid block mismatch",
    )
    require(
        0 <= value_stream_values["residual_attention_row"] < activation_rows.shape[0],
        "residual attention row out of range",
    )
    require(
        int(activation_rows[value_stream_values["residual_attention_row"], 0]) == ACTIVATION_KIND["attn_proj"],
        "residual attention row kind mismatch",
    )
    require(
        value_stream_values["residual_attention_slot"]
        == int(activation_rows[value_stream_values["residual_attention_row"], 3]),
        "residual attention slot mismatch",
    )
    require(
        0 <= value_stream_values["residual_output_row"] < activation_rows.shape[0],
        "residual output row out of range",
    )
    require(
        int(activation_rows[value_stream_values["residual_output_row"], 0]) == ACTIVATION_KIND["res1"],
        "residual output row kind mismatch",
    )
    require(
        value_stream_values["residual_output_slot"] == int(activation_rows[value_stream_values["residual_output_row"], 3]),
        "residual output slot mismatch",
    )
    require(value_stream_values["residual_verify_slot"] == value_stream_values["stream_slot"], "residual verify slot mismatch")
    require(value_stream_values["residual_values"] == value_stream_values["accum_values"], "residual value count mismatch")
    require(value_stream_values["residual_byte_count"] == value_stream_values["residual_values"] * 4, "residual byte count mismatch")
    require(value_stream_values["residual_thread_count"] == value_stream_values["accum_thread_count"], "residual thread count mismatch")
    require(value_stream_values["residual_grid_blocks"] == value_stream_values["accum_grid_blocks"], "residual grid mismatch")
    require(value_stream_values["residual_token_rows"] == value_stream_values["accum_token_rows"], "residual token row count mismatch")
    require(value_stream_values["residual_row_stride"] == value_stream_values["accum_row_stride"], "residual row stride mismatch")
    require(value_stream_values["rms_input_row"] == value_stream_values["residual_output_row"], "RMSNorm input row mismatch")
    require(value_stream_values["rms_input_slot"] == value_stream_values["residual_output_slot"], "RMSNorm input slot mismatch")
    require(
        int(activation_rows[value_stream_values["rms_output_row"], 0]) == ACTIVATION_KIND["ln2"],
        "RMSNorm output row kind mismatch",
    )
    require(
        value_stream_values["rms_output_slot"] == int(activation_rows[value_stream_values["rms_output_row"], 3]),
        "RMSNorm output slot mismatch",
    )
    require(value_stream_values["rms_token_rows"] == value_stream_values["residual_token_rows"], "RMSNorm row count mismatch")
    require(value_stream_values["rms_row_stride"] == topology_values["model_dim"], "RMSNorm row stride mismatch")
    require(
        value_stream_values["rms_values"] == value_stream_values["rms_token_rows"] * value_stream_values["rms_row_stride"],
        "RMSNorm value count mismatch",
    )
    require(value_stream_values["rms_byte_count"] == value_stream_values["rms_values"] * 4, "RMSNorm byte count mismatch")
    require(value_stream_values["rms_thread_count"] == 256, "RMSNorm thread count mismatch")
    require(value_stream_values["rms_grid_blocks"] == value_stream_values["rms_token_rows"], "RMSNorm grid mismatch")
    require(value_stream_values["rms_epsilon_f32_bits"] == 0x3C000000, "RMSNorm epsilon mismatch")
    activation_seed, attention_seed, residual_seed = rmsnorm_probe_seeds(
        topology_values, token_rows=config.bounded_token_rows
    )
    for name, expected in (
        ("rmsnorm_activation_seed", activation_seed),
        ("rmsnorm_attention_seed", attention_seed),
        ("rmsnorm_residual_seed", residual_seed),
    ):
        actual = np.fromfile(ROOT / f"{config.name}_{name}_f32.bin", dtype=np.float32)
        require(actual.shape == (value_stream_values["rms_values"],), f"{name} shape mismatch")
        require(np.array_equal(actual, expected.reshape(-1)), f"{name} mismatch")
    require(
        value_stream_values["mlp_fc_topology_row"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 8]),
        "MLP fc topology row mismatch",
    )
    require(
        value_stream_values["mlp_fc_param_slot"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 16]),
        "MLP fc parameter slot mismatch",
    )
    mlp_topology = topology_rows[value_stream_values["mlp_fc_topology_row"]]
    require(value_stream_values["mlp_fc_checkpoint_offset"] == int(checkpoint_rows[value_stream_values["mlp_fc_topology_row"], 4]), "MLP fc checkpoint offset mismatch")
    require(value_stream_values["mlp_fc_param_offset"] == int(mlp_topology[4]), "MLP fc parameter offset mismatch")
    require(value_stream_values["mlp_fc_weight_values"] == int(mlp_topology[5]), "MLP fc weight count mismatch")
    require(value_stream_values["mlp_fc_weight_byte_count"] == value_stream_values["mlp_fc_weight_values"] * 4, "MLP fc weight bytes mismatch")
    require(value_stream_values["mlp_input_row"] == value_stream_values["rms_output_row"], "MLP input row mismatch")
    require(value_stream_values["mlp_input_slot"] == value_stream_values["rms_output_slot"], "MLP input slot mismatch")
    require(int(activation_rows[value_stream_values["mlp_fc_output_row"], 0]) == ACTIVATION_KIND["fc"], "MLP fc output kind mismatch")
    require(value_stream_values["mlp_fc_output_slot"] == int(activation_rows[value_stream_values["mlp_fc_output_row"], 3]), "MLP fc output slot mismatch")
    require(int(activation_rows[value_stream_values["mlp_activation_output_row"], 0]) == ACTIVATION_KIND["mlp_act"], "MLP activation output kind mismatch")
    require(value_stream_values["mlp_activation_output_slot"] == int(activation_rows[value_stream_values["mlp_activation_output_row"], 3]), "MLP activation output slot mismatch")
    require(value_stream_values["mlp_token_rows"] == value_stream_values["rms_token_rows"], "MLP token row mismatch")
    require(value_stream_values["mlp_input_dim"] == topology_values["model_dim"], "MLP input dim mismatch")
    require(value_stream_values["mlp_output_dim"] == 4 * topology_values["model_dim"], "MLP output dim mismatch")
    require(value_stream_values["mlp_fc_weight_values"] == value_stream_values["mlp_input_dim"] * value_stream_values["mlp_output_dim"], "MLP weight shape mismatch")
    require(value_stream_values["mlp_matmul_thread_x"] == 16, "MLP matmul thread x mismatch")
    require(value_stream_values["mlp_matmul_grid_x"] == math.ceil(value_stream_values["mlp_output_dim"] / value_stream_values["mlp_matmul_thread_x"]), "MLP matmul grid mismatch")
    mlp_values = value_stream_values["mlp_token_rows"] * value_stream_values["mlp_output_dim"]
    require(value_stream_values["mlp_activation_thread_count"] == 256, "MLP activation thread mismatch")
    require(value_stream_values["mlp_activation_grid_blocks"] == math.ceil(mlp_values / value_stream_values["mlp_activation_thread_count"]), "MLP activation grid mismatch")
    mlp_weights = mlp_fc_probe_weights(topology_values)
    actual_mlp_weights = np.fromfile(ROOT / f"{config.name}_mlp_fc_weight_seed_f32.bin", dtype=np.float32)
    require(actual_mlp_weights.shape == (value_stream_values["mlp_fc_weight_values"],), "MLP weight seed shape mismatch")
    require(np.array_equal(actual_mlp_weights, mlp_weights.reshape(-1)), "MLP weight seed mismatch")
    require(
        value_stream_values["mlp_proj_topology_row"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 9]),
        "MLP projection topology row mismatch",
    )
    require(
        value_stream_values["mlp_proj_param_slot"]
        == int(layer_param_rows[value_stream_values["layer_param_row"], 17]),
        "MLP projection parameter slot mismatch",
    )
    mlp_proj_topology = topology_rows[value_stream_values["mlp_proj_topology_row"]]
    require(value_stream_values["mlp_proj_checkpoint_offset"] == int(checkpoint_rows[value_stream_values["mlp_proj_topology_row"], 4]), "MLP projection checkpoint offset mismatch")
    require(value_stream_values["mlp_proj_param_offset"] == int(mlp_proj_topology[4]), "MLP projection parameter offset mismatch")
    require(value_stream_values["mlp_proj_weight_values"] == int(mlp_proj_topology[5]), "MLP projection weight count mismatch")
    require(value_stream_values["mlp_proj_weight_byte_count"] == value_stream_values["mlp_proj_weight_values"] * 4, "MLP projection weight bytes mismatch")
    require(value_stream_values["mlp_proj_input_row"] == value_stream_values["mlp_activation_output_row"], "MLP projection input row mismatch")
    require(value_stream_values["mlp_proj_input_slot"] == value_stream_values["mlp_activation_output_slot"], "MLP projection input slot mismatch")
    require(int(activation_rows[value_stream_values["mlp_proj_output_row"], 0]) == ACTIVATION_KIND["mlp_out"], "MLP projection output kind mismatch")
    require(value_stream_values["mlp_proj_output_slot"] == int(activation_rows[value_stream_values["mlp_proj_output_row"], 3]), "MLP projection output slot mismatch")
    require(value_stream_values["mlp_residual_input_row"] == value_stream_values["residual_output_row"], "MLP residual input row mismatch")
    require(value_stream_values["mlp_residual_input_slot"] == value_stream_values["residual_output_slot"], "MLP residual input slot mismatch")
    require(int(activation_rows[value_stream_values["mlp_res2_output_row"], 0]) == ACTIVATION_KIND["res2"], "MLP res2 output kind mismatch")
    require(value_stream_values["mlp_res2_output_slot"] == int(activation_rows[value_stream_values["mlp_res2_output_row"], 3]), "MLP res2 output slot mismatch")
    require(value_stream_values["mlp_proj_token_rows"] == value_stream_values["mlp_token_rows"], "MLP projection row count mismatch")
    require(value_stream_values["mlp_proj_input_dim"] == value_stream_values["mlp_output_dim"], "MLP projection input dim mismatch")
    require(value_stream_values["mlp_proj_output_dim"] == value_stream_values["mlp_input_dim"], "MLP projection output dim mismatch")
    require(value_stream_values["mlp_proj_weight_values"] == value_stream_values["mlp_proj_input_dim"] * value_stream_values["mlp_proj_output_dim"], "MLP projection weight shape mismatch")
    require(value_stream_values["mlp_proj_matmul_thread_x"] == 16, "MLP projection thread x mismatch")
    require(value_stream_values["mlp_proj_matmul_grid_x"] == math.ceil(value_stream_values["mlp_proj_output_dim"] / value_stream_values["mlp_proj_matmul_thread_x"]), "MLP projection grid mismatch")
    require(value_stream_values["mlp_proj_output_values"] == value_stream_values["mlp_proj_token_rows"] * value_stream_values["mlp_proj_output_dim"], "MLP projection output count mismatch")
    require(value_stream_values["mlp_residual_thread_count"] == 256, "MLP residual thread mismatch")
    require(value_stream_values["mlp_residual_grid_blocks"] == math.ceil(value_stream_values["mlp_proj_output_values"] / value_stream_values["mlp_residual_thread_count"]), "MLP residual grid mismatch")
    mlp_proj_weights = mlp_proj_probe_weights(topology_values)
    actual_mlp_proj_weights = np.fromfile(ROOT / f"{config.name}_mlp_proj_weight_seed_f32.bin", dtype=np.float32)
    require(actual_mlp_proj_weights.shape == (value_stream_values["mlp_proj_weight_values"],), "MLP projection seed shape mismatch")
    require(np.array_equal(actual_mlp_proj_weights, mlp_proj_weights.reshape(-1)), "MLP projection seed mismatch")
    interlayer_values = dict(zip(INTERLAYER_PROBE_FIELDS, interlayer_row.tolist()))
    require(interlayer_values["source_layer_idx"] == value_stream_values["layer_idx"], "inter-layer source mismatch")
    require(interlayer_values["next_layer_idx"] == interlayer_values["source_layer_idx"] + 1, "inter-layer destination mismatch")
    require(interlayer_values["scalar_index"] == interlayer_values["next_layer_idx"], "inter-layer scalar index mismatch")
    require(int(topology_rows[interlayer_values["resid_topology_row"], 1]) == 10, "inter-layer resid kind mismatch")
    require(int(topology_rows[interlayer_values["x0_topology_row"], 1]) == 11, "inter-layer x0 kind mismatch")
    require(interlayer_values["resid_param_slot"] == int(device_slot_rows[interlayer_values["resid_topology_row"], 0]), "inter-layer resid slot mismatch")
    require(interlayer_values["x0_param_slot"] == int(device_slot_rows[interlayer_values["x0_topology_row"], 0]), "inter-layer x0 slot mismatch")
    require(interlayer_values["current_input_row"] == value_stream_values["mlp_res2_output_row"], "inter-layer current row mismatch")
    require(interlayer_values["current_input_slot"] == value_stream_values["mlp_res2_output_slot"], "inter-layer current slot mismatch")
    require(int(activation_rows[interlayer_values["x0_input_row"], 0]) == ACTIVATION_KIND["saved_hidden"], "inter-layer x0 row kind mismatch")
    require(int(activation_rows[interlayer_values["x0_input_row"], 2]) == 0, "inter-layer x0 layer mismatch")
    require(int(activation_rows[interlayer_values["blend_output_row"], 0]) == ACTIVATION_KIND["saved_hidden"], "inter-layer blend row kind mismatch")
    require(int(activation_rows[interlayer_values["blend_output_row"], 2]) == interlayer_values["next_layer_idx"], "inter-layer blend layer mismatch")
    require(int(activation_rows[interlayer_values["norm_output_row"], 0]) == ACTIVATION_KIND["ln1"], "inter-layer norm row kind mismatch")
    require(
        interlayer_values["token_rows"] == config.bounded_token_rows,
        "inter-layer token rows mismatch",
    )
    require(interlayer_values["row_stride"] == topology_values["model_dim"], "inter-layer stride mismatch")
    require(interlayer_values["values"] == interlayer_values["token_rows"] * interlayer_values["row_stride"], "inter-layer values mismatch")
    require(interlayer_values["byte_count"] == interlayer_values["values"] * 4, "inter-layer bytes mismatch")
    require(interlayer_values["blend_thread_count"] == 256, "inter-layer blend thread mismatch")
    require(interlayer_values["blend_grid_blocks"] == math.ceil(interlayer_values["values"] / 256), "inter-layer blend grid mismatch")
    require(interlayer_values["norm_thread_count"] == 256, "inter-layer norm thread mismatch")
    require(interlayer_values["norm_grid_blocks"] == interlayer_values["token_rows"], "inter-layer norm grid mismatch")
    require(interlayer_values["norm_epsilon_f32_bits"] == 0x3C000000, "inter-layer epsilon mismatch")
    resid_scalar = np.fromfile(ROOT / f"{config.name}_resid_lambda_seed_f32.bin", dtype=np.float32)
    x0_scalar = np.fromfile(ROOT / f"{config.name}_x0_lambda_seed_f32.bin", dtype=np.float32)
    x0_hidden = np.fromfile(ROOT / f"{config.name}_interlayer_x0_seed_f32.bin", dtype=np.float32)
    require(np.array_equal(resid_scalar, resid_scalar_ref), "inter-layer resid scalar seed mismatch")
    require(np.array_equal(x0_scalar, x0_scalar_ref), "inter-layer x0 scalar seed mismatch")
    require(
        np.array_equal(
            x0_hidden,
            interlayer_x0_seed(
                topology_values, token_rows=config.bounded_token_rows
            ).reshape(-1),
        ),
        "inter-layer x0 hidden seed mismatch",
    )
    transition_values = dict(zip(INTERLAYER_PROBE_FIELDS, block_transition_row.tolist()))
    require(
        transition_values["source_layer_idx"] == interlayer_values["next_layer_idx"],
        "block transition source mismatch",
    )
    require(
        transition_values["next_layer_idx"] == transition_values["source_layer_idx"] + 1,
        "block transition destination mismatch",
    )
    require(
        transition_values["scalar_index"] == transition_values["next_layer_idx"],
        "block transition scalar mismatch",
    )
    require(
        transition_values["current_input_row"] == interlayer_values["current_input_row"],
        "block transition current workspace mismatch",
    )
    require(
        transition_values["x0_input_row"] == interlayer_values["x0_input_row"],
        "block transition x0 workspace mismatch",
    )
    transition_blend_row = transition_values["blend_output_row"]
    require(
        int(activation_rows[transition_blend_row, 0]) == ACTIVATION_KIND["saved_hidden"],
        "block transition blend kind mismatch",
    )
    require(
        int(activation_rows[transition_blend_row, 2]) == transition_values["next_layer_idx"],
        "block transition blend layer mismatch",
    )
    require(
        transition_values["blend_output_slot"] == int(activation_rows[transition_blend_row, 3]),
        "block transition blend slot mismatch",
    )
    require(
        transition_values["norm_output_row"] == interlayer_values["norm_output_row"],
        "block transition norm row mismatch",
    )
    require(
        transition_values["norm_output_slot"] == interlayer_values["norm_output_slot"],
        "block transition norm slot mismatch",
    )
    require(
        transition_values["values"] == transition_values["token_rows"] * transition_values["row_stride"],
        "block transition values mismatch",
    )
    attention_values = dict(zip(ATTENTION_PROJECTION_FIELDS, attention_projection_row.tolist()))
    require(attention_values["layer_idx"] == interlayer_values["next_layer_idx"], "attention layer mismatch")
    require(attention_values["layer_param_row"] == attention_values["layer_idx"], "attention layer row mismatch")
    require(attention_values["input_row"] == interlayer_values["norm_output_row"], "attention input row mismatch")
    require(attention_values["input_slot"] == interlayer_values["norm_output_slot"], "attention input slot mismatch")
    require(attention_values["token_rows"] == interlayer_values["token_rows"], "attention token rows mismatch")
    require(attention_values["input_dim"] == topology_values["model_dim"], "attention input dim mismatch")
    require(attention_values["output_dim"] == topology_values["model_dim"], "attention output dim mismatch")
    require(attention_values["weight_values"] == topology_values["model_dim"] ** 2, "attention weight count mismatch")
    require(attention_values["weight_byte_count"] == attention_values["weight_values"] * 4, "attention weight bytes mismatch")
    require(attention_values["matmul_thread_x"] == 16, "attention thread x mismatch")
    require(attention_values["matmul_grid_x"] == math.ceil(topology_values["model_dim"] / 16), "attention grid mismatch")
    require(attention_values["output_values"] == attention_values["token_rows"] * attention_values["output_dim"], "attention output values mismatch")
    require(attention_values["head_count"] == topology_values["n_head"], "attention head count mismatch")
    require(attention_values["head_dim"] == topology_values["head_dim"], "attention head dim mismatch")
    layer = layer_param_rows[attention_values["layer_param_row"]]
    for prefix, topology_col, slot_col, kind in (
        ("q", 3, 11, ACTIVATION_KIND["q"]),
        ("k", 4, 12, ACTIVATION_KIND["k"]),
        ("v", 5, 13, ACTIVATION_KIND["v"]),
    ):
        topology_row = attention_values[f"{prefix}_topology_row"]
        output_row = attention_values[f"{prefix}_output_row"]
        require(topology_row == int(layer[topology_col]), f"attention {prefix} topology mismatch")
        require(attention_values[f"{prefix}_param_slot"] == int(layer[slot_col]), f"attention {prefix} slot mismatch")
        require(attention_values[f"{prefix}_checkpoint_offset"] == int(checkpoint_rows[topology_row, 4]), f"attention {prefix} checkpoint mismatch")
        require(attention_values[f"{prefix}_param_offset"] == int(topology_rows[topology_row, 4]), f"attention {prefix} offset mismatch")
        require(int(activation_rows[output_row, 0]) == kind, f"attention {prefix} output kind mismatch")
        require(attention_values[f"{prefix}_output_slot"] == int(activation_rows[output_row, 3]), f"attention {prefix} output slot mismatch")
    for prefix, expected in zip(("q", "k", "v"), attention_projection_weights(topology_values)):
        actual = np.fromfile(ROOT / f"{config.name}_attention_{prefix}_weight_seed_f32.bin", dtype=np.float32)
        require(actual.shape == (attention_values["weight_values"],), f"attention {prefix} seed shape mismatch")
        require(np.array_equal(actual, expected.reshape(-1)), f"attention {prefix} seed mismatch")
    rotary_values = dict(zip(ROTARY_QK_FIELDS, rotary_qk_row.tolist()))
    require(rotary_values["layer_idx"] == attention_values["layer_idx"], "rotary layer mismatch")
    require(rotary_values["token_rows"] == attention_values["token_rows"], "rotary token rows mismatch")
    require(rotary_values["head_count"] == attention_values["head_count"], "rotary head count mismatch")
    require(rotary_values["head_dim"] == attention_values["head_dim"], "rotary head dim mismatch")
    require(rotary_values["rotary_dim"] * 2 == rotary_values["head_dim"], "rotary split mismatch")
    require(rotary_values["position_count"] == rotary_values["token_rows"], "rotary position count mismatch")
    require(rotary_values["theta_f32_bits"] == 0x47C35000, "rotary theta mismatch")
    require(rotary_values["q_output_row"] == attention_values["q_output_row"], "rotary Q row mismatch")
    require(rotary_values["q_output_slot"] == attention_values["q_output_slot"], "rotary Q slot mismatch")
    require(rotary_values["k_output_row"] == attention_values["k_output_row"], "rotary K row mismatch")
    require(rotary_values["k_output_slot"] == attention_values["k_output_slot"], "rotary K slot mismatch")
    require(
        rotary_values["trig_values"] == rotary_values["token_rows"] * rotary_values["rotary_dim"],
        "rotary trig count mismatch",
    )
    require(rotary_values["trig_byte_count"] == rotary_values["trig_values"] * 4, "rotary trig bytes mismatch")
    require(rotary_values["thread_count"] == rotary_values["head_dim"], "rotary thread count mismatch")
    require(
        rotary_values["grid_blocks"] == rotary_values["token_rows"] * rotary_values["head_count"],
        "rotary grid mismatch",
    )
    require(rotary_values["epsilon_f32_bits"] == 0x3C000000, "rotary epsilon mismatch")
    require(rotary_values["scale_f32_bits"] == 0x3F99999A, "rotary scale mismatch")
    require(rotary_values["output_values"] == attention_values["output_values"], "rotary output mismatch")
    cos_ref, sin_ref = rotary_qk_trig(topology_values, rotary_values["token_rows"])
    for name, expected in (("cos", cos_ref), ("sin", sin_ref)):
        actual = np.fromfile(ROOT / f"{config.name}_rotary_{name}_seed_f32.bin", dtype=np.float32)
        require(actual.shape == (rotary_values["trig_values"],), f"rotary {name} shape mismatch")
        require(np.array_equal(actual, expected.reshape(-1)), f"rotary {name} seed mismatch")
    score_values = dict(zip(ATTENTION_SCORE_FIELDS, attention_score_row.tolist()))
    require(score_values["layer_idx"] == rotary_values["layer_idx"], "score layer mismatch")
    require(score_values["layer_param_row"] == score_values["layer_idx"], "score layer row mismatch")
    require(
        score_values["attention_window"] == int(layer_param_rows[score_values["layer_idx"], 1]),
        "score attention window mismatch",
    )
    require(score_values["token_rows"] == rotary_values["token_rows"], "score token rows mismatch")
    require(score_values["head_count"] == rotary_values["head_count"], "score heads mismatch")
    require(score_values["head_dim"] == rotary_values["head_dim"], "score head dim mismatch")
    require(score_values["q_output_row"] == rotary_values["q_output_row"], "score Q row mismatch")
    require(score_values["q_output_slot"] == rotary_values["q_output_slot"], "score Q slot mismatch")
    require(score_values["k_output_row"] == rotary_values["k_output_row"], "score K row mismatch")
    require(score_values["k_output_slot"] == rotary_values["k_output_slot"], "score K slot mismatch")
    score_row = score_values["scores_workspace_row"]
    require(int(activation_rows[score_row, 0]) == ACTIVATION_KIND["scores"], "score workspace kind mismatch")
    require(score_values["scores_workspace_slot"] == int(activation_rows[score_row, 3]), "score workspace slot mismatch")
    require(score_values["scores_workspace_values"] == int(activation_rows[score_row, 4]), "score workspace values mismatch")
    require(score_values["scores_workspace_byte_count"] == int(activation_rows[score_row, 5]), "score workspace bytes mismatch")
    require(
        score_values["probe_values"]
        == score_values["head_count"] * score_values["token_rows"] ** 2,
        "score probe values mismatch",
    )
    require(score_values["probe_byte_count"] == score_values["probe_values"] * 4, "score probe bytes mismatch")
    expected_scale = np.float32(1.0 / math.sqrt(score_values["head_dim"]))
    require(score_values["scale_f32_bits"] == int(expected_scale.view(np.uint32)), "score scale mismatch")
    require(score_values["masked_f32_bits"] == 0xFF800000, "score mask value mismatch")
    require(score_values["thread_count"] == 32, "score thread count mismatch")
    require(
        score_values["grid_blocks"] == math.ceil(score_values["probe_values"] / 32),
        "score grid mismatch",
    )
    require(score_values["causal"] == 1, "score causal flag mismatch")
    value_values = dict(zip(ATTENTION_VALUE_FIELDS, attention_value_row.tolist()))
    require(value_values["layer_idx"] == score_values["layer_idx"], "value layer mismatch")
    require(value_values["token_rows"] == score_values["token_rows"], "value token rows mismatch")
    require(value_values["head_count"] == score_values["head_count"], "value heads mismatch")
    require(value_values["head_dim"] == score_values["head_dim"], "value head dim mismatch")
    require(value_values["score_probe_values"] == score_values["probe_values"], "value score count mismatch")
    require(value_values["score_probe_byte_count"] == score_values["probe_byte_count"], "value score bytes mismatch")
    probs_row = value_values["probs_workspace_row"]
    require(int(activation_rows[probs_row, 0]) == ACTIVATION_KIND["probs"], "value probs kind mismatch")
    require(value_values["probs_workspace_slot"] == int(activation_rows[probs_row, 3]), "value probs slot mismatch")
    require(value_values["probs_workspace_values"] == int(activation_rows[probs_row, 4]), "value probs values mismatch")
    require(value_values["probs_workspace_byte_count"] == int(activation_rows[probs_row, 5]), "value probs bytes mismatch")
    require(value_values["probs_probe_values"] == score_values["probe_values"], "value probs probe mismatch")
    require(value_values["probs_probe_byte_count"] == value_values["probs_probe_values"] * 4, "value probs probe bytes mismatch")
    require(value_values["v_output_row"] == attention_values["v_output_row"], "value V row mismatch")
    require(value_values["v_output_slot"] == attention_values["v_output_slot"], "value V slot mismatch")
    attn_row = value_values["attn_output_row"]
    require(int(activation_rows[attn_row, 0]) == ACTIVATION_KIND["attn"], "value attn kind mismatch")
    require(value_values["attn_output_slot"] == int(activation_rows[attn_row, 3]), "value attn slot mismatch")
    require(value_values["attn_workspace_values"] == int(activation_rows[attn_row, 4]), "value attn values mismatch")
    require(value_values["attn_workspace_byte_count"] == int(activation_rows[attn_row, 5]), "value attn bytes mismatch")
    require(
        value_values["output_values"]
        == value_values["token_rows"] * value_values["head_count"] * value_values["head_dim"],
        "value output count mismatch",
    )
    require(value_values["output_byte_count"] == value_values["output_values"] * 4, "value output bytes mismatch")
    require(value_values["softmax_rows"] == value_values["head_count"] * value_values["token_rows"], "value softmax rows mismatch")
    require(value_values["softmax_cols"] == value_values["token_rows"], "value softmax cols mismatch")
    require(value_values["softmax_thread_count"] == 32, "value softmax threads mismatch")
    require(value_values["softmax_grid_blocks"] == value_values["softmax_rows"], "value softmax grid mismatch")
    require(value_values["aggregate_thread_count"] == 256, "value aggregate threads mismatch")
    require(
        value_values["aggregate_grid_blocks"]
        == math.ceil(value_values["output_values"] / value_values["aggregate_thread_count"]),
        "value aggregate grid mismatch",
    )
    require(value_values["masked_probability_f32_bits"] == 0, "value masked probability mismatch")
    require(value_values["row_sum_f32_bits"] == 0x3F800000, "value row sum mismatch")
    output_values = dict(zip(ATTENTION_OUTPUT_FIELDS, attention_output_row.tolist()))
    require(output_values["layer_idx"] == value_values["layer_idx"], "output layer mismatch")
    require(output_values["layer_param_row"] == output_values["layer_idx"], "output layer row mismatch")
    layer = layer_param_rows[output_values["layer_idx"]]
    require(output_values["proj_topology_row"] == int(layer[6]), "output topology mismatch")
    require(output_values["proj_param_slot"] == int(layer[14]), "output parameter slot mismatch")
    topology_row = output_values["proj_topology_row"]
    require(output_values["proj_checkpoint_offset"] == int(checkpoint_rows[topology_row, 4]), "output checkpoint mismatch")
    require(output_values["proj_param_offset"] == int(topology_rows[topology_row, 4]), "output parameter offset mismatch")
    require(output_values["weight_values"] == topology_values["model_dim"] ** 2, "output weight count mismatch")
    require(output_values["weight_byte_count"] == output_values["weight_values"] * 4, "output weight bytes mismatch")
    require(output_values["input_row"] == value_values["attn_output_row"], "output input row mismatch")
    require(output_values["input_slot"] == value_values["attn_output_slot"], "output input slot mismatch")
    projection_row = output_values["projection_output_row"]
    require(int(activation_rows[projection_row, 0]) == ACTIVATION_KIND["attn_proj"], "output projection kind mismatch")
    require(output_values["projection_output_slot"] == int(activation_rows[projection_row, 3]), "output projection slot mismatch")
    residual_row = output_values["residual_input_row"]
    require(int(activation_rows[residual_row, 0]) == ACTIVATION_KIND["saved_hidden"], "output residual kind mismatch")
    require(int(activation_rows[residual_row, 2]) == output_values["layer_idx"], "output residual layer mismatch")
    require(output_values["residual_input_slot"] == int(activation_rows[residual_row, 3]), "output residual slot mismatch")
    res1_row = output_values["res1_output_row"]
    require(int(activation_rows[res1_row, 0]) == ACTIVATION_KIND["res1"], "output res1 kind mismatch")
    require(output_values["res1_output_slot"] == int(activation_rows[res1_row, 3]), "output res1 slot mismatch")
    require(output_values["token_rows"] == value_values["token_rows"], "output token rows mismatch")
    require(output_values["input_dim"] == topology_values["model_dim"], "output input dim mismatch")
    require(output_values["output_dim"] == topology_values["model_dim"], "output dim mismatch")
    require(output_values["matmul_thread_x"] == 16, "output matmul threads mismatch")
    require(output_values["matmul_grid_x"] == math.ceil(output_values["output_dim"] / 16), "output matmul grid mismatch")
    require(output_values["residual_thread_count"] == 256, "output residual threads mismatch")
    require(
        output_values["residual_grid_blocks"]
        == math.ceil(output_values["output_values"] / output_values["residual_thread_count"]),
        "output residual grid mismatch",
    )
    require(output_values["output_values"] == output_values["token_rows"] * output_values["output_dim"], "output value count mismatch")
    output_weights = np.fromfile(
        ROOT / f"{config.name}_attention_output_weight_seed_f32.bin", dtype=np.float32
    )
    expected_output_weights = attention_output_probe_weights(topology_values)
    require(output_weights.shape == (output_values["weight_values"],), "output weight seed shape mismatch")
    require(np.array_equal(output_weights, expected_output_weights.reshape(-1)), "output weight seed mismatch")
    block_values = dict(zip(BLOCK_MLP_FIELDS, block_mlp_row.tolist()))
    require(block_values["layer_idx"] == output_values["layer_idx"], "block MLP layer mismatch")
    require(block_values["layer_param_row"] == block_values["layer_idx"], "block MLP layer row mismatch")
    require(block_values["res1_input_row"] == output_values["res1_output_row"], "block MLP res1 row mismatch")
    require(block_values["res1_input_slot"] == output_values["res1_output_slot"], "block MLP res1 slot mismatch")
    for prefix, kind in (
        ("ln2_output", "ln2"),
        ("fc_output", "fc"),
        ("activation_output", "mlp_act"),
        ("proj_output", "mlp_out"),
        ("res2_output", "res2"),
    ):
        row_idx = block_values[f"{prefix}_row"]
        require(int(activation_rows[row_idx, 0]) == ACTIVATION_KIND[kind], f"block MLP {kind} kind mismatch")
        require(block_values[f"{prefix}_slot"] == int(activation_rows[row_idx, 3]), f"block MLP {kind} slot mismatch")
    require(block_values["token_rows"] == output_values["token_rows"], "block MLP token rows mismatch")
    require(block_values["model_dim"] == topology_values["model_dim"], "block MLP model dim mismatch")
    require(block_values["model_values"] == block_values["token_rows"] * block_values["model_dim"], "block MLP model values mismatch")
    require(block_values["model_byte_count"] == block_values["model_values"] * 4, "block MLP model bytes mismatch")
    require(block_values["norm_epsilon_f32_bits"] == 0x3C000000, "block MLP epsilon mismatch")
    require(block_values["norm_thread_count"] == 256, "block MLP norm threads mismatch")
    require(block_values["norm_grid_blocks"] == block_values["token_rows"], "block MLP norm grid mismatch")
    layer = layer_param_rows[block_values["layer_idx"]]
    for prefix, topology_col, slot_col in (("fc", 8, 16), ("proj", 9, 17)):
        topology_row = block_values[f"{prefix}_topology_row"]
        require(topology_row == int(layer[topology_col]), f"block MLP {prefix} topology mismatch")
        require(block_values[f"{prefix}_param_slot"] == int(layer[slot_col]), f"block MLP {prefix} slot mismatch")
        require(block_values[f"{prefix}_checkpoint_offset"] == int(checkpoint_rows[topology_row, 4]), f"block MLP {prefix} checkpoint mismatch")
        require(block_values[f"{prefix}_param_offset"] == int(topology_rows[topology_row, 4]), f"block MLP {prefix} offset mismatch")
        require(block_values[f"{prefix}_weight_values"] == int(topology_rows[topology_row, 5]), f"block MLP {prefix} weights mismatch")
        require(block_values[f"{prefix}_weight_byte_count"] == block_values[f"{prefix}_weight_values"] * 4, f"block MLP {prefix} bytes mismatch")
    require(block_values["mlp_dim"] == 4 * block_values["model_dim"], "block MLP width mismatch")
    require(block_values["mlp_values"] == block_values["token_rows"] * block_values["mlp_dim"], "block MLP values mismatch")
    require(block_values["mlp_byte_count"] == block_values["mlp_values"] * 4, "block MLP bytes mismatch")
    require(block_values["fc_matmul_thread_x"] == 16, "block MLP fc threads mismatch")
    require(block_values["fc_matmul_grid_x"] == math.ceil(block_values["mlp_dim"] / 16), "block MLP fc grid mismatch")
    require(block_values["activation_thread_count"] == 256, "block MLP activation threads mismatch")
    require(block_values["activation_grid_blocks"] == math.ceil(block_values["mlp_values"] / 256), "block MLP activation grid mismatch")
    require(block_values["proj_matmul_thread_x"] == 16, "block MLP proj threads mismatch")
    require(block_values["proj_matmul_grid_x"] == math.ceil(block_values["model_dim"] / 16), "block MLP proj grid mismatch")
    require(block_values["residual_thread_count"] == 256, "block MLP residual threads mismatch")
    require(block_values["residual_grid_blocks"] == math.ceil(block_values["model_values"] / 256), "block MLP residual grid mismatch")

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
        require(policy[-1, 3] == 22 << 30, "D24 max runtime policy cap mismatch")
        require(probe_values["kind_id"] == 10, "D24 parameter probe should target resid_lambdas")
        require(stage_plan.shape[0] == 17, "D24 parameter stage plan row count mismatch")
        require(layer_probe_values["layer_idx"] == 1, "D24 layer probe should target first value-embed layer")
        require(layer_probe_values["topology_row"] == 11, "D24 layer probe topology row mismatch")
        require(value_stream_values["value_embed_topology_row"] == 163, "D24 stream value-embed topology row mismatch")
        require(value_stream_values["stream_values"] == 144, "D24 stream value count mismatch")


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

    optimizer_path = ROOT / "optimizer_schedule_checked_i64.bin"
    if optimizer_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
        optimizer_i64, optimizer_f64 = schedule(config)
        group_ref = optimizer_group_index(config)
        schedule_ref = optimizer_schedule(config, optimizer_i64, optimizer_f64)
        topology_meta_ref, topology_rows_ref, _ = topology(config)
        state_ref = optimizer_state_index(topology_rows_ref, group_ref)

        def packed_pair(step_idx, group_idx):
            return np.frombuffer(
                schedule_ref[step_idx, group_idx, :2].tobytes(), dtype=np.int64
            )[0]

        optimizer_checked = read_i64(optimizer_path)
        expected_optimizer = np.array(
            [
                group_ref.shape[0],
                len(OPTIMIZER_GROUP_FIELDS),
                optimizer_i64["num_iterations"],
                len(OPTIMIZER_SCHEDULE_FIELDS),
                packed_pair(0, 0),
                packed_pair(0, 7),
                packed_pair(optimizer_i64["num_iterations"] - 1, 0),
                packed_pair(optimizer_i64["num_iterations"] - 1, 9),
                state_ref.shape[0],
                int(state_ref[-1, 3] + state_ref[-1, 4]),
            ],
            dtype=np.int64,
        )
        require(
            np.array_equal(optimizer_checked, expected_optimizer),
            "assembly optimizer schedule mismatch",
        )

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

    runtime_policy_path = ROOT / "runtime_policy_checked_i64.bin"
    if runtime_policy_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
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
        policy_ref = runtime_policy(allocation_rows_ref, activation_rows_ref)
        policy_checked = read_i64(runtime_policy_path).reshape(-1, len(RUNTIME_POLICY_FIELDS))
        require(policy_checked.shape == policy_ref.shape, f"runtime policy manifest shape mismatch: {policy_checked.shape}")
        require(np.array_equal(policy_checked, policy_ref), "assembly runtime policy mismatch")

    parameter_probe_path = ROOT / "parameter_probe_checked_i64.bin"
    if parameter_probe_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
        topology_meta_ref, topology_rows_ref, _ = topology(config)
        checkpoint_rows_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
        device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
        allocation_rows_ref = allocation_plan(
            topology_meta_ref,
            topology_rows_ref,
            checkpoint_rows_ref,
            device_slot_rows_ref,
        )
        probe_ref = parameter_probe(topology_rows_ref, checkpoint_rows_ref, allocation_rows_ref)
        probe_checked = read_i64(parameter_probe_path)
        expected_probe_checked = np.array(
            [
                probe_ref[0],
                probe_ref[3],
                probe_ref[4],
                probe_ref[6],
                probe_ref[8],
                probe_ref[9],
                probe_ref[10],
                probe_ref[14],
            ],
            dtype=np.int64,
        )
        require(probe_checked.shape == (8,), f"parameter probe manifest shape mismatch: {probe_checked.shape}")
        require(np.array_equal(probe_checked, expected_probe_checked), "assembly parameter probe mismatch")

    parameter_stage_path = ROOT / "parameter_stage_plan_checked_i64.bin"
    if parameter_stage_path.exists():
        config = ScheduleConfig(
            name="nanochat_d24_speedrun",
            depth=24,
            target_param_data_ratio=8.0,
            device_batch_size=16,
            world_size=8,
        )
        topology_meta_ref, topology_rows_ref, _ = topology(config)
        checkpoint_rows_ref = checkpoint_index(topology_meta_ref, topology_rows_ref)
        device_slot_rows_ref = device_slot_index(topology_meta_ref, topology_rows_ref)
        allocation_rows_ref = allocation_plan(
            topology_meta_ref,
            topology_rows_ref,
            checkpoint_rows_ref,
            device_slot_rows_ref,
        )
        stage_ref = parameter_stage_plan(topology_rows_ref, checkpoint_rows_ref, allocation_rows_ref)
        stage_checked = read_i64(parameter_stage_path)
        expected_stage_checked = np.array(
            [
                stage_ref.shape[0],
                len(PARAMETER_STAGE_PLAN_FIELDS),
                int(stage_ref[0, 0]),
                int(stage_ref[-1, 0]),
                int(stage_ref[:, 9].sum()),
                int(stage_ref[:, 14].sum()),
                int(stage_ref[0, 3]),
                int(stage_ref[-1, 4]),
            ],
            dtype=np.int64,
        )
        require(stage_checked.shape == (8,), f"parameter stage manifest shape mismatch: {stage_checked.shape}")
        require(np.array_equal(stage_checked, expected_stage_checked), "assembly parameter stage plan mismatch")


def main():
    with GENERATOR_LOCK.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_SH)
        for config in CASES:
            check_case(config)
        check_manifest()
    print("benchmark schedule checks passed")


if __name__ == "__main__":
    main()
