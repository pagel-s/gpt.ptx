"""Validation-only NumPy reference for native schedule and initialization files.

Production preparation uses build/native_schedule. This module retains the
independent migration oracle and its optional CLI for isolated verification.
"""

import math
import fcntl
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/benchmark_schedule")
GENERATOR_LOCK = OUT_DIR / ".gen_benchmark_schedule.lock"
B_REF = 2**19
CORE_THRESHOLD = 0.256525
VE_GATE_CHANNELS = 12
SMEAR_GATE_CHANNELS = 24
CHECKPOINT_STATES = 3
OPTIMIZER_ADAMW = 0
OPTIMIZER_MUON = 1

OPTIMIZER_GROUP_FIELDS = [
    "group_id",
    "optimizer_kind_id",
    "dim0",
    "dim1",
    "ns_steps",
    "reduction_dim",
]

OPTIMIZER_SCHEDULE_FIELDS = [
    "lr",
    "beta1_or_momentum",
    "beta2",
    "eps",
    "weight_decay",
    "bias_correction1",
    "bias_correction2",
]

OPTIMIZER_STATE_INDEX_FIELDS = [
    "tensor_id",
    "state_id",
    "topology_row",
    "state_offset",
    "count",
    "kind_id",
    "layer_idx",
    "optimizer_group_id",
    "dim0",
    "dim1",
]

D24_MUON_GATE_PLAN_FIELDS = [
    "ordinal",
    "layer_idx",
    "topology_row",
    "stream_ordinal",
    "parameter_source_byte_offset",
    "gradient_checkpoint_byte_offset",
    "momentum_state_byte_offset",
    "second_state_byte_offset",
    "parameter_count",
    "factor_count",
    "dim0",
    "dim1",
    "optimizer_group_id",
    "polar_tall",
    "variance_tall",
]

D24_GRADIENT_REDUCTION_PLAN_FIELDS = [
    "ordinal",
    "stream_ordinal",
    "layer_idx",
    "stage_id",
    "gradient_checkpoint_byte_offset",
    "value_count",
    "byte_count",
    "grad_accum_steps",
    "world_size",
    "contribution_count",
    "divisor",
]

D24_GRADIENT_CONTRIBUTION_PLAN_FIELDS = [
    "ordinal",
    "microstep",
    "rank",
    "source_kind",
    "source_ordinal",
    "source_byte_offset",
    "scale_bits",
    "divisor",
]

D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS = [
    "ordinal",
    "reduction_ordinal",
    "source_ordinal",
    "microstep",
    "rank",
    "source_kind",
    "gradient_checkpoint_byte_offset",
    "source_byte_offset",
    "value_count",
    "byte_count",
    "materialized_value_count",
    "materialized_byte_count",
    "full_source",
    "representative_row",
]
D24_GRADIENT_SOURCE_KIND_FIXTURE = 0
D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD = 1
D24_GRADIENT_SOURCE_KIND_NAMES = {
    D24_GRADIENT_SOURCE_KIND_FIXTURE: "fixture_base_backward",
    D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD: "real_microstep_backward",
}

D24_DATA_SPLIT_PLAN_FIELDS = [
    "split_id",
    "stream_offset",
    "stream_tokens",
    "consumed_tokens",
    "sequence_count",
    "microbatch_tokens",
    "world_microbatch_tokens",
    "global_batch_tokens",
    "num_steps",
    "seq_len",
    "device_batch_size",
    "world_size",
    "grad_accum_steps",
]

D24_MICROBATCH_PLAN_FIELDS = [
    "split_id",
    "ordinal",
    "microstep",
    "rank",
    "global_batch_token_offset",
    "stream_token_offset",
    "target_token_offset",
    "token_count",
    "sequence_start",
    "sequence_count",
    "seq_len",
    "device_batch_size",
]

D24_ADAMW_PLAN_FIELDS = [
    "ordinal",
    "topology_row",
    "tensor_id",
    "kind_id",
    "layer_idx",
    "parameter_checkpoint_byte_offset",
    "gradient_checkpoint_byte_offset",
    "first_state_byte_offset",
    "second_state_byte_offset",
    "parameter_count",
    "dim0",
    "dim1",
    "optimizer_group_id",
]

D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS = [
    "ordinal",
    "adamw_ordinal",
    "topology_row",
    "kind_id",
    "gradient_checkpoint_byte_offset",
    "value_count",
    "byte_count",
    "grad_accum_steps",
    "world_size",
    "contribution_count",
    "divisor",
]

D24_ADAMW_GRADIENT_COVERAGE_FIELDS = [
    "adamw_ordinal",
    "topology_row",
    "kind_id",
    "layer_idx",
    "value_count",
    "real_value_count",
    "zero_value_count",
    "fixture_value_count",
    "coverage_kind",
    "source_id",
    "source_column",
    "source_value_offset",
    "source_value_count",
]

D24_ADAMW_CHUNK_PLAN_FIELDS = [
    "chunk_ordinal",
    "adamw_ordinal",
    "topology_row",
    "kind_id",
    "layer_idx",
    "value_offset",
    "value_count",
    "parameter_byte_offset",
    "gradient_byte_offset",
    "first_state_byte_offset",
    "second_state_byte_offset",
    "output_value_offset",
    "optimizer_group_id",
]

D24_ADAMW_CHUNK_COVERAGE_FIELDS = [
    "chunk_ordinal",
    "adamw_ordinal",
    "topology_row",
    "kind_id",
    "layer_idx",
    "value_offset",
    "value_count",
    "real_value_count",
    "zero_value_count",
    "fixture_value_count",
    "coverage_kind",
    "source_id",
    "source_column",
    "source_value_offset",
    "source_value_count",
]

D24_ADAMW_KIND_COVERAGE_FIELDS = [
    "kind_id",
    "row_count",
    "value_count",
    "real_value_count",
    "zero_value_count",
    "fixture_value_count",
    "real_row_count",
    "zero_row_count",
    "fixture_row_count",
    "chunk_count",
    "real_chunk_count",
    "zero_chunk_count",
    "fixture_chunk_count",
]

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

RUNTIME_POLICY_FIELDS = [
    "policy_version",
    "persistent_row_max_bytes",
    "workspace_row_max_bytes",
    "residency_cap_bytes",
    "require_cap_within_free_bytes",
    "allocation_tier_id",
    "persistent_allocation_rows",
    "activation_workspace_rows",
]

PARAMETER_PROBE_FIELDS = [
    "topology_row",
    "param_allocation_row",
    "scratch_allocation_row",
    "param_slot",
    "scratch_slot",
    "checkpoint_row",
    "checkpoint_offset",
    "param_offset",
    "count",
    "byte_count",
    "kind_id",
    "layer_idx",
    "dim0",
    "dim1",
    "probe_values",
]

PARAMETER_STAGE_PLAN_FIELDS = PARAMETER_PROBE_FIELDS

FRONTIER_PARAMETER_STREAM_FIELDS = [
    "version",
    "ordinal",
    "layer_idx",
    "stage_id",
    "topology_row",
    "logical_slot",
    "physical_id",
    "checkpoint_byte_offset",
    "source_byte_offset",
    "probe_values",
    "probe_byte_count",
]

D24_BACKWARD_PLAN_FIELDS = [
    "version",
    "reverse_ordinal",
    "layer_idx",
    "forward_ordinal",
    "has_value_embed",
    "has_predecessor",
    "q_topology_row",
    "k_topology_row",
    "v_topology_row",
    "proj_topology_row",
    "ve_gate_topology_row",
    "mlp_fc_topology_row",
    "mlp_proj_topology_row",
    "q_param_slot",
    "k_param_slot",
    "v_param_slot",
    "proj_param_slot",
    "ve_gate_param_slot",
    "mlp_fc_param_slot",
    "mlp_proj_param_slot",
    "q_scratch_grad_slot",
    "k_scratch_grad_slot",
    "v_scratch_grad_slot",
    "proj_scratch_grad_slot",
    "ve_gate_scratch_grad_slot",
    "mlp_fc_scratch_grad_slot",
    "mlp_proj_scratch_grad_slot",
    "q_accum_grad_slot",
    "k_accum_grad_slot",
    "v_accum_grad_slot",
    "proj_accum_grad_slot",
    "ve_gate_accum_grad_slot",
    "mlp_fc_accum_grad_slot",
    "mlp_proj_accum_grad_slot",
    "saved_hidden_slot",
    "ln1_slot",
    "res1_slot",
    "ln2_slot",
    "res2_slot",
    "token_rows",
    "model_dim",
    "mlp_dim",
    "head_count",
    "head_dim",
    "attention_window",
    "output_grad_physical_id",
    "input_grad_physical_id",
    "recompute_stage_mask",
    "backward_stage_mask",
]

LAYER_PROBE_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "attention_window",
    "topology_row",
    "param_slot",
    "activation_workspace_row",
    "activation_slot",
    "scratch_slot",
    "checkpoint_offset",
    "count",
    "byte_count",
    "kind_id",
    "head_count",
    "gate_channels",
    "head_dim",
    "probe_values",
    "thread_count",
    "grid_blocks",
    "stage_plan_row",
]

VALUE_EMBED_STREAM_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "value_embed_topology_row",
    "value_embed_param_slot",
    "value_embed_checkpoint_offset",
    "value_embed_param_offset",
    "vocab_row",
    "model_dim",
    "source_values",
    "source_byte_count",
    "stream_values",
    "stream_byte_count",
    "stream_workspace_row",
    "stream_slot",
    "tile_slot",
    "output_slot",
    "thread_count",
    "grid_blocks",
    "source_resident_flag",
    "accum_activation_row",
    "accum_activation_slot",
    "accum_token_row",
    "accum_values",
    "accum_byte_count",
    "accum_verify_slot",
    "accum_thread_count",
    "accum_grid_blocks",
    "accum_token_rows",
    "accum_row_stride",
    "residual_attention_row",
    "residual_attention_slot",
    "residual_output_row",
    "residual_output_slot",
    "residual_verify_slot",
    "residual_values",
    "residual_byte_count",
    "residual_thread_count",
    "residual_grid_blocks",
    "residual_token_rows",
    "residual_row_stride",
    "rms_input_row",
    "rms_input_slot",
    "rms_output_row",
    "rms_output_slot",
    "rms_values",
    "rms_byte_count",
    "rms_thread_count",
    "rms_grid_blocks",
    "rms_token_rows",
    "rms_row_stride",
    "rms_epsilon_f32_bits",
    "mlp_fc_topology_row",
    "mlp_fc_param_slot",
    "mlp_fc_checkpoint_offset",
    "mlp_fc_param_offset",
    "mlp_fc_weight_values",
    "mlp_fc_weight_byte_count",
    "mlp_input_row",
    "mlp_input_slot",
    "mlp_fc_output_row",
    "mlp_fc_output_slot",
    "mlp_activation_output_row",
    "mlp_activation_output_slot",
    "mlp_token_rows",
    "mlp_input_dim",
    "mlp_output_dim",
    "mlp_matmul_thread_x",
    "mlp_matmul_grid_x",
    "mlp_activation_thread_count",
    "mlp_activation_grid_blocks",
    "mlp_proj_topology_row",
    "mlp_proj_param_slot",
    "mlp_proj_checkpoint_offset",
    "mlp_proj_param_offset",
    "mlp_proj_weight_values",
    "mlp_proj_weight_byte_count",
    "mlp_proj_input_row",
    "mlp_proj_input_slot",
    "mlp_proj_output_row",
    "mlp_proj_output_slot",
    "mlp_residual_input_row",
    "mlp_residual_input_slot",
    "mlp_res2_output_row",
    "mlp_res2_output_slot",
    "mlp_proj_token_rows",
    "mlp_proj_input_dim",
    "mlp_proj_output_dim",
    "mlp_proj_matmul_thread_x",
    "mlp_proj_matmul_grid_x",
    "mlp_residual_thread_count",
    "mlp_residual_grid_blocks",
    "mlp_proj_output_values",
]

INTERLAYER_PROBE_FIELDS = [
    "source_layer_idx",
    "next_layer_idx",
    "resid_topology_row",
    "resid_param_slot",
    "resid_checkpoint_offset",
    "resid_param_offset",
    "x0_topology_row",
    "x0_param_slot",
    "x0_checkpoint_offset",
    "x0_param_offset",
    "scalar_index",
    "resid_scalar_f32_bits",
    "x0_scalar_f32_bits",
    "current_input_row",
    "current_input_slot",
    "x0_input_row",
    "x0_input_slot",
    "blend_output_row",
    "blend_output_slot",
    "norm_output_row",
    "norm_output_slot",
    "token_rows",
    "row_stride",
    "values",
    "byte_count",
    "blend_thread_count",
    "blend_grid_blocks",
    "norm_thread_count",
    "norm_grid_blocks",
    "norm_epsilon_f32_bits",
]

ATTENTION_PROJECTION_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "input_row",
    "input_slot",
    "token_rows",
    "input_dim",
    "output_dim",
    "weight_values",
    "weight_byte_count",
    "matmul_thread_x",
    "matmul_grid_x",
    "output_values",
    "head_count",
    "head_dim",
    "q_topology_row",
    "q_param_slot",
    "q_checkpoint_offset",
    "q_param_offset",
    "q_output_row",
    "q_output_slot",
    "k_topology_row",
    "k_param_slot",
    "k_checkpoint_offset",
    "k_param_offset",
    "k_output_row",
    "k_output_slot",
    "v_topology_row",
    "v_param_slot",
    "v_checkpoint_offset",
    "v_param_offset",
    "v_output_row",
    "v_output_slot",
]

VALUE_RESIDUAL_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "gate_topology_row",
    "gate_param_slot",
    "gate_checkpoint_offset",
    "gate_param_offset",
    "gate_weight_values",
    "gate_weight_byte_count",
    "value_embed_topology_row",
    "value_embed_param_slot",
    "value_embed_checkpoint_offset",
    "value_embed_param_offset",
    "value_embed_source_values",
    "value_embed_source_byte_count",
    "input_row",
    "input_slot",
    "v_output_row",
    "v_output_slot",
    "stream_workspace_row",
    "stream_workspace_slot",
    "token_rows",
    "head_count",
    "head_dim",
    "gate_channels",
    "stream_values",
    "stream_byte_count",
    "thread_count",
    "grid_blocks",
    "gate_scale_f32_bits",
]

ROTARY_QK_FIELDS = [
    "layer_idx",
    "token_rows",
    "head_count",
    "head_dim",
    "rotary_dim",
    "position_count",
    "theta_f32_bits",
    "q_output_row",
    "q_output_slot",
    "k_output_row",
    "k_output_slot",
    "trig_values",
    "trig_byte_count",
    "thread_count",
    "grid_blocks",
    "epsilon_f32_bits",
    "scale_f32_bits",
    "output_values",
]

ATTENTION_SCORE_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "attention_window",
    "token_rows",
    "head_count",
    "head_dim",
    "q_output_row",
    "q_output_slot",
    "k_output_row",
    "k_output_slot",
    "scores_workspace_row",
    "scores_workspace_slot",
    "scores_workspace_values",
    "scores_workspace_byte_count",
    "probe_values",
    "probe_byte_count",
    "scale_f32_bits",
    "masked_f32_bits",
    "thread_count",
    "grid_blocks",
    "causal",
]

ATTENTION_VALUE_FIELDS = [
    "layer_idx",
    "token_rows",
    "head_count",
    "head_dim",
    "score_probe_values",
    "score_probe_byte_count",
    "probs_workspace_row",
    "probs_workspace_slot",
    "probs_workspace_values",
    "probs_workspace_byte_count",
    "probs_probe_values",
    "probs_probe_byte_count",
    "v_output_row",
    "v_output_slot",
    "attn_output_row",
    "attn_output_slot",
    "attn_workspace_values",
    "attn_workspace_byte_count",
    "output_values",
    "output_byte_count",
    "softmax_rows",
    "softmax_cols",
    "softmax_thread_count",
    "softmax_grid_blocks",
    "aggregate_thread_count",
    "aggregate_grid_blocks",
    "masked_probability_f32_bits",
    "row_sum_f32_bits",
]

ATTENTION_OUTPUT_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "proj_topology_row",
    "proj_param_slot",
    "proj_checkpoint_offset",
    "proj_param_offset",
    "weight_values",
    "weight_byte_count",
    "input_row",
    "input_slot",
    "projection_output_row",
    "projection_output_slot",
    "residual_input_row",
    "residual_input_slot",
    "res1_output_row",
    "res1_output_slot",
    "token_rows",
    "input_dim",
    "output_dim",
    "matmul_thread_x",
    "matmul_grid_x",
    "residual_thread_count",
    "residual_grid_blocks",
    "output_values",
]

BLOCK_MLP_FIELDS = [
    "layer_idx",
    "layer_param_row",
    "res1_input_row",
    "res1_input_slot",
    "ln2_output_row",
    "ln2_output_slot",
    "token_rows",
    "model_dim",
    "model_values",
    "model_byte_count",
    "norm_epsilon_f32_bits",
    "norm_thread_count",
    "norm_grid_blocks",
    "fc_topology_row",
    "fc_param_slot",
    "fc_checkpoint_offset",
    "fc_param_offset",
    "fc_weight_values",
    "fc_weight_byte_count",
    "fc_output_row",
    "fc_output_slot",
    "activation_output_row",
    "activation_output_slot",
    "mlp_dim",
    "mlp_values",
    "mlp_byte_count",
    "fc_matmul_thread_x",
    "fc_matmul_grid_x",
    "activation_thread_count",
    "activation_grid_blocks",
    "proj_topology_row",
    "proj_param_slot",
    "proj_checkpoint_offset",
    "proj_param_offset",
    "proj_weight_values",
    "proj_weight_byte_count",
    "proj_output_row",
    "proj_output_slot",
    "res2_output_row",
    "res2_output_slot",
    "proj_matmul_thread_x",
    "proj_matmul_grid_x",
    "residual_thread_count",
    "residual_grid_blocks",
]

LAYER_FORWARD_PLAN_FIELDS = [
    "plan_version",
    "ordinal",
    "layer_idx",
    "source_layer_idx",
    "attention_window",
    "has_value_embed",
    "saved_hidden_row",
    "saved_hidden_slot",
    "ln1_row",
    "ln1_slot",
    "q_topology_row",
    "q_param_slot",
    "k_topology_row",
    "k_param_slot",
    "v_topology_row",
    "v_param_slot",
    "proj_topology_row",
    "proj_param_slot",
    "ve_gate_topology_row",
    "ve_gate_param_slot",
    "value_embed_topology_row",
    "value_embed_param_slot",
    "mlp_fc_topology_row",
    "mlp_fc_param_slot",
    "mlp_proj_topology_row",
    "mlp_proj_param_slot",
    "res2_row",
    "res2_slot",
    "token_rows",
    "row_stride",
    "norm_epsilon_f32_bits",
    "norm_thread_count",
    "norm_grid_blocks",
    "q_output_row",
    "q_output_slot",
    "k_output_row",
    "k_output_slot",
    "v_output_row",
    "v_output_slot",
    "projection_thread_x",
    "projection_grid_x",
    "value_stream_row",
    "value_stream_slot",
    "head_count",
    "head_dim",
    "value_gate_channels",
    "value_thread_count",
    "value_grid_blocks",
    "value_gate_scale_f32_bits",
    "rotary_head_count",
    "rotary_head_dim",
    "rotary_dim",
    "rotary_position_count",
    "rotary_trig_byte_count",
    "rotary_thread_count",
    "rotary_grid_blocks",
    "rotary_epsilon_f32_bits",
    "rotary_scale_f32_bits",
    "score_workspace_row",
    "score_workspace_slot",
    "score_probe_values",
    "score_probe_byte_count",
    "score_scale_f32_bits",
    "score_masked_f32_bits",
    "score_thread_count",
    "score_grid_blocks",
    "score_causal",
    "probs_workspace_row",
    "probs_workspace_slot",
    "probs_probe_values",
    "probs_probe_byte_count",
    "attn_output_row",
    "attn_output_slot",
    "attn_output_values",
    "attn_output_byte_count",
    "softmax_rows",
    "softmax_cols",
    "softmax_thread_count",
    "softmax_grid_blocks",
    "aggregate_thread_count",
    "aggregate_grid_blocks",
    "attention_projection_row",
    "attention_projection_slot",
    "res1_row",
    "res1_slot",
    "attention_output_weight_byte_count",
    "attention_output_matmul_thread_x",
    "attention_output_matmul_grid_x",
    "attention_residual_thread_count",
    "attention_residual_grid_blocks",
    "ln2_row",
    "ln2_slot",
    "mlp_dim",
    "mlp_values",
    "mlp_byte_count",
    "mlp_norm_epsilon_f32_bits",
    "mlp_norm_thread_count",
    "mlp_norm_grid_blocks",
    "mlp_fc_weight_byte_count",
    "mlp_fc_output_row",
    "mlp_fc_output_slot",
    "mlp_activation_row",
    "mlp_activation_slot",
    "mlp_fc_matmul_thread_x",
    "mlp_fc_matmul_grid_x",
    "mlp_activation_thread_count",
    "mlp_activation_grid_blocks",
    "mlp_proj_weight_byte_count",
    "mlp_proj_output_row",
    "mlp_proj_output_slot",
    "mlp_proj_matmul_thread_x",
    "mlp_proj_matmul_grid_x",
    "mlp_residual_thread_count",
    "mlp_residual_grid_blocks",
    "has_successor",
    "successor_layer_idx",
    "transition_resid_param_slot",
    "transition_x0_param_slot",
    "transition_scalar_index",
    "transition_x0_input_row",
    "transition_x0_input_slot",
    "successor_saved_hidden_row",
    "successor_saved_hidden_slot",
    "successor_ln1_row",
    "successor_ln1_slot",
    "transition_blend_thread_count",
    "transition_blend_grid_blocks",
    "transition_norm_thread_count",
    "transition_norm_grid_blocks",
    "transition_norm_epsilon_f32_bits",
    "stage_mask",
]

FORWARD_RESIDENCY_PLAN_FIELDS = [
    "plan_version",
    "ordinal",
    "layer_idx",
    "hidden_parity",
    "q_logical_slot",
    "k_logical_slot",
    "v_logical_slot",
    "attention_output_logical_slot",
    "mlp_fc_logical_slot",
    "mlp_proj_logical_slot",
    "ve_gate_logical_slot",
    "q_physical_id",
    "k_physical_id",
    "v_physical_id",
    "attention_output_physical_id",
    "mlp_fc_physical_id",
    "mlp_proj_physical_id",
    "ve_gate_physical_id",
    "x0_hidden_physical_id",
    "current_hidden_physical_id",
    "successor_hidden_physical_id",
    "model_matrix_bytes",
    "mlp_matrix_bytes",
    "ve_gate_bytes",
    "hidden_buffer_bytes",
    "active_parameter_bytes",
    "parameter_capacity_bytes",
    "hidden_capacity_bytes",
    "frontier_capacity_bytes",
]

RUNTIME_POLICY_VERSION = 1
RUNTIME_POLICY_TIERS = [
    (0, 4096, 1 << 20, 1 << 20),
    (1, 4096, 256 << 20, 1 << 30),
    (2, 64 << 20, 1 << 30, 6 << 30),
    # tier 3: for larger device_batch on big GPUs (>=24GB free). db>16 doubles the micro_token_count
    # workspace buffers (e.g. fc -> 1.6GB at db=32) past tier-2's 1GB/row cap -> they get skipped ->
    # null ptr -> crash. This tier lifts row_max to 3GB + residency cap to 22GB so those whitelisted
    # buffers allocate; the non-whitelisted attention slots (6.4GB at db=32) stay skipped either way.
    # The tier picker takes the largest tier whose cap <= free mem, so small GPUs still get tier<=2.
    (3, 64 << 20, 3 << 30, 22 << 30),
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
    "bf16": 2,
}
DTYPE_SIZE = {"f32": 4, "i32": 4, "bf16": 2}

# D24_BF16_ACT: activation-workspace slots stored bf16 (halved). Env-gated so the default
# plan is byte-identical. Grows as bf16 slices land (Slice 1: mlp_act).
BF16_ACT_SLOTS = set()
if os.environ.get("D24_BF16_ACT") == "1":
    BF16_ACT_SLOTS = {"mlp_act"}

# D24_BF16_ACT also stores the attention scores buffer (d_attention_scores, reused for dscores)
# bf16 -- halve its allocation byte count (probe_values*2 not *4). Separate from the activation
# workspace plan: d_attention_scores is cuMemAlloc'd directly from SCORE_PROBE_BYTE_COUNT.
SCORES_BF16 = os.environ.get("D24_BF16_ACT") == "1"
SCORE_DTYPE_BYTES = 2 if SCORES_BF16 else 4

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
    "mlp_act": 20,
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
KIND_NAMES = {value: name for name, value in KIND.items()}

OPT_GROUP = {
    "lm_head": 0,
    "wte": 1,
    "value_embed": 2,
    "resid_lambdas": 3,
    "x0_lambdas": 4,
    "smear": 5,
}

ADAMW_COVERAGE_FIXTURE = 0
ADAMW_COVERAGE_TRANSITION_SCALAR = 1
ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE = 2
ADAMW_COVERAGE_VALUE_STREAM_SAMPLE = 3
ADAMW_COVERAGE_LM_HEAD_SAMPLE = 4
ADAMW_SOURCE_NONE = -1
ADAMW_SOURCE_TRANSITION_SCALARS = 0
ADAMW_SOURCE_BACKWARD_X0 = 1
ADAMW_SOURCE_BACKWARD_VALUE_STREAM = 2
ADAMW_SOURCE_BACKWARD_LM_HEAD = 3
ADAMW_BOUNDED_SAMPLE_VALUES = 3072
ADAMW_LM_HEAD_BOUND_VOCAB_ROWS = 32768
ADAMW_LM_HEAD_BOUNDED_SAMPLE_VALUES = ADAMW_LM_HEAD_BOUND_VOCAB_ROWS * 1536
ADAMW_CHUNK_SAMPLE_VALUES = 9437184
ADAMW_MAX_BOUNDED_SAMPLE_VALUES = ADAMW_CHUNK_SAMPLE_VALUES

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
    final_lr_frac: float = 0.05
    weight_decay: float = 0.28
    embedding_lr: float = 0.3
    unembedding_lr: float = 0.008
    matrix_lr: float = 0.02
    scalar_lr: float = 0.5
    bounded_token_rows: int = 2
    real_gradient_contributions: bool = False
    eval_windows: int = 0  # 0 => world_size val rows (existing behaviour)
    native_embeddings: bool = False


SCHEDULE_CASES = [
    # Complete byte-vocabulary models for native corpus / generation workflows.
    # Every context row is trained; these are not the two-row diagnostic probes.
    ScheduleConfig(
        name="native_byte_small",
        depth=4,
        aspect_ratio=32,
        head_dim=64,
        seq_len=32,
        vocab_size=256,
        device_batch_size=1,
        world_size=1,
        total_batch_size=32,
        eval_tokens=64,
        target_param_data_ratio=2.0,
        bounded_token_rows=32,
        real_gradient_contributions=True,
        eval_windows=2,
        native_embeddings=True,
    ),
    ScheduleConfig(
        name="native_byte_medium",
        depth=6,
        aspect_ratio=32,
        head_dim=64,
        seq_len=64,
        vocab_size=256,
        device_batch_size=1,
        world_size=1,
        total_batch_size=64,
        eval_tokens=128,
        target_param_data_ratio=2.0,
        bounded_token_rows=64,
        real_gradient_contributions=True,
        eval_windows=2,
        native_embeddings=True,
    ),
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
        name="nanochat_4080_smoke",
        depth=8,
        seq_len=1024,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
    ),
    ScheduleConfig(
        name="nanochat_4080_local",
        depth=12,
        seq_len=1024,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
    ),
    ScheduleConfig(
        name="nanochat_4080_local_ctx8",
        depth=12,
        seq_len=1024,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
        bounded_token_rows=8,
    ),
    ScheduleConfig(
        name="nanochat_4080_local_gpt2_ctx8",
        depth=12,
        seq_len=1024,
        vocab_size=50257,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
        bounded_token_rows=8,
    ),
    ScheduleConfig(
        name="nanochat_4080_local_gpt2_ctx8_accum4",
        depth=12,
        seq_len=1024,
        vocab_size=50257,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=4096,
        eval_tokens=1024,
        bounded_token_rows=8,
        real_gradient_contributions=True,
        eval_windows=3,
    ),
    ScheduleConfig(
        name="nanochat_4080_local_gpt2_ctx32",
        depth=12,
        seq_len=1024,
        vocab_size=50257,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
        bounded_token_rows=32,
    ),
    ScheduleConfig(
        # full-width local profile: the transformer window spans 768 token
        # rows (every position trains); kept alongside seq1024 as the profile
        # where weight-gradient samples are exactly weight-sized.
        name="nanochat_4080_local_gpt2_seq768",
        depth=12,
        seq_len=1024,
        vocab_size=50257,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
        bounded_token_rows=768,
    ),
    ScheduleConfig(
        # full GPT-2 context: the transformer window spans the whole
        # 1024-token sequence; weight-gradient samples are capped to the
        # weight tensors (min(probe, weight)) on both runtime and checker
        name="nanochat_4080_local_gpt2_seq1024",
        depth=12,
        seq_len=1024,
        vocab_size=50257,
        target_param_data_ratio=2.0,
        device_batch_size=1,
        world_size=1,
        total_batch_size=1024,
        eval_tokens=1024,
        bounded_token_rows=1024,
    ),
    ScheduleConfig(
        name="nanochat_d24_speedrun",
        depth=24,
        target_param_data_ratio=8.0,
        device_batch_size=16,
        world_size=8,
        # feed the real per-microstep backward gradients (like the accum4
        # profile) rather than the 0.5x-scaled fixture placeholder, so the
        # reduction consumes the runtime's microstep_<m>_rank_<r> images and
        # no base gradient image is required.
        real_gradient_contributions=True,
    ),
    ScheduleConfig(
        # wide d24 profile: 512-token window makes the step matmul-dominated
        # (real training shape) and wmma-eligible (512 % 16 == 0). Kept as the
        # mid-width throughput profile; the bounded 2-row speedrun profile
        # remains the bit-exact verification vehicle.
        name="nanochat_d24_speedrun_seq512",
        depth=24,
        target_param_data_ratio=8.0,
        device_batch_size=16,
        world_size=8,
        real_gradient_contributions=True,
        bounded_token_rows=512,
    ),
    ScheduleConfig(
        # FULL nanochat context: token_rows == seq_len == 2048, so the SSSL
        # window pattern is finally active (18 layers see a 512-token window,
        # 6 see the full 2048) and attention is the real O(seq^2) shape. This
        # is the parity profile for the speedrun comparison. Only links in RACE
        # trim: the diagnostic backward row samples cost 1.18MB/token-row of
        # .bss and would blow the +-2GB R_X86_64_32S relocation range.
        name="nanochat_d24_speedrun_seq2048",
        depth=24,
        target_param_data_ratio=8.0,
        device_batch_size=16,
        world_size=8,
        real_gradient_contributions=True,
        bounded_token_rows=2048,
    ),
]


def apply_env_overrides(config):
    """Env-var overrides applied at generation time (main + schedule_config_by_name).
    - D24_BOUNDED_TOKEN_ROWS_OVERRIDE: per-microstep token budget (mult of 64; note it
      is capped at seq_len downstream, so >seq_len only sizes the AdamW grad sample).
    - D24_DEVICE_BATCH_SIZE_OVERRIDE: sequences per microstep. grad_accum auto-recomputes
      from total_batch, so device_batch_size=1 => 512 microsteps of one full 2048-tok
      sequence = a FULL SWEEP of the global batch at low per-step memory (one sequence at
      a time). Total batch is unchanged, so the LR schedule holds.

    Scoped to the config named by BENCHMARK_PREFIX (or D24_OVERRIDE_TARGET) so generating
    the full case list only reshapes the one being trained -- the others stay default."""
    target = os.environ.get("D24_OVERRIDE_TARGET") or os.environ.get("BENCHMARK_PREFIX")
    if target and config.name != target:
        return config
    changes = {}
    if os.environ.get("NATIVE_EMBEDDINGS") == "1":
        changes["native_embeddings"] = True
        changes["real_gradient_contributions"] = True
    override = os.environ.get("D24_BOUNDED_TOKEN_ROWS_OVERRIDE")
    if override:
        rows = int(override)
        if rows % 64 != 0 or rows <= 0:
            raise ValueError(
                f"D24_BOUNDED_TOKEN_ROWS_OVERRIDE={rows} must be a positive multiple of 64"
            )
        changes["bounded_token_rows"] = rows
    dbs = os.environ.get("D24_DEVICE_BATCH_SIZE_OVERRIDE")
    if dbs:
        n = int(dbs)
        if n <= 0:
            raise ValueError(f"D24_DEVICE_BATCH_SIZE_OVERRIDE={n} must be positive")
        changes["device_batch_size"] = n
    return replace(config, **changes) if changes else config


def schedule_config_by_name(name):
    for config in SCHEDULE_CASES:
        if config.name == name:
            return apply_env_overrides(config)
    known = ", ".join(config.name for config in SCHEDULE_CASES)
    raise KeyError(f"unknown schedule profile {name!r}; known profiles: {known}")


def selected_schedule_cases():
    """Build just the requested model, avoiding unrelated large fixture output."""
    name = os.environ.get("BENCHMARK_PREFIX", "").strip()
    if name:
        return [schedule_config_by_name(name)]
    return [apply_env_overrides(config) for config in SCHEDULE_CASES]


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
    short = seq_len // 4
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


def optimizer_group_index(config):
    dim = model_dim(config.depth, config.aspect_ratio, config.head_dim)
    n_kv_head = dim // config.head_dim
    muon_groups = muon_optimizer_groups(dim, n_kv_head)
    rows = [
        [group_id, OPTIMIZER_ADAMW, 0, 0, 0, 0]
        for group_id in range(len(OPT_GROUP))
    ]
    for (dim0, dim1), group_id in sorted(muon_groups.items(), key=lambda item: item[1]):
        reduction_dim = -1 if dim0 >= dim1 else -2
        rows.append([group_id, OPTIMIZER_MUON, dim0, dim1, 5, reduction_dim])
    return np.array(rows, dtype=np.int64)


def optimizer_lr_multiplier(step_idx, num_iterations, warmup_steps, warmdown_iters, final_lr_frac):
    if step_idx < warmup_steps:
        return (step_idx + 1) / warmup_steps
    if step_idx <= num_iterations - warmdown_iters:
        return 1.0
    progress = (num_iterations - step_idx) / warmdown_iters
    return progress + (1.0 - progress) * final_lr_frac


def optimizer_muon_momentum(step_idx, num_iterations, warmdown_iters):
    warmdown_start = num_iterations - warmdown_iters
    if step_idx < 400:
        frac = step_idx / 400
        return (1.0 - frac) * 0.85 + frac * 0.97
    if step_idx >= warmdown_start:
        progress = (step_idx - warmdown_start) / warmdown_iters
        return 0.97 * (1.0 - progress) + 0.90 * progress
    return 0.97


def optimizer_schedule(config, i64, f64):
    group_rows = optimizer_group_index(config)
    dim = model_dim(config.depth, config.aspect_ratio, config.head_dim)
    dmodel_lr_scale = (dim / 768) ** -0.5
    batch_lr_scale = f64["batch_lr_scale"]
    adamw = {
        OPT_GROUP["lm_head"]: (config.unembedding_lr * batch_lr_scale * dmodel_lr_scale, 0.8, 0.96, 1e-10, 0.01),
        OPT_GROUP["wte"]: (config.embedding_lr * batch_lr_scale * dmodel_lr_scale, 0.8, 0.995, 1e-10, 0.001),
        OPT_GROUP["value_embed"]: (config.embedding_lr * batch_lr_scale * dmodel_lr_scale * 0.5, 0.8, 0.995, 1e-10, 0.01),
        OPT_GROUP["resid_lambdas"]: (config.scalar_lr * batch_lr_scale * 0.01, 0.8, 0.95, 1e-10, 0.05),
        OPT_GROUP["x0_lambdas"]: (config.scalar_lr * batch_lr_scale, 0.96, 0.95, 1e-10, 0.0),
        OPT_GROUP["smear"]: (0.2, 0.8, 0.95, 1e-10, 0.0),
    }
    # vectorized over steps: the scalar per-step loop was ~1.3M iterations of
    # numpy scalar ops across all profiles and dominated every gate's Python
    # time; the array formulation below reproduces it byte-identically
    num_iterations = i64["num_iterations"]
    warmup_steps = i64["warmup_steps"]
    warmdown_iters = i64["warmdown_iters"]
    steps = np.arange(num_iterations, dtype=np.float64)
    warm = (steps + 1.0) / warmup_steps
    warmdown_progress = (num_iterations - steps) / warmdown_iters
    down = warmdown_progress + (1.0 - warmdown_progress) * config.final_lr_frac
    lr_multiplier = np.where(
        steps < warmup_steps,
        warm,
        np.where(steps <= num_iterations - warmdown_iters, 1.0, down),
    )
    momentum_frac = steps / 400
    momentum_early = (1.0 - momentum_frac) * 0.85 + momentum_frac * 0.97
    warmdown_start = num_iterations - warmdown_iters
    momentum_progress = (steps - warmdown_start) / warmdown_iters
    momentum_late = 0.97 * (1.0 - momentum_progress) + 0.90 * momentum_progress
    muon_momentum = np.where(
        steps < 400,
        momentum_early,
        np.where(steps >= warmdown_start, momentum_late, 0.97),
    )
    muon_weight_decay = f64["weight_decay_scaled"] * 0.5 * (
        1.0 + np.cos(np.float64(math.pi) * steps / num_iterations)
    )
    # float32 exponents keep the power in powf, matching the scalar loop's
    # np.float32 ** int semantics bit-for-bit
    adam_steps = np.arange(1, num_iterations + 1, dtype=np.float32)

    rows = np.empty(
        (num_iterations, group_rows.shape[0], len(OPTIMIZER_SCHEDULE_FIELDS)),
        dtype=np.float32,
    )
    for group_row in group_rows:
        group_id, optimizer_kind, dim0, dim1, _, _ = group_row.tolist()
        group = rows[:, group_id]
        if optimizer_kind == OPTIMIZER_ADAMW:
            base_lr, beta1, beta2, eps, weight_decay = adamw[group_id]
            beta1_f32 = np.float32(beta1)
            beta2_f32 = np.float32(beta2)
            group[:, 0] = base_lr * lr_multiplier
            group[:, 1] = beta1_f32
            group[:, 2] = beta2_f32
            group[:, 3] = eps
            group[:, 4] = weight_decay
            group[:, 5] = np.float32(1.0) - beta1_f32**adam_steps
            group[:, 6] = np.float32(1.0) - beta2_f32**adam_steps
        else:
            shape_scale = math.sqrt(max(1.0, dim0 / dim1))
            group[:, 0] = config.matrix_lr * batch_lr_scale * shape_scale * lr_multiplier
            group[:, 1] = muon_momentum
            group[:, 2] = 0.9
            group[:, 3] = 0.0
            group[:, 4] = muon_weight_decay
            group[:, 5] = 0.0
            group[:, 6] = 0.0
    return rows


def optimizer_state_index(topology_rows, optimizer_group_rows):
    optimizer_kinds = {
        int(row[0]): int(row[1]) for row in optimizer_group_rows
    }
    rows = []
    state_offset = 0
    for state_id in range(CHECKPOINT_STATES):
        for topology_row, row in enumerate(topology_rows):
            tensor_id, kind_id, layer_idx, group_id, _, param_count, dim0, dim1 = row.tolist()
            count = param_count
            if state_id == 2 and optimizer_kinds[group_id] == OPTIMIZER_MUON:
                count = dim0 if dim0 >= dim1 else dim1
            rows.append(
                [
                    tensor_id,
                    state_id,
                    topology_row,
                    state_offset,
                    count,
                    kind_id,
                    layer_idx,
                    group_id,
                    dim0,
                    dim1,
                ]
            )
            state_offset += count
    return np.array(rows, dtype=np.int64)


def _d24_muon_plan(topology_rows, frontier_stream_rows, optimizer_state_rows, kind_id=None):
    rows = []
    for stream_row in frontier_stream_rows:
        topology_row = int(stream_row[4])
        topology = topology_rows[topology_row]
        if kind_id is not None and int(topology[1]) != kind_id:
            continue
        state_rows = optimizer_state_rows[optimizer_state_rows[:, 2] == topology_row]
        momentum_row = state_rows[state_rows[:, 1] == 1][0]
        second_row = state_rows[state_rows[:, 1] == 2][0]
        dim0, dim1 = int(topology[6]), int(topology[7])
        rows.append(
            [
                len(rows),
                int(stream_row[2]),
                topology_row,
                int(stream_row[1]),
                int(stream_row[8]),
                int(stream_row[7]),
                int(momentum_row[3]) * 4,
                int(second_row[3]) * 4,
                int(topology[5]),
                int(second_row[4]),
                dim0,
                dim1,
                int(topology[3]),
                int(dim0 > dim1),
                int(dim0 >= dim1),
            ]
        )
    return np.array(rows, dtype=np.int64)


def d24_muon_gate_plan(topology_rows, frontier_stream_rows, optimizer_state_rows):
    return _d24_muon_plan(
        topology_rows,
        frontier_stream_rows,
        optimizer_state_rows,
        KIND["attn_ve_gate"],
    )


def d24_muon_matrix_plan(topology_rows, frontier_stream_rows, optimizer_state_rows):
    return _d24_muon_plan(topology_rows, frontier_stream_rows, optimizer_state_rows)


def d24_gradient_reduction_plan(frontier_stream_rows, schedule_i64):
    contribution_count = schedule_i64["grad_accum_steps"] * schedule_i64["world_size"]
    rows = []
    for stream_row in frontier_stream_rows:
        rows.append(
            [
                len(rows),
                int(stream_row[1]),
                int(stream_row[2]),
                int(stream_row[3]),
                int(stream_row[7]),
                int(stream_row[9]),
                int(stream_row[10]),
                schedule_i64["grad_accum_steps"],
                schedule_i64["world_size"],
                contribution_count,
                contribution_count,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_gradient_contribution_plan(schedule_i64, source_image_stride=0, real=False):
    grad_accum_steps = int(schedule_i64["grad_accum_steps"])
    world_size = int(schedule_i64["world_size"])
    contribution_count = grad_accum_steps * world_size
    rows = []
    for ordinal in range(contribution_count):
        if real:
            # training semantics: every contribution is a real per-microstep
            # backward with unit scale; the reducer's divisor takes the mean
            scale = np.float32(1.0)
            source_kind = D24_GRADIENT_SOURCE_KIND_REAL_BACKWARD
        else:
            scale = np.float32(
                (np.float32(ordinal) + np.float32(contribution_count / 2))
                / np.float32(contribution_count)
            )
            source_kind = D24_GRADIENT_SOURCE_KIND_FIXTURE
        rows.append(
            [
                ordinal,
                ordinal // world_size,
                ordinal % world_size,
                source_kind,
                ordinal,
                ordinal * int(source_image_stride),
                int(np.asarray(scale, dtype=np.float32).view(np.uint32)),
                contribution_count,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_gradient_contribution_materialization_plan(
    reduction_rows,
    contribution_rows,
    matrix_rows,
):
    first_row_by_shape = {}
    for row in matrix_rows:
        shape = (int(row[10]), int(row[11]))
        first_row_by_shape.setdefault(shape, int(row[0]))
    representative_rows = set(first_row_by_shape.values())

    rows = []
    for reduction_row in reduction_rows:
        reduction_ordinal = int(reduction_row[0])
        value_count = int(reduction_row[5])
        byte_count = int(reduction_row[6])
        representative_row = reduction_ordinal in representative_rows
        for contribution_row in contribution_rows:
            rank = int(contribution_row[2])
            full_source = rank == 0
            materialized_value_count = (
                value_count if full_source or representative_row else min(32, value_count)
            )
            rows.append(
                [
                    len(rows),
                    reduction_ordinal,
                    int(contribution_row[4]),
                    int(contribution_row[1]),
                    rank,
                    int(contribution_row[3]),
                    int(reduction_row[4]),
                    int(contribution_row[5]),
                    value_count,
                    byte_count,
                    materialized_value_count,
                    materialized_value_count * 4,
                    int(full_source),
                    int(representative_row),
                ]
            )
    return np.asarray(rows, dtype=np.int64)


def d24_gradient_contribution_materialization_report(materialization_rows):
    field = {
        name: idx
        for idx, name in enumerate(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS)
    }
    lines = [
        "# source_kind_name,source_kind,row_count,source_count,materialized_value_count,materialized_byte_count,full_source_rows,representative_rows,bounded_prefix_rows"
    ]
    for source_kind in sorted(set(int(row[field["source_kind"]]) for row in materialization_rows)):
        subset = materialization_rows[
            materialization_rows[:, field["source_kind"]] == source_kind
        ]
        full_source_rows = int(np.count_nonzero(subset[:, field["full_source"]]))
        representative_rows = int(np.count_nonzero(subset[:, field["representative_row"]]))
        full_or_representative = (
            subset[:, field["full_source"]].astype(bool)
            | subset[:, field["representative_row"]].astype(bool)
        )
        bounded_prefix_rows = int(np.count_nonzero(~full_or_representative))
        lines.append(
            ",".join(
                [
                    D24_GRADIENT_SOURCE_KIND_NAMES.get(
                        source_kind,
                        f"source_kind_{source_kind}",
                    ),
                    str(source_kind),
                    str(int(subset.shape[0])),
                    str(len(set(int(row[field["source_ordinal"]]) for row in subset))),
                    str(int(subset[:, field["materialized_value_count"]].sum())),
                    str(int(subset[:, field["materialized_byte_count"]].sum())),
                    str(full_source_rows),
                    str(representative_rows),
                    str(bounded_prefix_rows),
                ]
            )
        )
    lines.append("")
    return "\n".join(lines)


def d24_data_split_plan(schedule_i64):
    seq_len = int(schedule_i64["seq_len"])
    device_batch_size = int(schedule_i64["device_batch_size"])
    world_size = int(schedule_i64["world_size"])
    grad_accum_steps = int(schedule_i64["grad_accum_steps"])
    microbatch_tokens = device_batch_size * seq_len
    world_microbatch_tokens = microbatch_tokens * world_size
    global_batch_tokens = world_microbatch_tokens * grad_accum_steps
    train_consumed_tokens = int(schedule_i64["total_tokens"])
    val_consumed_tokens = int(schedule_i64["eval_steps"]) * world_microbatch_tokens
    train_stream_tokens = train_consumed_tokens + 1
    val_stream_tokens = val_consumed_tokens + 1
    rows = [
        [
            0,
            0,
            train_stream_tokens,
            train_consumed_tokens,
            train_consumed_tokens // seq_len,
            microbatch_tokens,
            world_microbatch_tokens,
            global_batch_tokens,
            int(schedule_i64["num_iterations"]),
            seq_len,
            device_batch_size,
            world_size,
            grad_accum_steps,
        ],
        [
            1,
            train_stream_tokens,
            val_stream_tokens,
            val_consumed_tokens,
            val_consumed_tokens // seq_len,
            microbatch_tokens,
            world_microbatch_tokens,
            world_microbatch_tokens,
            int(schedule_i64["eval_steps"]),
            seq_len,
            device_batch_size,
            world_size,
            1,
        ],
    ]
    return np.asarray(rows, dtype=np.int64)


def d24_microbatch_plan(schedule_i64, eval_windows=0):
    seq_len = int(schedule_i64["seq_len"])
    device_batch_size = int(schedule_i64["device_batch_size"])
    world_size = int(schedule_i64["world_size"])
    grad_accum_steps = int(schedule_i64["grad_accum_steps"])
    microbatch_tokens = device_batch_size * seq_len
    train_stream_offset = 0
    val_stream_offset = int(schedule_i64["total_tokens"]) + 1
    rows = []

    for microstep in range(grad_accum_steps):
        for rank in range(world_size):
            global_offset = (microstep * world_size + rank) * microbatch_tokens
            rows.append(
                [
                    0,
                    len(rows),
                    microstep,
                    rank,
                    global_offset,
                    train_stream_offset + global_offset,
                    train_stream_offset + global_offset + 1,
                    microbatch_tokens,
                    global_offset // seq_len,
                    device_batch_size,
                    seq_len,
                    device_batch_size,
                ]
            )

    # held-out validation windows: eval_windows non-overlapping slices of the
    # val corpus (defaults to world_size, preserving the single-window layout)
    val_window_count = eval_windows if eval_windows > 0 else world_size
    for window in range(val_window_count):
        global_offset = window * microbatch_tokens
        rows.append(
            [
                1,
                len(rows),
                0,
                window % world_size,
                global_offset,
                val_stream_offset + global_offset,
                val_stream_offset + global_offset + 1,
                microbatch_tokens,
                global_offset // seq_len,
                device_batch_size,
                seq_len,
                device_batch_size,
            ]
        )

    return np.asarray(rows, dtype=np.int64)


def d24_adamw_plan(topology_rows, optimizer_group_rows, optimizer_state_rows):
    optimizer_kinds = {int(row[0]): int(row[1]) for row in optimizer_group_rows}
    rows = []
    for topology_row, topology in enumerate(topology_rows):
        group_id = int(topology[3])
        if optimizer_kinds[group_id] != OPTIMIZER_ADAMW:
            continue
        state_rows = optimizer_state_rows[optimizer_state_rows[:, 2] == topology_row]
        parameter_row = state_rows[state_rows[:, 1] == 0][0]
        first_row = state_rows[state_rows[:, 1] == 1][0]
        second_row = state_rows[state_rows[:, 1] == 2][0]
        rows.append(
            [
                len(rows),
                topology_row,
                int(topology[0]),
                int(topology[1]),
                int(topology[2]),
                int(parameter_row[3]) * 4,
                int(topology[4]) * 4,
                int(first_row[3]) * 4,
                int(second_row[3]) * 4,
                int(topology[5]),
                int(topology[6]),
                int(topology[7]),
                group_id,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_gradient_reduction_plan(adamw_rows, schedule_i64):
    contribution_count = schedule_i64["grad_accum_steps"] * schedule_i64["world_size"]
    rows = []
    for adamw_row in adamw_rows:
        rows.append(
            [
                len(rows),
                int(adamw_row[0]),
                int(adamw_row[1]),
                int(adamw_row[3]),
                int(adamw_row[6]),
                int(adamw_row[9]),
                int(adamw_row[9]) * 4,
                schedule_i64["grad_accum_steps"],
                schedule_i64["world_size"],
                contribution_count,
                contribution_count,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_gradient_coverage_plan(adamw_rows, topology_meta, bounded_token_rows, *, native_embeddings=False):
    bounded_sample_values = int(bounded_token_rows) * int(topology_meta["model_dim"])
    rows = []
    for adamw_row in adamw_rows:
        kind_id = int(adamw_row[3])
        layer_idx = int(adamw_row[4])
        value_count = int(adamw_row[9])
        real_count = 0
        zero_count = 0
        fixture_count = value_count
        coverage_kind = ADAMW_COVERAGE_FIXTURE
        source_id = ADAMW_SOURCE_NONE
        source_column = -1
        source_offset = 0
        source_count = 0
        if kind_id == KIND["wte"]:
            real_count = value_count if native_embeddings else min(bounded_sample_values, value_count)
            zero_count = value_count - real_count
            fixture_count = 0
            coverage_kind = ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE
            source_id = ADAMW_SOURCE_BACKWARD_X0
            source_column = 0
            source_offset = 0
            source_count = real_count
        elif kind_id == KIND["lm_head"]:
            real_count = value_count
            fixture_count = value_count - real_count
            coverage_kind = ADAMW_COVERAGE_LM_HEAD_SAMPLE
            source_id = ADAMW_SOURCE_BACKWARD_LM_HEAD
            source_column = 0
            source_offset = 0
            source_count = real_count
        elif kind_id == KIND["value_embed"]:
            real_count = value_count if native_embeddings else min(bounded_sample_values, value_count)
            zero_count = value_count - real_count
            fixture_count = 0
            coverage_kind = ADAMW_COVERAGE_VALUE_STREAM_SAMPLE
            source_id = ADAMW_SOURCE_BACKWARD_VALUE_STREAM
            source_column = layer_idx
            source_offset = 0
            source_count = real_count
        elif kind_id in (KIND["resid_lambdas"], KIND["x0_lambdas"]):
            real_count = value_count - 1
            zero_count = 1
            fixture_count = 0
            coverage_kind = ADAMW_COVERAGE_TRANSITION_SCALAR
            source_id = ADAMW_SOURCE_TRANSITION_SCALARS
            source_column = 0 if kind_id == KIND["resid_lambdas"] else 1
            source_offset = 1
            source_count = real_count
        elif kind_id in (
            KIND["smear_gate"],
            KIND["smear_lambda"],
            KIND["backout_lambda"],
        ):
            zero_count = value_count
            fixture_count = 0
        rows.append(
            [
                int(adamw_row[0]),
                int(adamw_row[1]),
                kind_id,
                layer_idx,
                value_count,
                real_count,
                zero_count,
                fixture_count,
                coverage_kind,
                source_id,
                source_column,
                source_offset,
                source_count,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_chunk_plan(adamw_rows):
    rows = []
    output_value_offset = 0
    for adamw_row in adamw_rows:
        value_count = min(
            int(adamw_row[9]),
            ADAMW_MAX_BOUNDED_SAMPLE_VALUES,
        )
        chunk_offsets = range(0, int(adamw_row[9]), value_count)
        for value_offset in chunk_offsets:
            chunk_value_count = min(
                value_count,
                int(adamw_row[9]) - value_offset,
            )
            rows.append(
                [
                    len(rows),
                    int(adamw_row[0]),
                    int(adamw_row[1]),
                    int(adamw_row[3]),
                    int(adamw_row[4]),
                    value_offset,
                    chunk_value_count,
                    int(adamw_row[5]) + value_offset * 4,
                    int(adamw_row[6]) + value_offset * 4,
                    int(adamw_row[7]) + value_offset * 4,
                    int(adamw_row[8]) + value_offset * 4,
                    output_value_offset,
                    int(adamw_row[12]),
                ]
            )
            output_value_offset += chunk_value_count
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_chunk_coverage_plan(adamw_chunk_rows, adamw_coverage_rows):
    rows = []
    for chunk_row in adamw_chunk_rows:
        adamw_ordinal = int(chunk_row[1])
        coverage_row = adamw_coverage_rows[adamw_ordinal]
        chunk_start = int(chunk_row[5])
        chunk_count = int(chunk_row[6])
        chunk_stop = chunk_start + chunk_count
        source_start = int(coverage_row[11])
        source_count = int(coverage_row[12])
        source_stop = source_start + source_count
        zero_start = 0
        zero_stop = int(coverage_row[6])
        if int(coverage_row[8]) in (
            ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE,
            ADAMW_COVERAGE_VALUE_STREAM_SAMPLE,
        ):
            zero_start = source_stop
            zero_stop = zero_start + int(coverage_row[6])
        real_count = 0
        source_value_offset = 0
        source_id = ADAMW_SOURCE_NONE
        source_column = -1
        coverage_kind = ADAMW_COVERAGE_FIXTURE
        if int(coverage_row[8]) != ADAMW_COVERAGE_FIXTURE and source_count > 0:
            overlap_start = max(chunk_start, source_start)
            overlap_stop = min(chunk_stop, source_stop)
            if overlap_stop > overlap_start:
                real_count = overlap_stop - overlap_start
                source_value_offset = overlap_start - source_start
                source_id = int(coverage_row[9])
                source_column = int(coverage_row[10])
                coverage_kind = int(coverage_row[8])
        zero_count = 0
        if int(coverage_row[6]) > 0:
            overlap_start = max(chunk_start, zero_start)
            overlap_stop = min(chunk_stop, zero_stop)
            if overlap_stop > overlap_start:
                zero_count = overlap_stop - overlap_start
                if coverage_kind == ADAMW_COVERAGE_FIXTURE:
                    coverage_kind = int(coverage_row[8])
                    source_id = int(coverage_row[9])
                    source_column = int(coverage_row[10])
        fixture_count = chunk_count - real_count - zero_count
        rows.append(
            [
                int(chunk_row[0]),
                adamw_ordinal,
                int(chunk_row[2]),
                int(chunk_row[3]),
                int(chunk_row[4]),
                chunk_start,
                chunk_count,
                real_count,
                zero_count,
                fixture_count,
                coverage_kind,
                source_id,
                source_column,
                source_value_offset,
                real_count,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_kind_coverage_plan(adamw_coverage_rows, adamw_chunk_coverage_rows):
    rows = []
    for kind_id in sorted(set(int(row[2]) for row in adamw_coverage_rows)):
        row_subset = adamw_coverage_rows[adamw_coverage_rows[:, 2] == kind_id]
        chunk_subset = adamw_chunk_coverage_rows[
            adamw_chunk_coverage_rows[:, 3] == kind_id
        ]
        rows.append(
            [
                kind_id,
                int(row_subset.shape[0]),
                int(row_subset[:, 4].sum()),
                int(row_subset[:, 5].sum()),
                int(row_subset[:, 6].sum()),
                int(row_subset[:, 7].sum()),
                int(np.count_nonzero(row_subset[:, 5])),
                int(np.count_nonzero(row_subset[:, 6])),
                int(np.count_nonzero(row_subset[:, 7])),
                int(chunk_subset.shape[0]),
                int(np.count_nonzero(chunk_subset[:, 7])),
                int(np.count_nonzero(chunk_subset[:, 8])),
                int(np.count_nonzero(chunk_subset[:, 9])),
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def d24_adamw_kind_coverage_report(kind_coverage_rows):
    field = {
        name: idx for idx, name in enumerate(D24_ADAMW_KIND_COVERAGE_FIELDS)
    }
    lines = [
        "# kind_name,kind_id,row_count,value_count,real_value_count,zero_value_count,fixture_value_count,real_pct,zero_pct,fixture_pct,chunk_count,real_chunk_count,zero_chunk_count,fixture_chunk_count"
    ]
    for row in kind_coverage_rows:
        value_count = int(row[field["value_count"]])
        real_value_count = int(row[field["real_value_count"]])
        zero_value_count = int(row[field["zero_value_count"]])
        fixture_value_count = int(row[field["fixture_value_count"]])
        denominator = max(1, value_count)
        kind_id = int(row[field["kind_id"]])
        lines.append(
            ",".join(
                [
                    KIND_NAMES.get(kind_id, f"kind_{kind_id}"),
                    str(kind_id),
                    str(int(row[field["row_count"]])),
                    str(value_count),
                    str(real_value_count),
                    str(zero_value_count),
                    str(fixture_value_count),
                    f"{real_value_count / denominator:.9f}",
                    f"{zero_value_count / denominator:.9f}",
                    f"{fixture_value_count / denominator:.9f}",
                    str(int(row[field["chunk_count"]])),
                    str(int(row[field["real_chunk_count"]])),
                    str(int(row[field["zero_chunk_count"]])),
                    str(int(row[field["fixture_chunk_count"]])),
                ]
            )
        )
    lines.append("")
    return "\n".join(lines)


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
        dtype_size = DTYPE_SIZE[dtype]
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
        ("mlp_act", batch_mlp, batch_rows, mlp_dim, 1),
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
        dt = "bf16" if name in BF16_ACT_SLOTS else "f32"
        add(name, "reusable", -1, count, dt, dim0, dim1, dim2)

    plan = np.array(rows, dtype=np.int64)
    if plan.shape[1] != len(ACTIVATION_WORKSPACE_PLAN_FIELDS):
        raise ValueError(f"activation workspace field mismatch: {plan.shape}")
    if np.any(plan[:, 3] % 8 != 0):
        raise ValueError("activation workspace plan contains unaligned slots")
    if np.unique(plan[:, 3]).shape[0] != plan.shape[0]:
        raise ValueError("activation workspace plan contains duplicate slots")
    if np.any(plan[:, 4] <= 0):
        raise ValueError("activation workspace plan contains non-positive counts")
    expected_bytes = plan[:, 4] * np.where(plan[:, 6] == DTYPE["bf16"], 2, 4)
    if np.any(plan[:, 5] != expected_bytes):
        raise ValueError("activation workspace byte counts do not match dtype size")
    return plan


def runtime_policy(allocation_rows, activation_rows):
    policy = np.array(
        [
            [
                RUNTIME_POLICY_VERSION,
                persistent_row_max,
                workspace_row_max,
                residency_cap,
                1,
                tier_id,
                allocation_rows.shape[0],
                activation_rows.shape[0],
            ]
            for tier_id, persistent_row_max, workspace_row_max, residency_cap in RUNTIME_POLICY_TIERS
        ],
        dtype=np.int64,
    )
    if policy.shape != (len(RUNTIME_POLICY_TIERS), len(RUNTIME_POLICY_FIELDS)):
        raise ValueError(f"runtime policy shape mismatch: {policy.shape}")
    if np.any(policy[:, 1] <= 0) or np.any(policy[:, 2] <= 0) or np.any(policy[:, 3] <= 0):
        raise ValueError("runtime policy contains non-positive byte caps")
    if np.any(policy[:, 1] > policy[:, 3]) or np.any(policy[:, 2] > policy[:, 3]):
        raise ValueError("runtime policy row caps exceed residency cap")
    if not np.array_equal(policy[:, 5], np.arange(len(RUNTIME_POLICY_TIERS), dtype=np.int64)):
        raise ValueError("runtime policy tier ids must be contiguous")
    if not np.all(policy[1:, 3] > policy[:-1, 3]):
        raise ValueError("runtime policy residency caps must increase by tier")
    return policy


def parameter_probe(topology_rows, checkpoint_rows, allocation_rows):
    matches = np.flatnonzero(topology_rows[:, 1] == KIND["resid_lambdas"])
    if matches.shape[0] != 1:
        raise ValueError("expected one resid_lambdas topology row")
    topology_row = int(matches[0])
    param_allocation_row = topology_row * len(DEVICE_SLOT_INDEX_FIELDS) + BUFFER_KIND["param"]
    scratch_allocation_row = topology_row * len(DEVICE_SLOT_INDEX_FIELDS) + BUFFER_KIND["scratch_grad"]
    topology = topology_rows[topology_row]
    param_allocation = allocation_rows[param_allocation_row]
    scratch_allocation = allocation_rows[scratch_allocation_row]
    checkpoint = checkpoint_rows[topology_row]
    if int(param_allocation[2]) != topology_row or int(param_allocation[1]) != BUFFER_KIND["param"]:
        raise ValueError("parameter probe param allocation mismatch")
    if int(scratch_allocation[2]) != topology_row or int(scratch_allocation[1]) != BUFFER_KIND["scratch_grad"]:
        raise ValueError("parameter probe scratch allocation mismatch")
    if int(checkpoint[2]) != topology_row or int(checkpoint[1]) != 0:
        raise ValueError("parameter probe checkpoint mismatch")
    probe_values = min(8, int(topology[5]))
    row = np.array(
        [
            topology_row,
            param_allocation_row,
            scratch_allocation_row,
            int(param_allocation[4]),
            int(scratch_allocation[4]),
            topology_row,
            int(checkpoint[4]),
            int(topology[4]),
            int(topology[5]),
            int(topology[5]) * 4,
            int(topology[1]),
            int(topology[2]),
            int(topology[6]),
            int(topology[7]),
            probe_values,
        ],
        dtype=np.int64,
    )
    if row.shape != (len(PARAMETER_PROBE_FIELDS),):
        raise ValueError(f"parameter probe shape mismatch: {row.shape}")
    return row


def parameter_stage_plan(topology_rows, checkpoint_rows, allocation_rows):
    rows = []
    for topology_row, topology in enumerate(topology_rows):
        byte_count = int(topology[5]) * 4
        if byte_count > RUNTIME_POLICY_TIERS[0][1]:
            continue
        param_allocation_row = topology_row * len(DEVICE_SLOT_INDEX_FIELDS) + BUFFER_KIND["param"]
        scratch_allocation_row = topology_row * len(DEVICE_SLOT_INDEX_FIELDS) + BUFFER_KIND["scratch_grad"]
        param_allocation = allocation_rows[param_allocation_row]
        scratch_allocation = allocation_rows[scratch_allocation_row]
        checkpoint = checkpoint_rows[topology_row]
        if int(param_allocation[2]) != topology_row or int(param_allocation[1]) != BUFFER_KIND["param"]:
            raise ValueError(f"stage plan param allocation mismatch row={topology_row}")
        if int(scratch_allocation[2]) != topology_row or int(scratch_allocation[1]) != BUFFER_KIND["scratch_grad"]:
            raise ValueError(f"stage plan scratch allocation mismatch row={topology_row}")
        if int(checkpoint[2]) != topology_row or int(checkpoint[1]) != 0:
            raise ValueError(f"stage plan checkpoint mismatch row={topology_row}")
        probe_values = min(8, int(topology[5]))
        rows.append(
            [
                topology_row,
                param_allocation_row,
                scratch_allocation_row,
                int(param_allocation[4]),
                int(scratch_allocation[4]),
                topology_row,
                int(checkpoint[4]),
                int(topology[4]),
                int(topology[5]),
                byte_count,
                int(topology[1]),
                int(topology[2]),
                int(topology[6]),
                int(topology[7]),
                probe_values,
            ]
        )
    plan = np.array(rows, dtype=np.int64)
    if plan.shape[1] != len(PARAMETER_STAGE_PLAN_FIELDS):
        raise ValueError(f"parameter stage plan shape mismatch: {plan.shape}")
    if np.any(plan[:, 8] <= 0) or np.any(plan[:, 14] <= 0):
        raise ValueError("parameter stage plan contains non-positive counts")
    if np.any(plan[:, 14] > plan[:, 8]):
        raise ValueError("parameter stage probe count exceeds tensor count")
    return plan


def frontier_parameter_stream_plan(layer_rows, topology_rows, checkpoint_rows):
    rows = []
    source_offsets = {}
    source_bytes = 0
    stage_fields = (
        (0, 3, 11, 0),
        (1, 4, 12, 1),
        (2, 5, 13, 2),
        (3, 6, 14, 3),
        (4, 8, 16, 4),
        (5, 9, 17, 5),
    )
    for layer_idx, layer in enumerate(layer_rows):
        active = list(stage_fields[:3])
        if int(layer[2]):
            active.append((6, 7, 15, 6))
        active.extend(stage_fields[3:])
        for stage_id, topology_field, slot_field, physical_id in active:
            topology_row = int(layer[topology_field])
            values = int(topology_rows[topology_row, 5])
            byte_count = values * 4
            if stage_id not in source_offsets:
                source_offsets[stage_id] = source_bytes
                source_bytes += byte_count
            source_byte_offset = source_offsets[stage_id]
            rows.append(
                [
                    1,
                    len(rows),
                    layer_idx,
                    stage_id,
                    topology_row,
                    int(layer[slot_field]),
                    physical_id,
                    int(checkpoint_rows[topology_row, 4]) * 4,
                    source_byte_offset,
                    values,
                    byte_count,
                ]
            )
    plan = np.asarray(rows, dtype=np.int64)
    if plan.shape[1] != len(FRONTIER_PARAMETER_STREAM_FIELDS):
        raise ValueError(f"frontier parameter stream shape mismatch: {plan.shape}")
    return plan


def write_frontier_parameter_source(
    path,
    matrix_sources,
    gate_source,
):
    with path.open("wb") as handle:
        for stage_id in range(6):
            handle.write(
                np.asarray(matrix_sources[stage_id], dtype=np.float32).tobytes()
            )
        handle.write(np.asarray(gate_source, dtype=np.float32).tobytes())


def d24_backward_plan(layer_rows, device_slot_rows, forward_rows):
    rows = []

    def slot(topology_row, kind):
        if topology_row < 0:
            return -1
        return int(device_slot_rows[topology_row, BUFFER_KIND[kind]])

    for reverse_ordinal, layer_idx in enumerate(
        range(layer_rows.shape[0] - 1, -1, -1)
    ):
        layer = layer_rows[layer_idx]
        forward = forward_rows[layer_idx]
        topology = [
            int(layer[3]),
            int(layer[4]),
            int(layer[5]),
            int(layer[6]),
            int(layer[7]),
            int(layer[8]),
            int(layer[9]),
        ]
        has_value = int(layer[2])
        output_grad = reverse_ordinal & 1
        rows.append(
            [
                1,
                reverse_ordinal,
                layer_idx,
                layer_idx,
                has_value,
                int(layer_idx > 0),
                *topology,
                *[int(layer[idx]) for idx in (11, 12, 13, 14, 15, 16, 17)],
                *[slot(row, "scratch_grad") for row in topology],
                *[slot(row, "accum_grad") for row in topology],
                int(forward[7]),
                int(forward[9]),
                int(forward[84]),
                int(forward[91]),
                int(forward[27]),
                int(forward[28]),
                int(forward[29]),
                int(forward[92]),
                int(forward[49]),
                int(forward[50]),
                int(forward[4]),
                output_grad,
                output_grad ^ 1,
                int(forward[130]),
                0xFF if has_value else 0xFB,
            ]
        )
    plan = np.asarray(rows, dtype=np.int64)
    if plan.shape != (layer_rows.shape[0], len(D24_BACKWARD_PLAN_FIELDS)):
        raise ValueError(f"D24 backward plan shape mismatch: {plan.shape}")
    return plan


def layer_probe(topology_meta, layer_rows, topology_rows, checkpoint_rows, allocation_rows, activation_rows, stage_plan):
    candidates = np.flatnonzero(layer_rows[:, 2] == 1)
    if candidates.shape[0] == 0:
        raise ValueError("missing value-embed layer row")
    layer_param_row = int(candidates[0])
    layer = layer_rows[layer_param_row]
    layer_idx = int(layer[0])
    topology_row = int(layer[7])
    if topology_row < 0:
        raise ValueError("layer probe has no value-embedding gate row")
    activation_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["saved_hidden"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["saved"])
        & (activation_rows[:, 2] == layer_idx)
    )
    if activation_matches.shape[0] != 1:
        raise ValueError("layer probe activation row mismatch")
    activation_row = int(activation_matches[0])
    stage_matches = np.flatnonzero(stage_plan[:, 0] == topology_row)
    if stage_matches.shape[0] != 1:
        raise ValueError("layer probe topology row not in stage plan")
    stage_plan_row = int(stage_matches[0])
    topology = topology_rows[topology_row]
    head_count = int(topology[6])
    gate_channels = int(topology[7])
    head_dim = int(topology_meta["head_dim"])
    tile_values = head_count * gate_channels
    thread_count = 32
    grid_blocks = math.ceil(tile_values / thread_count)
    scratch_allocation_row = topology_row * len(DEVICE_SLOT_INDEX_FIELDS) + BUFFER_KIND["scratch_grad"]
    scratch_allocation = allocation_rows[scratch_allocation_row]
    checkpoint = checkpoint_rows[topology_row]
    row = np.array(
        [
            layer_idx,
            layer_param_row,
            int(layer[1]),
            topology_row,
            int(layer[15]),
            activation_row,
            int(activation_rows[activation_row, 3]),
            int(scratch_allocation[4]),
            int(checkpoint[4]),
            int(topology[5]),
            int(topology[5]) * 4,
            int(topology[1]),
            head_count,
            gate_channels,
            head_dim,
            tile_values,
            thread_count,
            grid_blocks,
            stage_plan_row,
        ],
        dtype=np.int64,
    )
    if row.shape != (len(LAYER_PROBE_FIELDS),):
        raise ValueError(f"layer probe shape mismatch: {row.shape}")
    if int(row[4]) != int(stage_plan[stage_plan_row, 3]):
        raise ValueError("layer probe param slot does not match stage plan")
    if int(row[7]) != int(stage_plan[stage_plan_row, 4]):
        raise ValueError("layer probe scratch slot does not match stage plan")
    if int(row[12]) * int(row[13]) != int(row[15]):
        raise ValueError("layer probe tile shape mismatch")
    if int(row[15]) != int(row[9]):
        raise ValueError("layer probe tile does not cover gate tensor")
    return row


def value_embed_stream_probe(
    topology_meta,
    layer_rows,
    topology_rows,
    checkpoint_rows,
    activation_rows,
    layer_probe_row,
    token_rows=2,
):
    layer_param_row = int(layer_probe_row[1])
    layer = layer_rows[layer_param_row]
    layer_idx = int(layer[0])
    topology_row = int(layer[10])
    if topology_row < 0:
        raise ValueError("stream probe has no value-embedding row")
    stream_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["x"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if stream_matches.shape[0] != 1:
        raise ValueError("stream probe workspace row mismatch")
    stream_row = int(stream_matches[0])
    attn_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["attn_proj"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if attn_matches.shape[0] != 1:
        raise ValueError("residual attention workspace row mismatch")
    attn_row = int(attn_matches[0])
    residual_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["res1"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if residual_matches.shape[0] != 1:
        raise ValueError("residual output workspace row mismatch")
    residual_row = int(residual_matches[0])
    rms_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["ln2"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if rms_matches.shape[0] != 1:
        raise ValueError("RMSNorm output workspace row mismatch")
    rms_row = int(rms_matches[0])
    fc_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["fc"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if fc_matches.shape[0] != 1:
        raise ValueError("MLP fc output workspace row mismatch")
    fc_row = int(fc_matches[0])
    activation_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["mlp_act"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if activation_matches.shape[0] != 1:
        raise ValueError("MLP activation output workspace row mismatch")
    activation_row = int(activation_matches[0])
    mlp_out_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["mlp_out"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if mlp_out_matches.shape[0] != 1:
        raise ValueError("MLP projection output workspace row mismatch")
    mlp_out_row = int(mlp_out_matches[0])
    res2_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["res2"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if res2_matches.shape[0] != 1:
        raise ValueError("MLP residual output workspace row mismatch")
    res2_row = int(res2_matches[0])
    mlp_fc_topology_row = int(layer[8])
    mlp_fc_topology = topology_rows[mlp_fc_topology_row]
    mlp_fc_checkpoint = checkpoint_rows[mlp_fc_topology_row]
    mlp_proj_topology_row = int(layer[9])
    mlp_proj_topology = topology_rows[mlp_proj_topology_row]
    mlp_proj_checkpoint = checkpoint_rows[mlp_proj_topology_row]
    topology = topology_rows[topology_row]
    checkpoint = checkpoint_rows[topology_row]
    stream_values = int(layer_probe_row[15])
    thread_count = int(layer_probe_row[16])
    grid_blocks = math.ceil(stream_values / thread_count)
    accum_token_rows = int(token_rows)
    accum_values = stream_values * accum_token_rows
    accum_grid_blocks = math.ceil(accum_values / thread_count)
    rms_values = int(topology_meta["model_dim"]) * accum_token_rows
    rms_thread_count = 256
    rms_epsilon = np.float32(2**-7)
    mlp_output_dim = 4 * int(topology_meta["model_dim"])
    mlp_values = accum_token_rows * mlp_output_dim
    mlp_matmul_thread_x = 16
    mlp_activation_thread_count = 256
    row = np.array(
        [
            layer_idx,
            layer_param_row,
            topology_row,
            int(layer[18]),
            int(checkpoint[4]),
            int(topology[4]),
            0,
            int(topology_meta["model_dim"]),
            int(topology[5]),
            int(topology[5]) * 4,
            stream_values,
            stream_values * 4,
            stream_row,
            int(activation_rows[stream_row, 3]),
            int(layer_probe_row[7]),
            int(layer_probe_row[7]),
            thread_count,
            grid_blocks,
            0,
            int(layer_probe_row[5]),
            int(layer_probe_row[6]),
            0,
            accum_values,
            accum_values * 4,
            int(activation_rows[stream_row, 3]),
            thread_count,
            accum_grid_blocks,
            accum_token_rows,
            int(topology_meta["model_dim"]),
            attn_row,
            int(activation_rows[attn_row, 3]),
            residual_row,
            int(activation_rows[residual_row, 3]),
            int(activation_rows[stream_row, 3]),
            accum_values,
            accum_values * 4,
            thread_count,
            accum_grid_blocks,
            accum_token_rows,
            int(topology_meta["model_dim"]),
            residual_row,
            int(activation_rows[residual_row, 3]),
            rms_row,
            int(activation_rows[rms_row, 3]),
            rms_values,
            rms_values * 4,
            rms_thread_count,
            accum_token_rows,
            accum_token_rows,
            int(topology_meta["model_dim"]),
            int(rms_epsilon.view(np.uint32)),
            mlp_fc_topology_row,
            int(layer[16]),
            int(mlp_fc_checkpoint[4]),
            int(mlp_fc_topology[4]),
            int(mlp_fc_topology[5]),
            int(mlp_fc_topology[5]) * 4,
            rms_row,
            int(activation_rows[rms_row, 3]),
            fc_row,
            int(activation_rows[fc_row, 3]),
            activation_row,
            int(activation_rows[activation_row, 3]),
            accum_token_rows,
            int(topology_meta["model_dim"]),
            mlp_output_dim,
            mlp_matmul_thread_x,
            math.ceil(mlp_output_dim / mlp_matmul_thread_x),
            mlp_activation_thread_count,
            math.ceil(mlp_values / mlp_activation_thread_count),
            mlp_proj_topology_row,
            int(layer[17]),
            int(mlp_proj_checkpoint[4]),
            int(mlp_proj_topology[4]),
            int(mlp_proj_topology[5]),
            int(mlp_proj_topology[5]) * 4,
            activation_row,
            int(activation_rows[activation_row, 3]),
            mlp_out_row,
            int(activation_rows[mlp_out_row, 3]),
            residual_row,
            int(activation_rows[residual_row, 3]),
            res2_row,
            int(activation_rows[res2_row, 3]),
            accum_token_rows,
            mlp_output_dim,
            int(topology_meta["model_dim"]),
            mlp_matmul_thread_x,
            math.ceil(int(topology_meta["model_dim"]) / mlp_matmul_thread_x),
            mlp_activation_thread_count,
            math.ceil(rms_values / mlp_activation_thread_count),
            rms_values,
        ],
        dtype=np.int64,
    )
    if row.shape != (len(VALUE_EMBED_STREAM_FIELDS),):
        raise ValueError(f"value embed stream shape mismatch: {row.shape}")
    if int(row[7]) != int(topology[7]):
        raise ValueError("stream probe model width mismatch")
    if int(row[10]) > int(row[7]):
        raise ValueError("stream probe exceeds one value-embed row")
    if int(row[22]) != int(row[10]) * int(row[27]):
        raise ValueError("accum probe value count mismatch")
    if int(row[28]) != int(row[7]):
        raise ValueError("accum row stride mismatch")
    if int(row[34]) != int(row[22]):
        raise ValueError("residual value count mismatch")
    if int(row[39]) != int(row[7]):
        raise ValueError("residual row stride mismatch")
    if int(row[40]) != int(row[31]):
        raise ValueError("RMSNorm input row mismatch")
    if int(row[44]) != int(row[48]) * int(row[49]):
        raise ValueError("RMSNorm value count mismatch")
    if int(row[47]) != int(row[48]):
        raise ValueError("RMSNorm grid must have one block per row")
    if int(row[49]) != int(row[7]):
        raise ValueError("RMSNorm row stride mismatch")
    if int(row[52]) != int(layer[16]):
        raise ValueError("MLP fc parameter slot mismatch")
    if int(row[55]) != int(row[64]) * int(row[65]):
        raise ValueError("MLP fc weight shape mismatch")
    if int(row[57]) != int(row[42]) or int(row[58]) != int(row[43]):
        raise ValueError("MLP input row mismatch")
    if int(row[64]) != int(row[49]):
        raise ValueError("MLP input dimension mismatch")
    if int(row[66]) != 16 or int(row[67]) != math.ceil(int(row[65]) / int(row[66])):
        raise ValueError("MLP matmul launch mismatch")
    if int(row[69]) != math.ceil(int(row[63]) * int(row[65]) / int(row[68])):
        raise ValueError("MLP activation launch mismatch")
    if int(row[71]) != int(layer[17]):
        raise ValueError("MLP projection parameter slot mismatch")
    if int(row[74]) != int(row[85]) * int(row[86]):
        raise ValueError("MLP projection weight shape mismatch")
    if int(row[76]) != int(row[61]) or int(row[77]) != int(row[62]):
        raise ValueError("MLP projection input mismatch")
    if int(row[80]) != int(row[31]) or int(row[81]) != int(row[32]):
        raise ValueError("MLP residual input mismatch")
    if int(row[88]) != math.ceil(int(row[86]) / int(row[87])):
        raise ValueError("MLP projection matmul launch mismatch")
    if int(row[90]) != math.ceil(int(row[91]) / int(row[89])):
        raise ValueError("MLP residual launch mismatch")
    return row


def rmsnorm_probe_seeds(topology_meta, token_rows=2):
    model_dim = int(topology_meta["model_dim"])
    activation = np.empty((token_rows, model_dim), dtype=np.float32)
    attention = np.empty_like(activation)
    for row in range(token_rows):
        activation[row].fill(np.float32(row + 1.0))
        attention[row].fill(np.float32(row + 4.0))
    residual = activation + attention
    return activation, attention, residual


def mlp_fc_probe_weights(topology_meta):
    input_dim = int(topology_meta["model_dim"])
    output_dim = 4 * input_dim
    weights = np.zeros((output_dim, input_dim), dtype=np.float32)
    output_idx = np.arange(output_dim)
    weights[output_idx, output_idx % input_dim] = ((output_idx % 7) - 3).astype(np.float32) / np.float32(8.0)
    return weights


def mlp_proj_probe_weights(topology_meta):
    output_dim = int(topology_meta["model_dim"])
    input_dim = 4 * output_dim
    weights = np.zeros((output_dim, input_dim), dtype=np.float32)
    output_idx = np.arange(output_dim)
    weights[output_idx, output_idx * 4] = ((output_idx % 5) - 2).astype(np.float32) / np.float32(4.0)
    return weights


def lm_head_probe_weights(topology_meta, vocab_rows=None):
    if vocab_rows is None:
        vocab_rows = int(topology_meta["padded_vocab_size"])
    model_width = int(topology_meta["model_dim"])
    token = np.arange(vocab_rows, dtype=np.float32)[:, None]
    channel = np.arange(model_width, dtype=np.float32)[None, :]
    return (
        np.float32(0.0025) * np.sin((token + np.float32(1.0)) * np.float32(0.17))
        + np.float32(0.00075) * ((channel % np.float32(29.0)) - np.float32(14.0))
    ).astype(np.float32)


def block_transition_probe(
    topology_meta,
    topology_rows,
    checkpoint_rows,
    device_slot_rows,
    activation_rows,
    source_layer_idx,
    token_rows=2,
):
    next_layer_idx = source_layer_idx + 1
    if source_layer_idx < 0 or next_layer_idx >= int(topology_meta["depth"]):
        raise ValueError(f"block transition source layer out of range: {source_layer_idx}")
    resid_matches = np.flatnonzero(topology_rows[:, 1] == KIND["resid_lambdas"])
    x0_matches = np.flatnonzero(topology_rows[:, 1] == KIND["x0_lambdas"])
    if resid_matches.shape[0] != 1 or x0_matches.shape[0] != 1:
        raise ValueError("inter-layer scalar topology mismatch")
    resid_row = int(resid_matches[0])
    x0_row = int(x0_matches[0])

    def activation_row(kind, scope, layer_idx=-1):
        matches = np.flatnonzero(
            (activation_rows[:, 0] == ACTIVATION_KIND[kind])
            & (activation_rows[:, 1] == ACTIVATION_SCOPE[scope])
            & ((activation_rows[:, 2] == layer_idx) if layer_idx >= 0 else True)
        )
        if matches.shape[0] != 1:
            raise ValueError(f"inter-layer activation row mismatch: {kind}")
        return int(matches[0])

    current_row = activation_row("res2", "reusable")
    x0_input_row = activation_row("saved_hidden", "saved", 0)
    blend_row = activation_row("saved_hidden", "saved", next_layer_idx)
    norm_row = activation_row("ln1", "reusable")
    depth = int(topology_meta["depth"])
    resid_values = np.array(
        [1.15 - (0.10 * i / max(depth - 1, 1)) for i in range(depth)], dtype=np.float32
    )
    x0_values = np.array(
        [0.20 - (0.15 * i / max(depth - 1, 1)) for i in range(depth)], dtype=np.float32
    )
    token_rows = int(token_rows)
    row_stride = int(topology_meta["model_dim"])
    values = token_rows * row_stride
    thread_count = 256
    epsilon = np.float32(2**-7)
    row = np.array(
        [
            source_layer_idx,
            next_layer_idx,
            resid_row,
            int(device_slot_rows[resid_row, BUFFER_KIND["param"]]),
            int(checkpoint_rows[resid_row, 4]),
            int(topology_rows[resid_row, 4]),
            x0_row,
            int(device_slot_rows[x0_row, BUFFER_KIND["param"]]),
            int(checkpoint_rows[x0_row, 4]),
            int(topology_rows[x0_row, 4]),
            next_layer_idx,
            int(resid_values[next_layer_idx].view(np.uint32)),
            int(x0_values[next_layer_idx].view(np.uint32)),
            current_row,
            int(activation_rows[current_row, 3]),
            x0_input_row,
            int(activation_rows[x0_input_row, 3]),
            blend_row,
            int(activation_rows[blend_row, 3]),
            norm_row,
            int(activation_rows[norm_row, 3]),
            token_rows,
            row_stride,
            values,
            values * 4,
            thread_count,
            math.ceil(values / thread_count),
            thread_count,
            token_rows,
            int(epsilon.view(np.uint32)),
        ],
        dtype=np.int64,
    )
    if row.shape != (len(INTERLAYER_PROBE_FIELDS),):
        raise ValueError(f"inter-layer probe shape mismatch: {row.shape}")
    return row, resid_values, x0_values


def interlayer_probe(
    topology_meta,
    topology_rows,
    checkpoint_rows,
    device_slot_rows,
    activation_rows,
    token_rows=2,
):
    return block_transition_probe(
        topology_meta,
        topology_rows,
        checkpoint_rows,
        device_slot_rows,
        activation_rows,
        source_layer_idx=1,
        token_rows=token_rows,
    )


def initial_layer_input_probe(topology_meta, activation_rows, token_rows=2):
    def activation_row(kind, scope, layer_idx=-1):
        mask = (activation_rows[:, 0] == ACTIVATION_KIND[kind]) & (
            activation_rows[:, 1] == ACTIVATION_SCOPE[scope]
        )
        if layer_idx >= 0:
            mask &= activation_rows[:, 2] == layer_idx
        matches = np.flatnonzero(mask)
        if matches.shape[0] != 1:
            raise ValueError(f"initial layer activation row mismatch: {kind}")
        return int(matches[0])

    saved_row = activation_row("saved_hidden", "saved", 0)
    norm_row = activation_row("ln1", "reusable")
    token_rows = int(token_rows)
    row_stride = int(topology_meta["model_dim"])
    values = token_rows * row_stride
    row = np.full(len(INTERLAYER_PROBE_FIELDS), -1, dtype=np.int64)
    row[0] = -1
    row[1] = 0
    row[17] = saved_row
    row[18] = int(activation_rows[saved_row, 3])
    row[19] = norm_row
    row[20] = int(activation_rows[norm_row, 3])
    row[21] = token_rows
    row[22] = row_stride
    row[23] = values
    row[24] = values * 4
    row[27] = 256
    row[28] = token_rows
    row[29] = int(np.float32(2**-7).view(np.uint32))
    return row


def interlayer_x0_seed(topology_meta, token_rows=2):
    model_dim = int(topology_meta["model_dim"])
    channel = np.arange(model_dim, dtype=np.float32)
    return np.stack(
        [np.float32(0.25 * (row + 1)) + channel * np.float32(1.0 / model_dim) for row in range(token_rows)]
    ).astype(np.float32)


def attention_projection_probe(
    topology_meta, layer_rows, topology_rows, checkpoint_rows, activation_rows, interlayer_row
):
    layer_idx = int(interlayer_row[1])
    layer = layer_rows[layer_idx]

    def workspace(kind):
        matches = np.flatnonzero(
            (activation_rows[:, 0] == ACTIVATION_KIND[kind])
            & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
        )
        if matches.shape[0] != 1:
            raise ValueError(f"attention projection workspace mismatch: {kind}")
        return int(matches[0])

    q_row = int(layer[3])
    k_row = int(layer[4])
    v_row = int(layer[5])
    q_out = workspace("q")
    k_out = workspace("k")
    v_out = workspace("v")
    token_rows = int(interlayer_row[21])
    dim = int(topology_meta["model_dim"])
    thread_x = 16

    values = [
        layer_idx,
        layer_idx,
        int(interlayer_row[19]),
        int(interlayer_row[20]),
        token_rows,
        dim,
        dim,
        dim * dim,
        dim * dim * 4,
        thread_x,
        math.ceil(dim / thread_x),
        token_rows * dim,
        int(topology_meta["n_head"]),
        int(topology_meta["head_dim"]),
    ]
    for topology_row, param_slot, output_row in (
        (q_row, int(layer[11]), q_out),
        (k_row, int(layer[12]), k_out),
        (v_row, int(layer[13]), v_out),
    ):
        values.extend(
            [
                topology_row,
                param_slot,
                int(checkpoint_rows[topology_row, 4]),
                int(topology_rows[topology_row, 4]),
                output_row,
                int(activation_rows[output_row, 3]),
            ]
        )
    row = np.array(values, dtype=np.int64)
    if row.shape != (len(ATTENTION_PROJECTION_FIELDS),):
        raise ValueError(f"attention projection shape mismatch: {row.shape}")
    return row


def attention_projection_weights(topology_meta):
    dim = int(topology_meta["model_dim"])
    output_idx = np.arange(dim)
    weights = []
    for modulus, center, divisor in ((7, 3, 8.0), (5, 2, 6.0), (9, 4, 10.0)):
        matrix = np.zeros((dim, dim), dtype=np.float32)
        matrix[output_idx, output_idx] = (
            ((output_idx % modulus) - center).astype(np.float32) / np.float32(divisor)
        )
        weights.append(matrix)
    return tuple(weights)


def value_residual_probe(
    topology_meta,
    layer_rows,
    topology_rows,
    checkpoint_rows,
    activation_rows,
    attention_projection_row,
):
    layer_idx = int(attention_projection_row[0])
    layer = layer_rows[layer_idx]
    if int(layer[2]) != 1:
        raise ValueError(f"value residual requires a value-embedding layer: {layer_idx}")
    gate_topology_row = int(layer[7])
    value_embed_topology_row = int(layer[10])
    if gate_topology_row < 0 or value_embed_topology_row < 0:
        raise ValueError(f"value residual topology missing for layer {layer_idx}")
    stream_matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["x"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if stream_matches.shape[0] != 1:
        raise ValueError("value residual stream workspace mismatch")
    stream_row = int(stream_matches[0])
    token_rows = int(attention_projection_row[4])
    head_count = int(topology_meta["n_kv_head"])
    head_dim = int(topology_meta["head_dim"])
    gate_channels = int(topology_rows[gate_topology_row, 7])
    stream_values = token_rows * head_count * head_dim
    thread_count = 256
    gate_scale = np.float32(3.0)
    row = np.array(
        [
            layer_idx,
            int(attention_projection_row[1]),
            gate_topology_row,
            int(layer[15]),
            int(checkpoint_rows[gate_topology_row, 4]),
            int(topology_rows[gate_topology_row, 4]),
            int(topology_rows[gate_topology_row, 5]),
            int(topology_rows[gate_topology_row, 5]) * 4,
            value_embed_topology_row,
            int(layer[18]),
            int(checkpoint_rows[value_embed_topology_row, 4]),
            int(topology_rows[value_embed_topology_row, 4]),
            int(topology_rows[value_embed_topology_row, 5]),
            int(topology_rows[value_embed_topology_row, 5]) * 4,
            int(attention_projection_row[2]),
            int(attention_projection_row[3]),
            int(attention_projection_row[30]),
            int(attention_projection_row[31]),
            stream_row,
            int(activation_rows[stream_row, 3]),
            token_rows,
            head_count,
            head_dim,
            gate_channels,
            stream_values,
            stream_values * 4,
            thread_count,
            math.ceil(stream_values / thread_count),
            int(gate_scale.view(np.uint32)),
        ],
        dtype=np.int64,
    )
    if row.shape != (len(VALUE_RESIDUAL_FIELDS),):
        raise ValueError(f"value residual shape mismatch: {row.shape}")
    if int(row[6]) != int(row[21]) * int(row[23]):
        raise ValueError("value residual gate shape mismatch")
    if int(row[24]) != int(row[20]) * int(row[21]) * int(row[22]):
        raise ValueError("value residual stream shape mismatch")
    return row


def value_residual_gate_weights(topology_meta):
    head_count = int(topology_meta["n_kv_head"])
    channel = np.arange(VE_GATE_CHANNELS, dtype=np.float32)
    head = np.arange(head_count, dtype=np.float32)[:, None]
    return (np.float32(0.001) * (np.float32(1.0) + head + channel[None, :])).astype(
        np.float32
    )


def value_residual_stream_seed(topology_meta, token_rows=2):
    width = int(topology_meta["n_kv_head"]) * int(topology_meta["head_dim"])
    channel = np.arange(width, dtype=np.float32)
    return np.stack(
        [
            np.float32(0.01 * (token + 1))
            + (channel % np.float32(17.0)) * np.float32(0.001)
            for token in range(token_rows)
        ]
    ).astype(np.float32)


def rotary_qk_probe(topology_meta, attention_projection_row):
    token_rows = int(attention_projection_row[4])
    head_count = int(attention_projection_row[12])
    head_dim = int(attention_projection_row[13])
    rotary_dim = head_dim // 2
    theta = np.float32(100000.0)
    epsilon = np.float32(2**-7)
    scale = np.float32(1.2)
    row = np.array(
        [
            int(attention_projection_row[0]),
            token_rows,
            head_count,
            head_dim,
            rotary_dim,
            token_rows,
            int(theta.view(np.uint32)),
            int(attention_projection_row[18]),
            int(attention_projection_row[19]),
            int(attention_projection_row[24]),
            int(attention_projection_row[25]),
            token_rows * rotary_dim,
            token_rows * rotary_dim * 4,
            head_dim,
            token_rows * head_count,
            int(epsilon.view(np.uint32)),
            int(scale.view(np.uint32)),
            int(attention_projection_row[11]),
        ],
        dtype=np.int64,
    )
    if head_dim % 2 != 0:
        raise ValueError("rotary head dimension must be even")
    if row.shape != (len(ROTARY_QK_FIELDS),):
        raise ValueError(f"rotary Q/K probe shape mismatch: {row.shape}")
    return row


def rotary_qk_trig(topology_meta, token_rows=2):
    head_dim = int(topology_meta["head_dim"])
    rotary_dim = head_dim // 2
    channels = np.arange(0, head_dim, 2, dtype=np.float32)
    inv_freq = np.float32(1.0) / np.power(
        np.float32(100000.0), channels / np.float32(head_dim)
    )
    positions = np.arange(token_rows, dtype=np.float32)
    freqs = positions[:, None] * inv_freq[None, :]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def attention_score_probe(layer_rows, activation_rows, rotary_qk_row):
    layer_idx = int(rotary_qk_row[0])
    layer = layer_rows[layer_idx]
    matches = np.flatnonzero(
        (activation_rows[:, 0] == ACTIVATION_KIND["scores"])
        & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
    )
    if matches.shape[0] != 1:
        raise ValueError("attention score workspace mismatch")
    scores_row = int(matches[0])
    token_rows = int(rotary_qk_row[1])
    head_count = int(rotary_qk_row[2])
    head_dim = int(rotary_qk_row[3])
    probe_values = head_count * token_rows * token_rows
    thread_count = 32
    scale = np.float32(1.0 / math.sqrt(head_dim))
    masked = np.float32(-np.inf)
    row = np.array(
        [
            layer_idx,
            layer_idx,
            int(layer[1]),
            token_rows,
            head_count,
            head_dim,
            int(rotary_qk_row[7]),
            int(rotary_qk_row[8]),
            int(rotary_qk_row[9]),
            int(rotary_qk_row[10]),
            scores_row,
            int(activation_rows[scores_row, 3]),
            int(activation_rows[scores_row, 4]),
            int(activation_rows[scores_row, 5]),
            probe_values,
            probe_values * SCORE_DTYPE_BYTES,
            int(scale.view(np.uint32)),
            int(masked.view(np.uint32)),
            thread_count,
            math.ceil(probe_values / thread_count),
            1,
        ],
        dtype=np.int64,
    )
    if row.shape != (len(ATTENTION_SCORE_FIELDS),):
        raise ValueError(f"attention score probe shape mismatch: {row.shape}")
    return row


def attention_value_probe(activation_rows, attention_projection_row, attention_score_row):
    def workspace(kind):
        matches = np.flatnonzero(
            (activation_rows[:, 0] == ACTIVATION_KIND[kind])
            & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
        )
        if matches.shape[0] != 1:
            raise ValueError(f"attention value workspace mismatch: {kind}")
        return int(matches[0])

    probs_row = workspace("probs")
    attn_row = workspace("attn")
    token_rows = int(attention_score_row[3])
    head_count = int(attention_score_row[4])
    head_dim = int(attention_score_row[5])
    probe_values = int(attention_score_row[14])
    output_values = token_rows * head_count * head_dim
    softmax_rows = head_count * token_rows
    softmax_threads = 32
    aggregate_threads = 256
    row = np.array(
        [
            int(attention_score_row[0]),
            token_rows,
            head_count,
            head_dim,
            probe_values,
            int(attention_score_row[15]),
            probs_row,
            int(activation_rows[probs_row, 3]),
            int(activation_rows[probs_row, 4]),
            int(activation_rows[probs_row, 5]),
            probe_values,
            probe_values * 4,
            int(attention_projection_row[30]),
            int(attention_projection_row[31]),
            attn_row,
            int(activation_rows[attn_row, 3]),
            int(activation_rows[attn_row, 4]),
            int(activation_rows[attn_row, 5]),
            output_values,
            output_values * 4,
            softmax_rows,
            token_rows,
            softmax_threads,
            softmax_rows,
            aggregate_threads,
            math.ceil(output_values / aggregate_threads),
            int(np.float32(0.0).view(np.uint32)),
            int(np.float32(1.0).view(np.uint32)),
        ],
        dtype=np.int64,
    )
    if row.shape != (len(ATTENTION_VALUE_FIELDS),):
        raise ValueError(f"attention value probe shape mismatch: {row.shape}")
    return row


def attention_output_probe(
    topology_meta,
    layer_rows,
    topology_rows,
    checkpoint_rows,
    activation_rows,
    attention_value_row,
):
    layer_idx = int(attention_value_row[0])
    layer = layer_rows[layer_idx]

    def workspace(kind, scope="reusable", activation_layer=-1):
        mask = (activation_rows[:, 0] == ACTIVATION_KIND[kind]) & (
            activation_rows[:, 1] == ACTIVATION_SCOPE[scope]
        )
        if activation_layer >= 0:
            mask &= activation_rows[:, 2] == activation_layer
        matches = np.flatnonzero(mask)
        if matches.shape[0] != 1:
            raise ValueError(f"attention output workspace mismatch: {kind}")
        return int(matches[0])

    topology_row = int(layer[6])
    topology = topology_rows[topology_row]
    checkpoint = checkpoint_rows[topology_row]
    projection_row = workspace("attn_proj")
    residual_row = workspace("saved_hidden", "saved", layer_idx)
    res1_row = workspace("res1")
    token_rows = int(attention_value_row[1])
    dim = int(topology_meta["model_dim"])
    matmul_threads = 16
    residual_threads = 256
    output_values = token_rows * dim
    row = np.array(
        [
            layer_idx,
            layer_idx,
            topology_row,
            int(layer[14]),
            int(checkpoint[4]),
            int(topology[4]),
            int(topology[5]),
            int(topology[5]) * 4,
            int(attention_value_row[14]),
            int(attention_value_row[15]),
            projection_row,
            int(activation_rows[projection_row, 3]),
            residual_row,
            int(activation_rows[residual_row, 3]),
            res1_row,
            int(activation_rows[res1_row, 3]),
            token_rows,
            dim,
            dim,
            matmul_threads,
            math.ceil(dim / matmul_threads),
            residual_threads,
            math.ceil(output_values / residual_threads),
            output_values,
        ],
        dtype=np.int64,
    )
    if row.shape != (len(ATTENTION_OUTPUT_FIELDS),):
        raise ValueError(f"attention output probe shape mismatch: {row.shape}")
    return row


def attention_output_probe_weights(topology_meta):
    dim = int(topology_meta["model_dim"])
    weights = np.zeros((dim, dim), dtype=np.float32)
    idx = np.arange(dim)
    weights[idx, idx] = ((idx % 11) - 5).astype(np.float32) / np.float32(12.0)
    return weights


def block_mlp_probe(
    topology_meta,
    layer_rows,
    topology_rows,
    checkpoint_rows,
    activation_rows,
    attention_output_row,
):
    layer_idx = int(attention_output_row[0])
    layer = layer_rows[layer_idx]

    def workspace(kind):
        matches = np.flatnonzero(
            (activation_rows[:, 0] == ACTIVATION_KIND[kind])
            & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
        )
        if matches.shape[0] != 1:
            raise ValueError(f"block MLP workspace mismatch: {kind}")
        return int(matches[0])

    res1_row = workspace("res1")
    ln2_row = workspace("ln2")
    fc_row = workspace("fc")
    activation_row = workspace("mlp_act")
    proj_row = workspace("mlp_out")
    res2_row = workspace("res2")
    fc_topology_row = int(layer[8])
    proj_topology_row = int(layer[9])
    fc_topology = topology_rows[fc_topology_row]
    proj_topology = topology_rows[proj_topology_row]
    fc_checkpoint = checkpoint_rows[fc_topology_row]
    proj_checkpoint = checkpoint_rows[proj_topology_row]
    token_rows = int(attention_output_row[16])
    dim = int(topology_meta["model_dim"])
    mlp_dim = 4 * dim
    model_values = token_rows * dim
    mlp_values = token_rows * mlp_dim
    epsilon = np.float32(2**-7)
    matmul_threads = 16
    element_threads = 256
    row = np.array(
        [
            layer_idx,
            layer_idx,
            res1_row,
            int(activation_rows[res1_row, 3]),
            ln2_row,
            int(activation_rows[ln2_row, 3]),
            token_rows,
            dim,
            model_values,
            model_values * 4,
            int(epsilon.view(np.uint32)),
            element_threads,
            token_rows,
            fc_topology_row,
            int(layer[16]),
            int(fc_checkpoint[4]),
            int(fc_topology[4]),
            int(fc_topology[5]),
            int(fc_topology[5]) * 4,
            fc_row,
            int(activation_rows[fc_row, 3]),
            activation_row,
            int(activation_rows[activation_row, 3]),
            mlp_dim,
            mlp_values,
            mlp_values * 4,
            matmul_threads,
            math.ceil(mlp_dim / matmul_threads),
            element_threads,
            math.ceil(mlp_values / element_threads),
            proj_topology_row,
            int(layer[17]),
            int(proj_checkpoint[4]),
            int(proj_topology[4]),
            int(proj_topology[5]),
            int(proj_topology[5]) * 4,
            proj_row,
            int(activation_rows[proj_row, 3]),
            res2_row,
            int(activation_rows[res2_row, 3]),
            matmul_threads,
            math.ceil(dim / matmul_threads),
            element_threads,
            math.ceil(model_values / element_threads),
        ],
        dtype=np.int64,
    )
    if int(attention_output_row[14]) != res1_row:
        raise ValueError("block MLP input does not match attention res1")
    if row.shape != (len(BLOCK_MLP_FIELDS),):
        raise ValueError(f"block MLP probe shape mismatch: {row.shape}")
    return row


def layer_forward_plan(
    layer_rows,
    activation_rows,
    transition_rows,
    value_residual_rows,
    rotary_rows,
    score_rows,
    attention_value_rows,
    attention_output_rows,
    block_mlp_rows,
):
    def workspace(kind):
        matches = np.flatnonzero(
            (activation_rows[:, 0] == ACTIVATION_KIND[kind])
            & (activation_rows[:, 1] == ACTIVATION_SCOPE["reusable"])
        )
        if matches.shape[0] != 1:
            raise ValueError(f"layer forward workspace mismatch: {kind}")
        row = int(matches[0])
        return row, int(activation_rows[row, 3])

    q_output = workspace("q")
    k_output = workspace("k")
    v_output = workspace("v")
    projection_thread_x = 16
    value_residual_by_layer = {
        int(row[0]): row for row in value_residual_rows
    }
    rotary_by_layer = {int(row[0]): row for row in rotary_rows}
    score_by_layer = {int(row[0]): row for row in score_rows}
    attention_value_by_layer = {
        int(row[0]): row for row in attention_value_rows
    }
    attention_output_by_layer = {
        int(row[0]): row for row in attention_output_rows
    }
    block_mlp_by_layer = {int(row[0]): row for row in block_mlp_rows}
    transition_by_source = {int(row[0]): row for row in transition_rows}
    rows = []
    for ordinal, transition in enumerate(transition_rows):
        layer_idx = int(transition[1])
        layer = layer_rows[layer_idx]
        has_ve = int(layer[2])
        value_residual = value_residual_by_layer.get(layer_idx)
        rotary = rotary_by_layer.get(layer_idx)
        score = score_by_layer.get(layer_idx)
        attention_value = attention_value_by_layer.get(layer_idx)
        attention_output = attention_output_by_layer.get(layer_idx)
        block_mlp = block_mlp_by_layer.get(layer_idx)
        successor = transition_by_source.get(layer_idx)
        if rotary is None:
            raise ValueError(f"layer forward rotary row missing: layer={layer_idx}")
        if score is None:
            raise ValueError(f"layer forward score row missing: layer={layer_idx}")
        if attention_value is None:
            raise ValueError(
                f"layer forward attention-value row missing: layer={layer_idx}"
            )
        if attention_output is None:
            raise ValueError(
                f"layer forward attention-output row missing: layer={layer_idx}"
            )
        if block_mlp is None:
            raise ValueError(f"layer forward block-MLP row missing: layer={layer_idx}")
        if has_ve != int(value_residual is not None):
            raise ValueError(
                f"layer forward value-residual row mismatch: layer={layer_idx}"
            )
        stage_mask = 0xFB | (0x04 if has_ve else 0)
        rows.append(
            [
                1,
                ordinal,
                layer_idx,
                int(transition[0]),
                int(layer[1]),
                has_ve,
                int(transition[17]),
                int(transition[18]),
                int(transition[19]),
                int(transition[20]),
                int(layer[3]),
                int(layer[11]),
                int(layer[4]),
                int(layer[12]),
                int(layer[5]),
                int(layer[13]),
                int(layer[6]),
                int(layer[14]),
                int(layer[7]),
                int(layer[15]),
                int(layer[10]),
                int(layer[18]),
                int(layer[8]),
                int(layer[16]),
                int(layer[9]),
                int(layer[17]),
                next(
                    idx
                    for idx, row in enumerate(activation_rows)
                    if int(row[0]) == ACTIVATION_KIND["res2"]
                    and int(row[1]) == ACTIVATION_SCOPE["reusable"]
                ),
                int(
                    next(
                        row[3]
                        for row in activation_rows
                        if int(row[0]) == ACTIVATION_KIND["res2"]
                        and int(row[1]) == ACTIVATION_SCOPE["reusable"]
                    )
                ),
                int(transition[21]),
                int(transition[22]),
                int(transition[29]),
                int(transition[27]),
                int(transition[28]),
                q_output[0],
                q_output[1],
                k_output[0],
                k_output[1],
                v_output[0],
                v_output[1],
                projection_thread_x,
                math.ceil(int(transition[22]) / projection_thread_x),
                int(value_residual[18]) if has_ve else -1,
                int(value_residual[19]) if has_ve else -1,
                int(value_residual[21]) if has_ve else 0,
                int(value_residual[22]) if has_ve else 0,
                int(value_residual[23]) if has_ve else 0,
                int(value_residual[26]) if has_ve else 0,
                int(value_residual[27]) if has_ve else 0,
                int(value_residual[28]) if has_ve else 0,
                int(rotary[2]),
                int(rotary[3]),
                int(rotary[4]),
                int(rotary[5]),
                int(rotary[12]),
                int(rotary[13]),
                int(rotary[14]),
                int(rotary[15]),
                int(rotary[16]),
                int(score[10]),
                int(score[11]),
                int(score[14]),
                int(score[15]),
                int(score[16]),
                int(score[17]),
                int(score[18]),
                int(score[19]),
                int(score[20]),
                int(attention_value[6]),
                int(attention_value[7]),
                int(attention_value[10]),
                int(attention_value[11]),
                int(attention_value[14]),
                int(attention_value[15]),
                int(attention_value[18]),
                int(attention_value[19]),
                int(attention_value[20]),
                int(attention_value[21]),
                int(attention_value[22]),
                int(attention_value[23]),
                int(attention_value[24]),
                int(attention_value[25]),
                int(attention_output[10]),
                int(attention_output[11]),
                int(attention_output[14]),
                int(attention_output[15]),
                int(attention_output[7]),
                int(attention_output[19]),
                int(attention_output[20]),
                int(attention_output[21]),
                int(attention_output[22]),
                int(block_mlp[4]),
                int(block_mlp[5]),
                int(block_mlp[23]),
                int(block_mlp[24]),
                int(block_mlp[25]),
                int(block_mlp[10]),
                int(block_mlp[11]),
                int(block_mlp[12]),
                int(block_mlp[18]),
                int(block_mlp[19]),
                int(block_mlp[20]),
                int(block_mlp[21]),
                int(block_mlp[22]),
                int(block_mlp[26]),
                int(block_mlp[27]),
                int(block_mlp[28]),
                int(block_mlp[29]),
                int(block_mlp[35]),
                int(block_mlp[36]),
                int(block_mlp[37]),
                int(block_mlp[40]),
                int(block_mlp[41]),
                int(block_mlp[42]),
                int(block_mlp[43]),
                int(successor is not None),
                int(successor[1]) if successor is not None else -1,
                int(successor[3]) if successor is not None else -1,
                int(successor[7]) if successor is not None else -1,
                int(successor[10]) if successor is not None else -1,
                int(successor[15]) if successor is not None else -1,
                int(successor[16]) if successor is not None else -1,
                int(successor[17]) if successor is not None else -1,
                int(successor[18]) if successor is not None else -1,
                int(successor[19]) if successor is not None else -1,
                int(successor[20]) if successor is not None else -1,
                int(successor[25]) if successor is not None else 0,
                int(successor[26]) if successor is not None else 0,
                int(successor[27]) if successor is not None else 0,
                int(successor[28]) if successor is not None else 0,
                int(successor[29]) if successor is not None else 0,
                stage_mask,
            ]
        )
    plan = np.array(rows, dtype=np.int64)
    if plan.shape != (len(transition_rows), len(LAYER_FORWARD_PLAN_FIELDS)):
        raise ValueError(f"layer forward plan shape mismatch: {plan.shape}")
    if not np.array_equal(plan[:, 1], np.arange(plan.shape[0])):
        raise ValueError("layer forward plan ordinals are not contiguous")
    if np.any(plan[:, 2] != plan[:, 3] + 1):
        raise ValueError("layer forward plan transition linkage mismatch")
    return plan


def all_layer_forward_plan(
    topology_meta,
    layer_rows,
    topology_rows,
    checkpoint_rows,
    device_slot_rows,
    activation_rows,
    token_rows=2,
):
    token_rows = int(token_rows)
    inputs = [initial_layer_input_probe(topology_meta, activation_rows, token_rows)]
    inputs.extend(
        block_transition_probe(
            topology_meta,
            topology_rows,
            checkpoint_rows,
            device_slot_rows,
            activation_rows,
            source_layer_idx=layer_idx,
            token_rows=token_rows,
        )[0]
        for layer_idx in range(int(topology_meta["depth"]) - 1)
    )
    projections = [
        attention_projection_probe(
            topology_meta,
            layer_rows,
            topology_rows,
            checkpoint_rows,
            activation_rows,
            input_row,
        )
        for input_row in inputs
    ]
    value_residuals = [
        value_residual_probe(
            topology_meta,
            layer_rows,
            topology_rows,
            checkpoint_rows,
            activation_rows,
            projection,
        )
        for projection in projections
        if int(layer_rows[int(projection[0]), 2]) == 1
    ]
    rotary_rows = [
        rotary_qk_probe(topology_meta, projection) for projection in projections
    ]
    score_rows = [
        attention_score_probe(layer_rows, activation_rows, rotary)
        for rotary in rotary_rows
    ]
    value_rows = [
        attention_value_probe(activation_rows, projection, score)
        for projection, score in zip(projections, score_rows)
    ]
    output_rows = [
        attention_output_probe(
            topology_meta,
            layer_rows,
            topology_rows,
            checkpoint_rows,
            activation_rows,
            value,
        )
        for value in value_rows
    ]
    mlp_rows = [
        block_mlp_probe(
            topology_meta,
            layer_rows,
            topology_rows,
            checkpoint_rows,
            activation_rows,
            output,
        )
        for output in output_rows
    ]
    return layer_forward_plan(
        layer_rows,
        activation_rows,
        inputs,
        value_residuals,
        rotary_rows,
        score_rows,
        value_rows,
        output_rows,
        mlp_rows,
    )


def forward_residency_plan(forward_plan, topology_rows):
    field = {name: idx for idx, name in enumerate(LAYER_FORWARD_PLAN_FIELDS)}
    # the frontier matrix buffers double as the stage's activation outputs, so
    # at full-sequence widths they must cover whichever is larger
    token_rows = int(forward_plan[0, field["token_rows"]])
    row_stride = int(forward_plan[0, field["row_stride"]])
    mlp_dim = int(forward_plan[0, field["mlp_dim"]])
    model_matrix_bytes = max(
        int(topology_rows[int(forward_plan[0, field["q_topology_row"]]), 5]) * 4,
        token_rows * row_stride * 4,
        # the frontier reuses these buffers as MLP fc/activation scratch
        token_rows * mlp_dim * 4,
    )
    mlp_matrix_bytes = max(
        int(topology_rows[int(forward_plan[0, field["mlp_fc_topology_row"]]), 5]) * 4,
        token_rows * mlp_dim * 4,
    )
    ve_rows = forward_plan[:, field["ve_gate_topology_row"]]
    ve_gate_bytes = max(
        (
            int(topology_rows[int(row), 5]) * 4
            for row in ve_rows
            if int(row) >= 0
        ),
        default=0,
    )
    hidden_buffer_bytes = (
        int(forward_plan[0, field["token_rows"]])
        * int(forward_plan[0, field["row_stride"]])
        * 4
    )
    parameter_capacity = (
        4 * model_matrix_bytes + 2 * mlp_matrix_bytes + ve_gate_bytes
    )
    hidden_capacity = 3 * hidden_buffer_bytes
    rows = []
    for ordinal, forward in enumerate(forward_plan):
        layer_idx = int(forward[field["layer_idx"]])
        has_ve = int(forward[field["has_value_embed"]])
        current_hidden = 0 if layer_idx == 0 else 1 + ((layer_idx - 1) & 1)
        successor_hidden = 1 + (layer_idx & 1) if int(
            forward[field["has_successor"]]
        ) else -1
        active_parameter_bytes = (
            4 * model_matrix_bytes
            + 2 * mlp_matrix_bytes
            + (ve_gate_bytes if has_ve else 0)
        )
        rows.append(
            [
                1,
                ordinal,
                layer_idx,
                layer_idx & 1,
                int(forward[field["q_param_slot"]]),
                int(forward[field["k_param_slot"]]),
                int(forward[field["v_param_slot"]]),
                int(forward[field["proj_param_slot"]]),
                int(forward[field["mlp_fc_param_slot"]]),
                int(forward[field["mlp_proj_param_slot"]]),
                int(forward[field["ve_gate_param_slot"]]),
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                0,
                current_hidden,
                successor_hidden,
                model_matrix_bytes,
                mlp_matrix_bytes,
                ve_gate_bytes,
                hidden_buffer_bytes,
                active_parameter_bytes,
                parameter_capacity,
                hidden_capacity,
                parameter_capacity + hidden_capacity,
            ]
        )
    plan = np.asarray(rows, dtype=np.int64)
    expected_shape = (forward_plan.shape[0], len(FORWARD_RESIDENCY_PLAN_FIELDS))
    if plan.shape != expected_shape:
        raise ValueError(f"forward residency plan shape mismatch: {plan.shape}")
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
    optimizer_group_rows = optimizer_group_index(config)
    optimizer_schedule_rows = optimizer_schedule(config, i64, f64)
    optimizer_state_rows = optimizer_state_index(topology_rows, optimizer_group_rows)
    checkpoint_rows = checkpoint_index(topology_meta, topology_rows)
    device_slot_rows = device_slot_index(topology_meta, topology_rows)
    allocation_rows = allocation_plan(topology_meta, topology_rows, checkpoint_rows, device_slot_rows)
    layer_param_rows = layer_param_index(config, topology_rows, device_slot_rows)
    activation_rows = activation_workspace_plan(config, topology_meta, i64)
    policy = runtime_policy(allocation_rows, activation_rows)
    param_probe = parameter_probe(topology_rows, checkpoint_rows, allocation_rows)
    param_stage_plan = parameter_stage_plan(topology_rows, checkpoint_rows, allocation_rows)
    frontier_stream_plan = frontier_parameter_stream_plan(
        layer_param_rows, topology_rows, checkpoint_rows
    )
    muon_gate_rows = d24_muon_gate_plan(
        topology_rows, frontier_stream_plan, optimizer_state_rows
    )
    muon_matrix_rows = d24_muon_matrix_plan(
        topology_rows, frontier_stream_plan, optimizer_state_rows
    )
    gradient_reduction_rows = d24_gradient_reduction_plan(frontier_stream_plan, i64)
    gradient_contribution_rows = d24_gradient_contribution_plan(
        i64,
        int(np.max(gradient_reduction_rows[:, 4] + gradient_reduction_rows[:, 6])),
        real=config.real_gradient_contributions,
    )
    gradient_contribution_materialization_rows = (
        d24_gradient_contribution_materialization_plan(
            gradient_reduction_rows,
            gradient_contribution_rows,
            muon_matrix_rows,
        )
    )
    data_split_rows = d24_data_split_plan(i64)
    microbatch_rows = d24_microbatch_plan(i64, eval_windows=config.eval_windows)
    adamw_rows = d24_adamw_plan(
        topology_rows, optimizer_group_rows, optimizer_state_rows
    )
    adamw_gradient_reduction_rows = d24_adamw_gradient_reduction_plan(
        adamw_rows, i64
    )
    adamw_gradient_coverage_rows = d24_adamw_gradient_coverage_plan(
        adamw_rows, topology_meta, config.bounded_token_rows,
        native_embeddings=config.native_embeddings,
    )
    adamw_chunk_rows = d24_adamw_chunk_plan(adamw_rows)
    adamw_chunk_coverage_rows = d24_adamw_chunk_coverage_plan(
        adamw_chunk_rows,
        adamw_gradient_coverage_rows,
    )
    adamw_kind_coverage_rows = d24_adamw_kind_coverage_plan(
        adamw_gradient_coverage_rows,
        adamw_chunk_coverage_rows,
    )
    contribution_count = i64["grad_accum_steps"] * i64["world_size"]
    if config.real_gradient_contributions:
        gradient_contribution_scales = np.ones(contribution_count, dtype=np.float32)
    else:
        gradient_contribution_scales = (
            np.arange(contribution_count, dtype=np.float32)
            + np.float32(contribution_count / 2)
        ) / np.float32(contribution_count)
    adamw_seed_param = np.linspace(
        np.float32(0.75),
        np.float32(1.25),
        ADAMW_MAX_BOUNDED_SAMPLE_VALUES,
        dtype=np.float32,
    )
    adamw_seed_grad = np.linspace(
        np.float32(0.25),
        np.float32(0.50),
        ADAMW_MAX_BOUNDED_SAMPLE_VALUES,
        dtype=np.float32,
    )
    adamw_seed_zero = np.zeros(ADAMW_MAX_BOUNDED_SAMPLE_VALUES, dtype=np.float32)
    layer_probe_row = layer_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        allocation_rows,
        activation_rows,
        param_stage_plan,
    )
    value_stream_row = value_embed_stream_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        layer_probe_row,
        token_rows=config.bounded_token_rows,
    )
    interlayer_row, resid_scalar_seed, x0_scalar_seed = interlayer_probe(
        topology_meta,
        topology_rows,
        checkpoint_rows,
        device_slot_rows,
        activation_rows,
        token_rows=config.bounded_token_rows,
    )
    block_transition_row, _, _ = block_transition_probe(
        topology_meta,
        topology_rows,
        checkpoint_rows,
        device_slot_rows,
        activation_rows,
        source_layer_idx=2,
        token_rows=config.bounded_token_rows,
    )
    layer3_attention_projection_row = attention_projection_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        block_transition_row,
    )
    layer3_value_residual_row = value_residual_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        layer3_attention_projection_row,
    )
    layer3_rotary_qk_row = rotary_qk_probe(
        topology_meta, layer3_attention_projection_row
    )
    layer3_attention_score_row = attention_score_probe(
        layer_param_rows, activation_rows, layer3_rotary_qk_row
    )
    layer3_attention_value_row = attention_value_probe(
        activation_rows,
        layer3_attention_projection_row,
        layer3_attention_score_row,
    )
    layer3_attention_output_row = attention_output_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        layer3_attention_value_row,
    )
    layer3_block_mlp_row = block_mlp_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        layer3_attention_output_row,
    )
    attention_projection_row = attention_projection_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        interlayer_row,
    )
    rotary_qk_row = rotary_qk_probe(topology_meta, attention_projection_row)
    attention_score_row = attention_score_probe(
        layer_param_rows, activation_rows, rotary_qk_row
    )
    attention_value_row = attention_value_probe(
        activation_rows, attention_projection_row, attention_score_row
    )
    attention_output_row = attention_output_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        attention_value_row,
    )
    block_mlp_row = block_mlp_probe(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        activation_rows,
        attention_output_row,
    )
    forward_probe_plan = layer_forward_plan(
        layer_param_rows,
        activation_rows,
        [interlayer_row, block_transition_row],
        [layer3_value_residual_row],
        [rotary_qk_row, layer3_rotary_qk_row],
        [attention_score_row, layer3_attention_score_row],
        [attention_value_row, layer3_attention_value_row],
        [attention_output_row, layer3_attention_output_row],
        [block_mlp_row, layer3_block_mlp_row],
    )
    forward_plan = all_layer_forward_plan(
        topology_meta,
        layer_param_rows,
        topology_rows,
        checkpoint_rows,
        device_slot_rows,
        activation_rows,
        token_rows=config.bounded_token_rows,
    )
    forward_residency = forward_residency_plan(forward_plan, topology_rows)
    backward_plan = d24_backward_plan(
        layer_param_rows, device_slot_rows, forward_plan
    )
    rotary_cos_seed, rotary_sin_seed = rotary_qk_trig(
        topology_meta, int(rotary_qk_row[1])
    )
    q_weight_seed, k_weight_seed, v_weight_seed = attention_projection_weights(topology_meta)
    layer3_value_gate_seed = value_residual_gate_weights(topology_meta)
    layer3_value_stream_seed = value_residual_stream_seed(
        topology_meta, int(layer3_value_residual_row[20])
    )
    attention_output_weight_seed = attention_output_probe_weights(topology_meta)
    x0_hidden_seed = interlayer_x0_seed(topology_meta, int(interlayer_row[21]))
    rms_activation_seed, rms_attention_seed, rms_residual_seed = rmsnorm_probe_seeds(
        topology_meta, int(interlayer_row[21])
    )
    mlp_fc_weight_seed = mlp_fc_probe_weights(topology_meta)
    mlp_proj_weight_seed = mlp_proj_probe_weights(topology_meta)
    lm_head_weight_seed = lm_head_probe_weights(topology_meta)
    i64_values = np.array([i64[name] for name in I64_FIELDS], dtype=np.int64)
    f64_values = np.array([f64[name] for name in F64_FIELDS], dtype=np.float64)
    save(OUT_DIR / f"{config.name}_schedule_i64.bin", i64_values)
    save(OUT_DIR / f"{config.name}_schedule_f64.bin", f64_values)
    save(
        OUT_DIR / f"{config.name}_optimizer_group_index_i64.bin",
        optimizer_group_rows,
    )
    save(
        OUT_DIR / f"{config.name}_optimizer_schedule_f32.bin",
        optimizer_schedule_rows,
    )
    save(
        OUT_DIR / f"{config.name}_optimizer_state_index_i64.bin",
        optimizer_state_rows,
    )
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
    save(OUT_DIR / f"{config.name}_runtime_policy_i64.bin", policy)
    save(OUT_DIR / f"{config.name}_parameter_probe_i64.bin", param_probe)
    save(OUT_DIR / f"{config.name}_parameter_stage_plan_i64.bin", param_stage_plan)
    save(
        OUT_DIR / f"{config.name}_frontier_parameter_stream_i64.bin",
        frontier_stream_plan,
    )
    save(
        OUT_DIR / f"{config.name}_muon_gate_plan_i64.bin",
        muon_gate_rows,
    )
    save(
        OUT_DIR / f"{config.name}_muon_matrix_plan_i64.bin",
        muon_matrix_rows,
    )
    save(
        OUT_DIR / f"{config.name}_gradient_reduction_plan_i64.bin",
        gradient_reduction_rows,
    )
    save(
        OUT_DIR / f"{config.name}_gradient_contribution_scales_f32.bin",
        gradient_contribution_scales,
    )
    save(
        OUT_DIR / f"{config.name}_gradient_contribution_plan_i64.bin",
        gradient_contribution_rows,
    )
    save(
        OUT_DIR / f"{config.name}_gradient_contribution_materialization_i64.bin",
        gradient_contribution_materialization_rows,
    )
    save(OUT_DIR / f"{config.name}_data_split_plan_i64.bin", data_split_rows)
    save(OUT_DIR / f"{config.name}_microbatch_plan_i64.bin", microbatch_rows)
    save(OUT_DIR / f"{config.name}_adamw_seed_param_f32.bin", adamw_seed_param)
    save(OUT_DIR / f"{config.name}_adamw_seed_grad_f32.bin", adamw_seed_grad)
    save(OUT_DIR / f"{config.name}_adamw_seed_zero_f32.bin", adamw_seed_zero)
    save(OUT_DIR / f"{config.name}_adamw_plan_i64.bin", adamw_rows)
    save(
        OUT_DIR / f"{config.name}_adamw_gradient_reduction_plan_i64.bin",
        adamw_gradient_reduction_rows,
    )
    save(
        OUT_DIR / f"{config.name}_adamw_gradient_coverage_i64.bin",
        adamw_gradient_coverage_rows,
    )
    save(OUT_DIR / f"{config.name}_adamw_chunk_plan_i64.bin", adamw_chunk_rows)
    save(
        OUT_DIR / f"{config.name}_adamw_chunk_coverage_i64.bin",
        adamw_chunk_coverage_rows,
    )
    save(
        OUT_DIR / f"{config.name}_adamw_kind_coverage_i64.bin",
        adamw_kind_coverage_rows,
    )
    save(OUT_DIR / f"{config.name}_backward_plan_i64.bin", backward_plan)
    write_frontier_parameter_source(
        OUT_DIR / f"{config.name}_frontier_parameter_source_f32.bin",
        {
            0: q_weight_seed,
            1: k_weight_seed,
            2: v_weight_seed,
            3: attention_output_weight_seed,
            4: mlp_fc_weight_seed,
            5: mlp_proj_weight_seed,
        },
        layer3_value_gate_seed,
    )
    save(OUT_DIR / f"{config.name}_layer_probe_i64.bin", layer_probe_row)
    save(OUT_DIR / f"{config.name}_value_embed_stream_i64.bin", value_stream_row)
    save(OUT_DIR / f"{config.name}_interlayer_probe_i64.bin", interlayer_row)
    save(OUT_DIR / f"{config.name}_block_transition_i64.bin", block_transition_row)
    save(
        OUT_DIR / f"{config.name}_layer3_attention_projection_i64.bin",
        layer3_attention_projection_row,
    )
    save(
        OUT_DIR / f"{config.name}_layer3_value_residual_i64.bin",
        layer3_value_residual_row,
    )
    save(OUT_DIR / f"{config.name}_layer3_rotary_qk_i64.bin", layer3_rotary_qk_row)
    save(
        OUT_DIR / f"{config.name}_layer3_attention_score_i64.bin",
        layer3_attention_score_row,
    )
    save(
        OUT_DIR / f"{config.name}_layer3_attention_value_i64.bin",
        layer3_attention_value_row,
    )
    save(
        OUT_DIR / f"{config.name}_layer3_attention_output_i64.bin",
        layer3_attention_output_row,
    )
    save(
        OUT_DIR / f"{config.name}_layer3_block_mlp_i64.bin",
        layer3_block_mlp_row,
    )
    save(OUT_DIR / f"{config.name}_layer_forward_plan_i64.bin", forward_plan)
    save(
        OUT_DIR / f"{config.name}_layer_forward_probe_plan_i64.bin",
        forward_probe_plan,
    )
    save(
        OUT_DIR / f"{config.name}_forward_residency_plan_i64.bin",
        forward_residency,
    )
    save(OUT_DIR / f"{config.name}_attention_projection_i64.bin", attention_projection_row)
    save(OUT_DIR / f"{config.name}_rotary_qk_i64.bin", rotary_qk_row)
    save(OUT_DIR / f"{config.name}_attention_score_i64.bin", attention_score_row)
    save(OUT_DIR / f"{config.name}_attention_value_i64.bin", attention_value_row)
    save(OUT_DIR / f"{config.name}_attention_output_i64.bin", attention_output_row)
    save(OUT_DIR / f"{config.name}_block_mlp_i64.bin", block_mlp_row)
    save(OUT_DIR / f"{config.name}_rmsnorm_activation_seed_f32.bin", rms_activation_seed)
    save(OUT_DIR / f"{config.name}_rmsnorm_attention_seed_f32.bin", rms_attention_seed)
    save(OUT_DIR / f"{config.name}_rmsnorm_residual_seed_f32.bin", rms_residual_seed)
    save(OUT_DIR / f"{config.name}_mlp_fc_weight_seed_f32.bin", mlp_fc_weight_seed)
    save(OUT_DIR / f"{config.name}_mlp_proj_weight_seed_f32.bin", mlp_proj_weight_seed)
    save(OUT_DIR / f"{config.name}_lm_head_seed_f32.bin", lm_head_weight_seed)
    save(OUT_DIR / f"{config.name}_resid_lambda_seed_f32.bin", resid_scalar_seed)
    save(OUT_DIR / f"{config.name}_x0_lambda_seed_f32.bin", x0_scalar_seed)
    save(OUT_DIR / f"{config.name}_interlayer_x0_seed_f32.bin", x0_hidden_seed)
    save(OUT_DIR / f"{config.name}_attention_q_weight_seed_f32.bin", q_weight_seed)
    save(OUT_DIR / f"{config.name}_attention_k_weight_seed_f32.bin", k_weight_seed)
    save(OUT_DIR / f"{config.name}_attention_v_weight_seed_f32.bin", v_weight_seed)
    save(
        OUT_DIR / f"{config.name}_layer3_value_gate_seed_f32.bin",
        layer3_value_gate_seed,
    )
    save(
        OUT_DIR / f"{config.name}_layer3_value_stream_seed_f32.bin",
        layer3_value_stream_seed,
    )
    save(OUT_DIR / f"{config.name}_rotary_cos_seed_f32.bin", rotary_cos_seed)
    save(OUT_DIR / f"{config.name}_rotary_sin_seed_f32.bin", rotary_sin_seed)
    save(
        OUT_DIR / f"{config.name}_attention_output_weight_seed_f32.bin",
        attention_output_weight_seed,
    )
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
    (OUT_DIR / f"{config.name}_optimizer_group_index_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(OPTIMIZER_GROUP_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(optimizer_group_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_optimizer_schedule_fields.txt").write_text(
        "\n".join(
            [
                "# shape: optimizer_step,optimizer_group," + ",".join(OPTIMIZER_SCHEDULE_FIELDS),
                f"steps={i64['num_iterations']}",
                f"groups={optimizer_group_rows.shape[0]}",
                f"final_lr_frac={config.final_lr_frac:.17g}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_optimizer_state_index_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(OPTIMIZER_STATE_INDEX_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(optimizer_state_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_muon_gate_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_MUON_GATE_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(muon_gate_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_muon_matrix_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_MUON_GATE_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(muon_matrix_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_gradient_reduction_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_GRADIENT_REDUCTION_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(gradient_reduction_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_gradient_contribution_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_GRADIENT_CONTRIBUTION_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(gradient_contribution_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (
        OUT_DIR / f"{config.name}_gradient_contribution_materialization_fields.txt"
    ).write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_GRADIENT_CONTRIBUTION_MATERIALIZATION_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(gradient_contribution_materialization_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (
        OUT_DIR / f"{config.name}_gradient_contribution_materialization_report.txt"
    ).write_text(
        d24_gradient_contribution_materialization_report(
            gradient_contribution_materialization_rows
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_data_split_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_DATA_SPLIT_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(data_split_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_microbatch_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_MICROBATCH_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(microbatch_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_gradient_reduction_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_GRADIENT_REDUCTION_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_gradient_reduction_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_gradient_coverage_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_GRADIENT_COVERAGE_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_gradient_coverage_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_chunk_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_CHUNK_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_chunk_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_chunk_coverage_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_CHUNK_COVERAGE_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_chunk_coverage_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_kind_coverage_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_ADAMW_KIND_COVERAGE_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(adamw_kind_coverage_rows)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_adamw_kind_coverage_report.txt").write_text(
        d24_adamw_kind_coverage_report(adamw_kind_coverage_rows),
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
    (OUT_DIR / f"{config.name}_runtime_policy_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(RUNTIME_POLICY_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(policy)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_parameter_probe_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [f"{name}={int(param_probe[idx])}" for idx, name in enumerate(PARAMETER_PROBE_FIELDS)]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_parameter_stage_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(PARAMETER_STAGE_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(param_stage_plan)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_frontier_parameter_stream_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(FRONTIER_PARAMETER_STREAM_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(frontier_stream_plan)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_backward_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(D24_BACKWARD_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(backward_plan)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer_probe_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [f"{name}={int(layer_probe_row[idx])}" for idx, name in enumerate(LAYER_PROBE_FIELDS)]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_value_embed_stream_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [f"{name}={int(value_stream_row[idx])}" for idx, name in enumerate(VALUE_EMBED_STREAM_FIELDS)]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_interlayer_probe_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [f"{name}={int(interlayer_row[idx])}" for idx, name in enumerate(INTERLAYER_PROBE_FIELDS)]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_block_transition_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(block_transition_row[idx])}"
                for idx, name in enumerate(INTERLAYER_PROBE_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_attention_projection_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_attention_projection_row[idx])}"
                for idx, name in enumerate(ATTENTION_PROJECTION_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_value_residual_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_value_residual_row[idx])}"
                for idx, name in enumerate(VALUE_RESIDUAL_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_rotary_qk_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_rotary_qk_row[idx])}"
                for idx, name in enumerate(ROTARY_QK_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_attention_score_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_attention_score_row[idx])}"
                for idx, name in enumerate(ATTENTION_SCORE_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_attention_value_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_attention_value_row[idx])}"
                for idx, name in enumerate(ATTENTION_VALUE_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_attention_output_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_attention_output_row[idx])}"
                for idx, name in enumerate(ATTENTION_OUTPUT_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer3_block_mlp_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(layer3_block_mlp_row[idx])}"
                for idx, name in enumerate(BLOCK_MLP_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer_forward_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(LAYER_FORWARD_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(forward_plan)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_layer_forward_probe_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(LAYER_FORWARD_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(forward_probe_plan)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_forward_residency_plan_fields.txt").write_text(
        "\n".join(
            ["# rows: " + ",".join(FORWARD_RESIDENCY_PLAN_FIELDS)]
            + [
                f"{idx}: " + ",".join(str(value) for value in row.tolist())
                for idx, row in enumerate(forward_residency)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_attention_projection_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(attention_projection_row[idx])}"
                for idx, name in enumerate(ATTENTION_PROJECTION_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_rotary_qk_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(rotary_qk_row[idx])}"
                for idx, name in enumerate(ROTARY_QK_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_attention_score_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(attention_score_row[idx])}"
                for idx, name in enumerate(ATTENTION_SCORE_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_attention_value_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(attention_value_row[idx])}"
                for idx, name in enumerate(ATTENTION_VALUE_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_attention_output_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(attention_output_row[idx])}"
                for idx, name in enumerate(ATTENTION_OUTPUT_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    (OUT_DIR / f"{config.name}_block_mlp_fields.txt").write_text(
        "\n".join(
            ["# i64"]
            + [
                f"{name}={int(block_mlp_row[idx])}"
                for idx, name in enumerate(BLOCK_MLP_FIELDS)
            ]
            + [""]
        ),
        encoding="utf-8",
    )
    return i64, f64


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with GENERATOR_LOCK.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        (OUT_DIR / "runtime_policy_checked_i64.bin").unlink(missing_ok=True)
        (OUT_DIR / "optimizer_schedule_checked_i64.bin").unlink(missing_ok=True)
        for config in selected_schedule_cases():
            i64, f64 = write_case(config)
            print(
                f"{config.name}: depth={i64['depth']} dim={i64['model_dim']} "
                f"scaling_params={i64['scaling_params']} total_batch={i64['total_batch_size']} "
                f"steps={i64['num_iterations']} ratio={f64['actual_tokens_per_scaling_param']:.4f}"
            )


if __name__ == "__main__":
    main()
