; Parameterized native layout generation. No generated plan or profile blobs.
; Requires schedule_schema.inc and the cfg_* / emit_file ABI documented there.
%ifndef SCHEDULE_LAYOUT_INC
%define SCHEDULE_LAYOUT_INC 1

section .rodata
    layout_warmdown_ratio dq 0.65
    ; Runtime-policy caps: persistent row, workspace row, residency, in bytes.
    layout_policy_caps dq 4096, 1<<20, 1<<20
                       dq 4096, 256<<20, 1<<30
                       dq 64<<20, 1<<30, 6<<30
                       dq 64<<20, 3<<30, 22<<30
    ; Reusable activation shapes: 0=model,1=qkv,2=scores,3=mlp,4=logits.
    layout_activation_shapes db 0,0,1,0,0,0,2,2,2,0,0,0,0,0,3,3,0,0,4,4,0,3,3,0,0,0,0,0,2,0,2,2,0,0,1,0,0,0
    ; Frontier execution order, layer topology field, corresponding slot field.
    layout_stream_specs dq 0,3,11, 1,4,12, 2,5,13, 6,7,15, 3,6,14, 4,8,16, 5,9,17
    layout_file_schedule db "_schedule_i64.bin",0
    layout_file_meta db "_topology_meta_i64.bin",0
    layout_file_topology db "_topology_rows_i64.bin",0
    layout_file_checkpoint db "_checkpoint_index_i64.bin",0
    layout_file_slots db "_device_slot_index_i64.bin",0
    layout_file_allocation db "_allocation_plan_i64.bin",0
    layout_file_layers db "_layer_param_index_i64.bin",0
    layout_file_activations db "_activation_workspace_plan_i64.bin",0
    layout_file_policy db "_runtime_policy_i64.bin",0
    layout_file_probe db "_parameter_probe_i64.bin",0
    layout_file_stage db "_parameter_stage_plan_i64.bin",0
    layout_file_frontier db "_frontier_parameter_stream_i64.bin",0
    layout_file_groups db "_optimizer_group_index_i64.bin",0
    layout_file_optimizer_states db "_optimizer_state_index_i64.bin",0

section .bss
    alignb 8
    schedule_i64 resq SCHEDULE_I64_FIELDS
    schedule_i64_count resq 1
    topology_meta resq TOPOLOGY_META_FIELDS
    topology_meta_count resq 1
    topology_rows resq SCHEDULE_MAX_TOPOLOGY * TOPOLOGY_ROW_FIELDS
    topology_rows_count resq 1
    checkpoint_index resq CHECKPOINT_STATES * SCHEDULE_MAX_TOPOLOGY * CHECKPOINT_INDEX_FIELDS
    checkpoint_index_count resq 1
    device_slot_index resq SCHEDULE_MAX_TOPOLOGY * DEVICE_SLOT_INDEX_FIELDS
    device_slot_index_count resq 1
    allocation_plan resq SCHEDULE_MAX_TOPOLOGY * DEVICE_SLOT_INDEX_FIELDS * ALLOCATION_PLAN_FIELDS
    allocation_plan_count resq 1
    layer_param_index resq SCHEDULE_MAX_DEPTH * LAYER_PARAM_INDEX_FIELDS
    layer_param_index_count resq 1
    activation_workspace_plan resq SCHEDULE_MAX_ACTIVATIONS * ACTIVATION_WORKSPACE_PLAN_FIELDS
    activation_workspace_plan_count resq 1
    runtime_policy resq 4 * RUNTIME_POLICY_FIELDS
    runtime_policy_count resq 1
    parameter_probe resq PARAMETER_PROBE_FIELDS
    parameter_probe_count resq 1
    parameter_stage_plan resq SCHEDULE_MAX_TOPOLOGY * PARAMETER_STAGE_PLAN_FIELDS
    parameter_stage_plan_count resq 1
    frontier_parameter_stream resq SCHEDULE_MAX_FRONTIER * FRONTIER_PARAMETER_STREAM_FIELDS
    frontier_parameter_stream_count resq 1
    optimizer_group_index resq SCHEDULE_OPT_GROUPS * OPTIMIZER_GROUP_FIELDS
    optimizer_group_index_count resq 1
    optimizer_state_index resq CHECKPOINT_STATES * SCHEDULE_MAX_TOPOLOGY * OPTIMIZER_STATE_INDEX_FIELDS
    optimizer_state_index_count resq 1
    layout_param_values resq 1
    layout_resid_row resq 1
    layout_x0_row resq 1
    layout_stream_offsets resq 7
    layout_stream_bytes resq 1

%macro LAYOUT_COPY 3
    mov rax, [%3]
    mov [%1 + %2 * 8], rax
%endmacro

section .text
layout_generate:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov qword [topology_rows_count], 0
    mov qword [layout_param_values], 0
    ; Topology order and optimizer groups follow tensor construction order.
    mov edi, KIND_WTE
    mov rsi, -1
    mov edx, OPT_GROUP_WTE
    mov rcx, [cfg_vocab]
    mov r8, [cfg_dim]
    call layout_add_topology
    xor ebx, ebx
.topology_layer:
    cmp rbx, [cfg_depth]
    jae .topology_tail
    mov r12d, KIND_ATTN_C_Q
.topology_attention:
    mov rdi, r12
    mov rsi, rbx
    mov edx, 7
    mov rcx, [cfg_dim]
    mov r8, rcx
    call layout_add_topology
    inc r12
    cmp r12, KIND_ATTN_C_PROJ
    jbe .topology_attention
    mov rax, [cfg_depth]
    dec rax
    xor rax, rbx
    test al, 1
    jnz .topology_mlp
    mov edi, KIND_ATTN_VE_GATE
    mov rsi, rbx
    mov edx, 6
    mov rcx, [cfg_heads]
    mov r8d, VE_GATE_CHANNELS
    call layout_add_topology
.topology_mlp:
    mov edi, KIND_MLP_C_FC
    mov rsi, rbx
    mov edx, 9
    mov rcx, [cfg_dim]
    shl rcx, 2
    mov r8, [cfg_dim]
    call layout_add_topology
    mov edi, KIND_MLP_C_PROJ
    mov rsi, rbx
    mov edx, 8
    mov rcx, [cfg_dim]
    lea r8, [rcx * 4]
    call layout_add_topology
    inc rbx
    jmp .topology_layer
.topology_tail:
    mov edi, KIND_LM_HEAD
    mov rsi, -1
    mov edx, OPT_GROUP_LM_HEAD
    mov rcx, [cfg_vocab]
    mov r8, [cfg_dim]
    call layout_add_topology
    mov edi, KIND_RESID_LAMBDAS
    mov rsi, -1
    mov edx, OPT_GROUP_RESID_LAMBDAS
    mov rcx, [cfg_depth]
    mov r8d, 1
    call layout_add_topology
    mov [layout_resid_row], rax
    mov edi, KIND_X0_LAMBDAS
    mov rsi, -1
    mov edx, OPT_GROUP_X0_LAMBDAS
    mov rcx, [cfg_depth]
    mov r8d, 1
    call layout_add_topology
    mov [layout_x0_row], rax
    mov edi, KIND_SMEAR_GATE
    mov rsi, -1
    mov edx, OPT_GROUP_SMEAR
    mov ecx, 1
    mov r8d, SMEAR_GATE_CHANNELS
    call layout_add_topology
    mov edi, KIND_SMEAR_LAMBDA
    mov rsi, -1
    mov edx, OPT_GROUP_SMEAR
    mov ecx, 1
    mov r8d, 1
    call layout_add_topology
    mov edi, KIND_BACKOUT_LAMBDA
    mov rsi, -1
    mov edx, OPT_GROUP_SMEAR
    mov ecx, 1
    mov r8d, 1
    call layout_add_topology
    xor ebx, ebx
.topology_value_embedding:
    cmp rbx, [cfg_depth]
    jae .counts
    mov rax, [cfg_depth]
    dec rax
    xor rax, rbx
    test al, 1
    jnz .topology_value_next
    mov edi, KIND_VALUE_EMBED
    mov rsi, rbx
    mov edx, OPT_GROUP_VALUE_EMBED
    mov rcx, [cfg_vocab]
    mov r8, [cfg_dim]
    call layout_add_topology
.topology_value_next:
    inc rbx
    jmp .topology_value_embedding

.counts:
    mov qword [topology_meta_count], 1
    LAYOUT_COPY topology_meta, TOPOLOGY_META_DEPTH, cfg_depth
    LAYOUT_COPY topology_meta, TOPOLOGY_META_MODEL_DIM, cfg_dim
    LAYOUT_COPY topology_meta, TOPOLOGY_META_N_HEAD, cfg_heads
    LAYOUT_COPY topology_meta, TOPOLOGY_META_N_KV_HEAD, cfg_heads
    LAYOUT_COPY topology_meta, TOPOLOGY_META_HEAD_DIM, cfg_head_dim
    LAYOUT_COPY topology_meta, TOPOLOGY_META_SEQ_LEN, cfg_context
    LAYOUT_COPY topology_meta, TOPOLOGY_META_VOCAB_SIZE, cfg_vocab
    LAYOUT_COPY topology_meta, TOPOLOGY_META_PADDED_VOCAB_SIZE, cfg_vocab
    mov rax, [cfg_depth]
    inc rax
    shr rax, 1
    mov [topology_meta + TOPOLOGY_META_VALUE_EMBED_LAYERS * 8], rax
    LAYOUT_COPY topology_meta, TOPOLOGY_META_TENSOR_COUNT, topology_rows_count
    mov qword [topology_meta + TOPOLOGY_META_CHECKPOINT_STATE_COUNT * 8], CHECKPOINT_STATES
    imul rax, [topology_rows_count], CHECKPOINT_STATES
    mov [topology_meta + TOPOLOGY_META_CHECKPOINT_INDEX_ROWS * 8], rax
    LAYOUT_COPY topology_meta, TOPOLOGY_META_PARAM_VALUES, layout_param_values
    imul rax, CHECKPOINT_STATES
    mov [topology_meta + TOPOLOGY_META_CHECKPOINT_VALUES * 8], rax
    mov qword [topology_meta + TOPOLOGY_META_OPTIMIZER_GROUP_COUNT * 8], SCHEDULE_OPT_GROUPS
    mov rax, [cfg_vocab]
    imul rax, [cfg_dim]
    mov [topology_meta + TOPOLOGY_META_WTE_PARAMS * 8], rax
    mov [topology_meta + TOPOLOGY_META_LM_HEAD_PARAMS * 8], rax
    imul rax, [topology_meta + TOPOLOGY_META_VALUE_EMBED_LAYERS * 8]
    mov [topology_meta + TOPOLOGY_META_VALUE_EMBED_PARAMS * 8], rax
    mov rax, [cfg_dim]
    imul rax, rax
    imul rax, [cfg_depth]
    imul rax, 12
    mov rcx, [topology_meta + TOPOLOGY_META_VALUE_EMBED_LAYERS * 8]
    imul rcx, [cfg_heads]
    imul rcx, VE_GATE_CHANNELS
    add rax, rcx
    mov [topology_meta + TOPOLOGY_META_TRANSFORMER_MATRIX_PARAMS * 8], rax
    add rax, [topology_meta + TOPOLOGY_META_LM_HEAD_PARAMS * 8]
    mov [topology_meta + TOPOLOGY_META_SCALING_PARAMS * 8], rax
    mov rax, [cfg_depth]
    lea rax, [rax * 2 + SMEAR_GATE_CHANNELS + 2]
    mov [topology_meta + TOPOLOGY_META_SCALAR_PARAMS * 8], rax
    LAYOUT_COPY topology_meta, TOPOLOGY_META_TOTAL_PARAMS, layout_param_values
    ; Independent count equality catches topology construction mistakes.
    mov rcx, [topology_meta + TOPOLOGY_META_WTE_PARAMS * 8]
    add rcx, [topology_meta + TOPOLOGY_META_VALUE_EMBED_PARAMS * 8]
    add rcx, [topology_meta + TOPOLOGY_META_LM_HEAD_PARAMS * 8]
    add rcx, [topology_meta + TOPOLOGY_META_TRANSFORMER_MATRIX_PARAMS * 8]
    add rcx, [topology_meta + TOPOLOGY_META_SCALAR_PARAMS * 8]
    cmp rax, rcx
    jne schedule_fail

    mov qword [schedule_i64_count], 1
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_DEPTH, cfg_depth
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_ASPECT_RATIO, cfg_aspect_ratio
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_HEAD_DIM, cfg_head_dim
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_SEQ_LEN, cfg_context
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_VOCAB_SIZE, cfg_vocab
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_PADDED_VOCAB_SIZE, cfg_vocab
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_MODEL_DIM, cfg_dim
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_N_HEAD, cfg_heads
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_N_KV_HEAD, cfg_heads
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_N_LAYER, cfg_depth
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_VALUE_EMBED_LAYERS, topology_meta + TOPOLOGY_META_VALUE_EMBED_LAYERS * 8
    lea rsi, [topology_meta + TOPOLOGY_META_WTE_PARAMS * 8]
    lea rdi, [schedule_i64 + SCHEDULE_I64_WTE_PARAMS * 8]
    mov ecx, 7
    rep movsq
    mov rax, [topology_meta + TOPOLOGY_META_SCALING_PARAMS * 8]
    shl rax, 1
    mov [schedule_i64 + SCHEDULE_I64_TARGET_TOKENS * 8], rax
    mov rcx, [cfg_rows]
    imul rcx, [cfg_grad_accum]
    mov [schedule_i64 + SCHEDULE_I64_TOTAL_BATCH_SIZE * 8], rcx
    xor edx, edx
    div rcx
    test rax, rax
    jz schedule_fail
    cmp rax, SCHEDULE_MAX_ITERATIONS
    ja schedule_fail
    mov [cfg_iterations], rax
    mov [schedule_i64 + SCHEDULE_I64_NUM_ITERATIONS * 8], rax
    imul rax, rcx
    mov [schedule_i64 + SCHEDULE_I64_TOTAL_TOKENS * 8], rax
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_DEVICE_BATCH_SIZE, cfg_batch
    mov qword [schedule_i64 + SCHEDULE_I64_WORLD_SIZE * 8], 1
    LAYOUT_COPY schedule_i64, SCHEDULE_I64_GRAD_ACCUM_STEPS, cfg_grad_accum
    mov rax, [cfg_rows]
    shl rax, 1
    mov [schedule_i64 + SCHEDULE_I64_EVAL_TOKENS * 8], rax
    mov qword [schedule_i64 + SCHEDULE_I64_EVAL_STEPS * 8], 2
    mov qword [schedule_i64 + SCHEDULE_I64_WARMUP_STEPS * 8], 40
    mov qword [cfg_warmup], 40
    cvtsi2sd xmm0, qword [cfg_iterations]
    mulsd xmm0, [layout_warmdown_ratio]
    cvtsd2si rax, xmm0
    mov [cfg_warmdown], rax
    mov [schedule_i64 + SCHEDULE_I64_WARMDOWN_ITERS * 8], rax

    ; Checkpoint states retain dense checkpoint offsets independently of the
    ; optimizer's factored second moments below.
    xor ebx, ebx
    xor r12d, r12d
.checkpoint_state:
    xor r13d, r13d
.checkpoint_tensor:
    cmp r13, [topology_rows_count]
    jae .checkpoint_state_next
    mov rax, r13
    shl rax, 6
    lea rsi, [topology_rows + rax]
    imul rax, rbx, CHECKPOINT_INDEX_FIELDS * 8
    lea rdi, [checkpoint_index + rax]
    mov [rdi], r13
    mov [rdi + 8], r12
    mov [rdi + 16], r13
    mov rax, [rsi + 32]
    mov [rdi + 24], rax
    mov rcx, r12
    imul rcx, [layout_param_values]
    add rax, rcx
    mov [rdi + 32], rax
    mov rax, [rsi + 40]
    mov [rdi + 40], rax
    mov rax, [rsi + 8]
    mov [rdi + 48], rax
    mov rax, [rsi + 16]
    mov [rdi + 56], rax
    mov rax, [rsi + 24]
    mov [rdi + 64], rax
    mov rax, [rsi + 48]
    mov [rdi + 72], rax
    mov rax, [rsi + 56]
    mov [rdi + 80], rax
    inc rbx
    inc r13
    jmp .checkpoint_tensor
.checkpoint_state_next:
    inc r12
    cmp r12, CHECKPOINT_STATES
    jb .checkpoint_state
    mov [checkpoint_index_count], rbx
    LAYOUT_COPY device_slot_index_count, 0, topology_rows_count
    xor ebx, ebx
.allocation_tensor:
    cmp rbx, [topology_rows_count]
    jae .layer_index
    mov rax, rbx
    shl rax, 6
    lea r15, [topology_rows + rax]
    xor r12d, r12d
.allocation_buffer:
    mov rax, r12
    imul rax, [topology_rows_count]
    add rax, rbx
    shl rax, 3
    mov r14, rax
    imul rax, rbx, DEVICE_SLOT_INDEX_FIELDS
    add rax, r12
    mov [device_slot_index + rax * 8], r14
    imul rax, ALLOCATION_PLAN_FIELDS * 8
    lea rdi, [allocation_plan + rax]
    mov [rdi], rbx
    mov [rdi + 8], r12
    mov [rdi + 16], rbx
    mov rax, -1
    mov rcx, -1
    test r12, r12
    jz .allocation_checkpoint
    cmp r12, BUFFER_KIND_OPTIM_M
    jb .allocation_state_ready
    lea rax, [r12 - 2]
.allocation_checkpoint:
    test r12, r12
    jnz .allocation_have_state
    xor eax, eax
.allocation_have_state:
    mov rcx, rax
    imul rcx, [layout_param_values]
    add rcx, [r15 + 32]
.allocation_state_ready:
    mov [rdi + 24], rax
    mov [rdi + 32], r14
    mov rax, [r15 + 32]
    mov [rdi + 40], rax
    mov [rdi + 48], rcx
    mov rax, [r15 + 40]
    mov [rdi + 56], rax
    shl rax, 2
    mov [rdi + 64], rax
    mov rax, [r15 + 8]
    mov [rdi + 72], rax
    mov rax, [r15 + 16]
    mov [rdi + 80], rax
    mov rax, [r15 + 24]
    mov [rdi + 88], rax
    mov rax, [r15 + 48]
    mov [rdi + 96], rax
    mov rax, [r15 + 56]
    mov [rdi + 104], rax
    inc r12
    cmp r12, DEVICE_SLOT_INDEX_FIELDS
    jb .allocation_buffer
    inc rbx
    jmp .allocation_tensor

.layer_index:
    imul rax, [topology_rows_count], DEVICE_SLOT_INDEX_FIELDS
    mov [allocation_plan_count], rax
    LAYOUT_COPY layer_param_index_count, 0, cfg_depth
    xor ebx, ebx
.layer_index_loop:
    cmp rbx, [cfg_depth]
    jae .activation_global
    imul rax, rbx, LAYER_PARAM_INDEX_FIELDS * 8
    lea r15, [layer_param_index + rax]
    mov [r15], rbx
    mov rax, [cfg_context]
    mov rcx, rbx
    and ecx, 3
    cmp ecx, 3
    je .layer_window_ready
    mov rcx, [cfg_depth]
    dec rcx
    cmp rbx, rcx
    je .layer_window_ready
    shr rax, 2
    add rax, 127
    and rax, -128
.layer_window_ready:
    mov [r15 + 8], rax
    mov rax, [cfg_depth]
    dec rax
    xor rax, rbx
    not rax
    and eax, 1
    mov [r15 + 16], rax
    xor r12d, r12d
.layer_kind:
    ; First four kinds are q/k/v/proj, then gate/fc/proj/value table.
    lea rdi, [r12 + KIND_ATTN_C_Q]
    cmp r12, 4
    jb .layer_kind_ready
    mov edi, KIND_ATTN_VE_GATE
    cmp r12, 4
    je .layer_kind_ready
    mov edi, KIND_MLP_C_FC
    cmp r12, 5
    je .layer_kind_ready
    mov edi, KIND_MLP_C_PROJ
    cmp r12, 6
    je .layer_kind_ready
    mov edi, KIND_VALUE_EMBED
.layer_kind_ready:
    mov rsi, rbx
    call layout_find_topology
    mov [r15 + 24 + r12 * 8], rax
    test rax, rax
    js .layer_slot_ready
    shl rax, 3
.layer_slot_ready:
    mov [r15 + 88 + r12 * 8], rax
    inc r12
    cmp r12, 8
    jb .layer_kind
    mov rax, [layout_resid_row]
    shl rax, 6
    mov rax, [topology_rows + rax + 32]
    add rax, rbx
    mov [r15 + 152], rax
    mov rax, [layout_x0_row]
    shl rax, 6
    mov rax, [topology_rows + rax + 32]
    add rax, rbx
    mov [r15 + 160], rax
    inc rbx
    jmp .layer_index_loop

.activation_global:
    mov qword [activation_workspace_plan_count], 0
    xor ebx, ebx
.activation_global_loop:
    mov rdi, rbx
    xor esi, esi
    mov rdx, -1
    mov rcx, [cfg_rows]
    mov r8, [cfg_batch]
    mov r9, [cfg_context]
    mov r10d, 1
    mov r11d, DTYPE_I32
    cmp rbx, ACTIVATION_KIND_LOSS
    jb .activation_global_ready
    mov rcx, [cfg_iterations]
    cmp rbx, ACTIVATION_KIND_LOSS
    je .activation_loss_ready
    mov ecx, 2
.activation_loss_ready:
    mov r8, rcx
    mov r9d, 1
    mov r11d, DTYPE_F32
.activation_global_ready:
    call layout_add_activation
    inc rbx
    cmp rbx, 4
    jb .activation_global_loop
    xor ebx, ebx
.activation_hidden:
    mov edi, ACTIVATION_KIND_SAVED_HIDDEN
    mov esi, ACTIVATION_SCOPE_SAVED
    mov rdx, rbx
    mov rcx, [cfg_rows]
    imul rcx, [cfg_dim]
    mov r8, [cfg_rows]
    mov r9, [cfg_dim]
    mov r10d, 1
    mov r11d, DTYPE_F32
    call layout_add_activation
    inc rbx
    cmp rbx, [cfg_depth]
    jbe .activation_hidden
    xor ebx, ebx
.activation_reusable:
    lea rdi, [rbx + ACTIVATION_KIND_X]
    mov esi, ACTIVATION_SCOPE_REUSABLE
    mov rdx, -1
    mov r8, [cfg_rows]
    mov r9, [cfg_dim]
    mov r10d, 1
    movzx eax, byte [layout_activation_shapes + rbx]
    cmp eax, 2
    je .activation_scores
    cmp eax, 1
    jne .activation_not_qkv
    imul r9, 3
.activation_not_qkv:
    cmp eax, 3
    jne .activation_not_mlp
    shl r9, 2
.activation_not_mlp:
    cmp eax, 4
    jne .activation_shape_ready
    mov r9, [cfg_vocab]
    jmp .activation_shape_ready
.activation_scores:
    mov r8, [cfg_heads]
    imul r8, [cfg_batch]
    mov r9, [cfg_context]
    mov r10, r9
.activation_shape_ready:
    mov rcx, r8
    imul rcx, r9
    imul rcx, r10
    mov r11d, DTYPE_F32
    cmp rdi, ACTIVATION_KIND_MLP_ACT
    jne .activation_dtype_ready
    cmp qword [cfg_bf16_act], 0
    je .activation_dtype_ready
    mov r11d, DTYPE_BF16
.activation_dtype_ready:
    call layout_add_activation
    inc rbx
    cmp rbx, 38
    jb .activation_reusable

    mov qword [runtime_policy_count], 4
    xor ebx, ebx
.policy:
    imul rax, rbx, RUNTIME_POLICY_FIELDS * 8
    lea rdi, [runtime_policy + rax]
    mov qword [rdi], 1
    imul rax, rbx, 24
    mov rcx, [layout_policy_caps + rax]
    mov [rdi + 8], rcx
    mov rcx, [layout_policy_caps + rax + 8]
    mov [rdi + 16], rcx
    mov rcx, [layout_policy_caps + rax + 16]
    mov [rdi + 24], rcx
    mov qword [rdi + 32], 1
    mov [rdi + 40], rbx
    mov rax, [allocation_plan_count]
    mov [rdi + 48], rax
    mov rax, [activation_workspace_plan_count]
    mov [rdi + 56], rax
    inc rbx
    cmp rbx, 4
    jb .policy
    lea rdi, [parameter_probe]
    mov rsi, [layout_resid_row]
    call layout_parameter_record
    mov qword [parameter_probe_count], 1
    mov qword [parameter_stage_plan_count], 0
    xor ebx, ebx
.stage:
    cmp rbx, [topology_rows_count]
    jae .frontier_start
    mov rax, rbx
    shl rax, 6
    cmp qword [topology_rows + rax + 40], 4096 / 4
    ja .stage_next
    imul rax, [parameter_stage_plan_count], PARAMETER_STAGE_PLAN_FIELDS * 8
    lea rdi, [parameter_stage_plan + rax]
    mov rsi, rbx
    call layout_parameter_record
    inc qword [parameter_stage_plan_count]
.stage_next:
    inc rbx
    jmp .stage

.frontier_start:
    lea rdi, [layout_stream_offsets]
    mov rax, -1
    mov ecx, 7
    rep stosq
    mov qword [layout_stream_bytes], 0
    mov qword [frontier_parameter_stream_count], 0
    xor ebx, ebx
.frontier_layer:
    cmp rbx, [cfg_depth]
    jae .optimizer_groups
    imul rax, rbx, LAYER_PARAM_INDEX_FIELDS * 8
    lea r15, [layer_param_index + rax]
    xor r12d, r12d
.frontier_stage:
    imul rax, r12, 24
    mov r13, [layout_stream_specs + rax]
    cmp r13, 6
    jne .frontier_enabled
    cmp qword [r15 + 16], 0
    je .frontier_next
.frontier_enabled:
    mov rcx, [layout_stream_specs + rax + 8]
    mov r14, [r15 + rcx * 8]
    mov rcx, r14
    shl rcx, 6
    mov r8, [topology_rows + rcx + 40]
    lea r9, [r8 * 4]
    cmp qword [layout_stream_offsets + r13 * 8], -1
    jne .frontier_source_ready
    mov rcx, [layout_stream_bytes]
    mov [layout_stream_offsets + r13 * 8], rcx
    add [layout_stream_bytes], r9
.frontier_source_ready:
    mov rcx, [frontier_parameter_stream_count]
    cmp rcx, SCHEDULE_MAX_FRONTIER
    jae schedule_fail
    imul rdx, rcx, FRONTIER_PARAMETER_STREAM_FIELDS * 8
    lea rdi, [frontier_parameter_stream + rdx]
    mov qword [rdi], 1
    mov [rdi + 8], rcx
    mov [rdi + 16], rbx
    mov [rdi + 24], r13
    mov [rdi + 32], r14
    mov rdx, [layout_stream_specs + rax + 16]
    mov rdx, [r15 + rdx * 8]
    mov [rdi + 40], rdx
    mov [rdi + 48], r13
    mov rax, r14
    shl rax, 6
    mov rax, [topology_rows + rax + 32]
    shl rax, 2
    mov [rdi + 56], rax
    mov rax, [layout_stream_offsets + r13 * 8]
    mov [rdi + 64], rax
    mov [rdi + 72], r8
    mov [rdi + 80], r9
    inc qword [frontier_parameter_stream_count]
.frontier_next:
    inc r12
    cmp r12, 7
    jb .frontier_stage
    inc rbx
    jmp .frontier_layer

.optimizer_groups:
    mov qword [optimizer_group_index_count], SCHEDULE_OPT_GROUPS
    xor ebx, ebx
.optimizer_group:
    imul rax, rbx, OPTIMIZER_GROUP_FIELDS * 8
    lea rdi, [optimizer_group_index + rax]
    mov [rdi], rbx
    mov qword [rdi + 8], OPTIMIZER_ADAMW
    xor eax, eax
    mov [rdi + 16], rax
    mov [rdi + 24], rax
    mov [rdi + 32], rax
    mov [rdi + 40], rax
    cmp rbx, 6
    jb .optimizer_group_next
    mov qword [rdi + 8], OPTIMIZER_MUON
    mov qword [rdi + 32], 5
    mov rcx, [cfg_dim]
    mov rdx, rcx
    cmp rbx, 6
    jne .optimizer_not_gate
    mov rcx, [cfg_heads]
    mov edx, VE_GATE_CHANNELS
.optimizer_not_gate:
    cmp rbx, 8
    jne .optimizer_not_proj
    shl rdx, 2
.optimizer_not_proj:
    cmp rbx, 9
    jne .optimizer_group_shape
    shl rcx, 2
.optimizer_group_shape:
    mov [rdi + 16], rcx
    mov [rdi + 24], rdx
    mov rax, -1
    cmp rcx, rdx
    jae .optimizer_group_reduction
    dec rax
.optimizer_group_reduction:
    mov [rdi + 40], rax
.optimizer_group_next:
    inc rbx
    cmp rbx, SCHEDULE_OPT_GROUPS
    jb .optimizer_group
    xor ebx, ebx
    xor r12d, r12d
    xor r14d, r14d
.optimizer_state:
    xor r13d, r13d
.optimizer_tensor:
    cmp r13, [topology_rows_count]
    jae .optimizer_state_next
    mov rax, r13
    shl rax, 6
    lea rsi, [topology_rows + rax]
    imul rax, rbx, OPTIMIZER_STATE_INDEX_FIELDS * 8
    lea rdi, [optimizer_state_index + rax]
    mov [rdi], r13
    mov [rdi + 8], r12
    mov [rdi + 16], r13
    mov [rdi + 24], r14
    mov rdx, [rsi + 40]
    cmp r12, 2
    jne .optimizer_state_count_ready
    cmp qword [rsi + 24], 6
    jb .optimizer_state_count_ready
    mov rdx, [rsi + 48]
    cmp rdx, [rsi + 56]
    cmovb rdx, [rsi + 56]
.optimizer_state_count_ready:
    mov [rdi + 32], rdx
    add r14, rdx
    mov rax, [rsi + 8]
    mov [rdi + 40], rax
    mov rax, [rsi + 16]
    mov [rdi + 48], rax
    mov rax, [rsi + 24]
    mov [rdi + 56], rax
    mov rax, [rsi + 48]
    mov [rdi + 64], rax
    mov rax, [rsi + 56]
    mov [rdi + 72], rax
    inc r13
    inc rbx
    jmp .optimizer_tensor
.optimizer_state_next:
    inc r12
    cmp r12, CHECKPOINT_STATES
    jb .optimizer_state
    mov [optimizer_state_index_count], rbx
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Add topology(kind=rdi,layer=rsi,group=rdx,dim0=rcx,dim1=r8).
; Return topology ordinal in rax. Only caller-saved registers are modified.
layout_add_topology:
    mov rax, [topology_rows_count]
    cmp rax, SCHEDULE_MAX_TOPOLOGY
    jae schedule_fail
    mov r9, rax
    shl r9, 6
    lea r10, [topology_rows + r9]
    mov [r10], rax
    mov [r10 + 8], rdi
    mov [r10 + 16], rsi
    mov [r10 + 24], rdx
    mov r9, [layout_param_values]
    mov [r10 + 32], r9
    mov r11, rcx
    imul r11, r8
    mov [r10 + 40], r11
    mov [r10 + 48], rcx
    mov [r10 + 56], r8
    add [layout_param_values], r11
    inc qword [topology_rows_count]
    ret

; Find topology(kind=rdi,layer=rsi), returning ordinal or -1.
layout_find_topology:
    xor eax, eax
.row:
    cmp rax, [topology_rows_count]
    jae .missing
    mov rdx, rax
    shl rdx, 6
    cmp [topology_rows + rdx + 8], rdi
    jne .next
    cmp [topology_rows + rdx + 16], rsi
    je .done
.next:
    inc rax
    jmp .row
.missing:
    mov rax, -1
.done:
    ret

; Add activation(kind=rdi,scope=rsi,layer=rdx,count=rcx,
;                dim0=r8,dim1=r9,dim2=r10,dtype=r11).
layout_add_activation:
    push rbx
    mov rax, [activation_workspace_plan_count]
    cmp rax, SCHEDULE_MAX_ACTIVATIONS
    jae schedule_fail
    imul rbx, rax, ACTIVATION_WORKSPACE_PLAN_FIELDS * 8
    lea rbx, [activation_workspace_plan + rbx]
    mov [rbx], rdi
    mov [rbx + 8], rsi
    mov [rbx + 16], rdx
    mov rdi, [topology_rows_count]
    imul rdi, DEVICE_SLOT_INDEX_FIELDS
    add rdi, rax
    shl rdi, 3
    mov [rbx + 24], rdi
    mov [rbx + 32], rcx
    shl rcx, 2
    cmp r11, DTYPE_BF16
    jne .bytes_ready
    shr rcx, 1
.bytes_ready:
    mov [rbx + 40], rcx
    mov [rbx + 48], r11
    mov [rbx + 56], r8
    mov [rbx + 64], r9
    mov [rbx + 72], r10
    inc qword [activation_workspace_plan_count]
    pop rbx
    ret

; Fill one parameter-probe/stage row at rdi from topology ordinal rsi.
layout_parameter_record:
    mov rax, rsi
    shl rax, 6
    lea r10, [topology_rows + rax]
    mov [rdi], rsi
    imul rax, rsi, DEVICE_SLOT_INDEX_FIELDS
    mov [rdi + 8], rax
    add rax, BUFFER_KIND_SCRATCH_GRAD
    mov [rdi + 16], rax
    lea rax, [rsi * 8]
    mov [rdi + 24], rax
    mov rcx, [topology_rows_count]
    shl rcx, 4
    add rax, rcx
    mov [rdi + 32], rax
    mov [rdi + 40], rsi
    mov rax, [r10 + 32]
    mov [rdi + 48], rax
    mov [rdi + 56], rax
    mov rax, [r10 + 40]
    mov [rdi + 64], rax
    lea rcx, [rax * 4]
    mov [rdi + 72], rcx
    mov ecx, 8
    cmp rax, rcx
    cmova rax, rcx
    mov [rdi + 112], rax
    mov rax, [r10 + 8]
    mov [rdi + 80], rax
    mov rax, [r10 + 16]
    mov [rdi + 88], rax
    mov rax, [r10 + 48]
    mov [rdi + 96], rax
    mov rax, [r10 + 56]
    mov [rdi + 104], rax
    ret

%macro LAYOUT_EMIT 4
    lea rdi, [%1]
    lea rsi, [%2]
    imul rdx, [%3], %4 * 8
    call emit_file
%endmacro
layout_emit:
    sub rsp, 8
    LAYOUT_EMIT layout_file_schedule, schedule_i64, schedule_i64_count, SCHEDULE_I64_FIELDS
    LAYOUT_EMIT layout_file_meta, topology_meta, topology_meta_count, TOPOLOGY_META_FIELDS
    LAYOUT_EMIT layout_file_topology, topology_rows, topology_rows_count, TOPOLOGY_ROW_FIELDS
    LAYOUT_EMIT layout_file_checkpoint, checkpoint_index, checkpoint_index_count, CHECKPOINT_INDEX_FIELDS
    LAYOUT_EMIT layout_file_slots, device_slot_index, device_slot_index_count, DEVICE_SLOT_INDEX_FIELDS
    LAYOUT_EMIT layout_file_allocation, allocation_plan, allocation_plan_count, ALLOCATION_PLAN_FIELDS
    LAYOUT_EMIT layout_file_layers, layer_param_index, layer_param_index_count, LAYER_PARAM_INDEX_FIELDS
    LAYOUT_EMIT layout_file_activations, activation_workspace_plan, activation_workspace_plan_count, ACTIVATION_WORKSPACE_PLAN_FIELDS
    LAYOUT_EMIT layout_file_policy, runtime_policy, runtime_policy_count, RUNTIME_POLICY_FIELDS
    LAYOUT_EMIT layout_file_probe, parameter_probe, parameter_probe_count, PARAMETER_PROBE_FIELDS
    LAYOUT_EMIT layout_file_stage, parameter_stage_plan, parameter_stage_plan_count, PARAMETER_STAGE_PLAN_FIELDS
    LAYOUT_EMIT layout_file_frontier, frontier_parameter_stream, frontier_parameter_stream_count, FRONTIER_PARAMETER_STREAM_FIELDS
    LAYOUT_EMIT layout_file_groups, optimizer_group_index, optimizer_group_index_count, OPTIMIZER_GROUP_FIELDS
    LAYOUT_EMIT layout_file_optimizer_states, optimizer_state_index, optimizer_state_index_count, OPTIMIZER_STATE_INDEX_FIELDS
    add rsp, 8
    ret
%endif
