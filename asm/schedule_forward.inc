; Parameterized native forward/probe/backward plan construction.
; All output cells use the existing signed-i64 table ABIs. The only fixed
; numbers below are schema indices, launch widths and IEEE-754 constants.
;
; Shared aliases are bound to the schedule compiler's layout tables:
; SF_DEPTH, SF_DIM, SF_CONTEXT, SF_HEADS: memory operands (qword integers).
; SF_TOPOLOGY, SF_CHECKPOINT, SF_DEVICE, SF_LAYER, SF_ACTIVATION, SF_STAGE:
; addresses of inline arrays. SF_ACTIVATION_COUNT/SF_STAGE_COUNT are row counts.
; SF_WRITE: (rdi=suffix C string,rsi=buffer,rdx=byte length), preserves SysV.
;
; Entry schedule_forward_generate preserves all SysV callee-saved registers.
; Entry forward_emit writes its complete output set after generation.

%define SF_DEPTH [cfg_depth]
%define SF_DIM [cfg_dim]
%define SF_CONTEXT [cfg_context]
%define SF_HEADS [cfg_heads]
%define SF_TOPOLOGY topology_rows
%define SF_CHECKPOINT checkpoint_index
%define SF_DEVICE device_slot_index
%define SF_LAYER layer_param_index
%define SF_ACTIVATION activation_workspace_plan
%define SF_STAGE parameter_stage_plan
%define SF_ACTIVATION_COUNT [activation_workspace_plan_count]
%define SF_STAGE_COUNT [parameter_stage_plan_count]
%define SF_WRITE emit_file

%ifndef SF_MAX_DEPTH
%ifdef SCHEDULE_MAX_DEPTH
%define SF_MAX_DEPTH SCHEDULE_MAX_DEPTH
%else
%define SF_MAX_DEPTH 32
%endif
%endif

%macro SF_SET 2
    mov rax, %2
    mov [rdi + %1*8], rax
%endmacro
%macro SF_GRID 3
    mov rax, %2
    add rax, (1 << %3) - 1
    shr rax, %3
    mov [rdi + %1*8], rax
%endmacro
; Select a layer tensor by column in layer_param_index. r9/r10 become its
; topology/checkpoint row pointers. Device slots are read from the layer map.
%macro SF_TENSOR 1
    mov rcx, [r12 + %1*8]
    imul r9, rcx, 8*8
    add r9, SF_TOPOLOGY
    imul r10, rcx, 11*8
    add r10, SF_CHECKPOINT
%endmacro
%macro SF_CUR 3
    imul rax, r15, %2*8
    lea rax, [%1 + rax]
    mov [%3], rax
%endmacro
%macro SF_EMIT 3
    lea rdi, [%1]
    lea rsi, [%2]
    mov rdx, %3
    call SF_WRITE
%endmacro

section .bss
alignb 8
sf_workspace_rows resq 43
sf_workspace_slots resq 43
sf_saved_rows resq SF_MAX_DEPTH+1
sf_saved_slots resq SF_MAX_DEPTH+1
sf_dim_squared resq 1
sf_model_values resq 1
sf_mlp_values resq 1
sf_score_values resq 1
sf_stream_values resq 1
sf_stream_accum_values resq 1
sf_first_value_layer resq 1
sf_resid_topology resq 1
sf_x0_topology resq 1
sf_cur_input resq 1
sf_cur_projection resq 1
sf_cur_value_residual resq 1
sf_cur_rotary resq 1
sf_cur_score resq 1
sf_cur_value resq 1
sf_cur_output resq 1
sf_cur_mlp resq 1
sf_cur_forward resq 1
sf_inputs resq SF_MAX_DEPTH*30
sf_projections resq SF_MAX_DEPTH*32
sf_value_residuals resq SF_MAX_DEPTH*29
sf_rotaries resq SF_MAX_DEPTH*18
sf_scores resq SF_MAX_DEPTH*21
sf_values resq SF_MAX_DEPTH*28
sf_outputs resq SF_MAX_DEPTH*24
sf_mlps resq SF_MAX_DEPTH*44
layer_forward_plan:
sf_forward resq SF_MAX_DEPTH*131
layer_forward_plan_count resq 1
forward_residency_plan:
sf_residency resq SF_MAX_DEPTH*29
forward_residency_plan_count resq 1
backward_plan:
sf_backward resq SF_MAX_DEPTH*49
backward_plan_count resq 1
layer_probe:
sf_layer_probe resq 19
value_embed_stream:
sf_value_stream resq 92
layer_forward_probe_plan:
sf_forward_probe resq 2*131
layer_forward_probe_plan_count resq 1
sf_model_matrix_bytes resq 1
sf_mlp_matrix_bytes resq 1
sf_gate_bytes resq 1
sf_hidden_bytes resq 1
sf_parameter_capacity resq 1
sf_hidden_capacity resq 1
; Single-row diagnostics alias the same computed per-layer tables. No baked
; profile payloads or separate copies can diverge from the complete plans.
interlayer_probe equ sf_inputs+2*30*8
block_transition equ sf_inputs+3*30*8
attention_projection equ sf_projections+2*32*8
layer3_attention_projection equ sf_projections+3*32*8
layer3_value_residual equ sf_value_residuals+3*29*8
rotary_qk equ sf_rotaries+2*18*8
layer3_rotary_qk equ sf_rotaries+3*18*8
attention_score equ sf_scores+2*21*8
layer3_attention_score equ sf_scores+3*21*8
attention_value equ sf_values+2*28*8
layer3_attention_value equ sf_values+3*28*8
attention_output equ sf_outputs+2*24*8
layer3_attention_output equ sf_outputs+3*24*8
block_mlp equ sf_mlps+2*44*8
layer3_block_mlp equ sf_mlps+3*44*8
sf_single_counts:
layer_probe_count resq 1
value_embed_stream_count resq 1
interlayer_probe_count resq 1
block_transition_count resq 1
attention_projection_count resq 1
layer3_attention_projection_count resq 1
layer3_value_residual_count resq 1
rotary_qk_count resq 1
layer3_rotary_qk_count resq 1
attention_score_count resq 1
layer3_attention_score_count resq 1
attention_value_count resq 1
layer3_attention_value_count resq 1
attention_output_count resq 1
layer3_attention_output_count resq 1
block_mlp_count resq 1
layer3_block_mlp_count resq 1

section .text
schedule_forward_generate:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rax, SF_DEPTH
    cmp rax, SF_MAX_DEPTH
    ja schedule_fail
    mov [layer_forward_plan_count], rax
    mov [forward_residency_plan_count], rax
    mov [backward_plan_count], rax
    mov qword [layer_forward_probe_plan_count], 2
    lea rdi, [sf_single_counts]
    mov eax, 1
    mov ecx, 17
    rep stosq
    mov rax, SF_DIM
    imul rax, rax
    mov [sf_dim_squared], rax
    mov rax, SF_CONTEXT
    imul rax, SF_DIM
    mov [sf_model_values], rax
    shl rax, 2
    mov [sf_mlp_values], rax
    mov rax, SF_CONTEXT
    imul rax, rax
    imul rax, SF_HEADS
    mov [sf_score_values], rax
    mov rax, SF_HEADS
    imul rax, 12
    mov [sf_stream_values], rax
    imul rax, SF_CONTEXT
    mov [sf_stream_accum_values], rax
    ; Build explicit workspace maps; no assumptions about activation-row order.
    mov rsi, SF_ACTIVATION
    xor ecx, ecx
.map_activations:
    cmp rcx, SF_ACTIVATION_COUNT
    jae .map_done
    mov rax, [rsi]
    cmp qword [rsi+8], 2
    jne .saved
    mov [sf_workspace_rows+rax*8], rcx
    mov rdx, [rsi+24]
    mov [sf_workspace_slots+rax*8], rdx
    jmp .map_next
.saved:
    cmp eax, 4
    jne .map_next
    cmp qword [rsi+8], 1
    jne .map_next
    mov rax, [rsi+16]
    mov [sf_saved_rows+rax*8], rcx
    mov rdx, [rsi+24]
    mov [sf_saved_slots+rax*8], rdx
.map_next:
    add rsi, 10*8
    inc rcx
    jmp .map_activations
.map_done:
    ; The global scalar topology rows follow the layer's parameter maps.
    mov rsi, SF_TOPOLOGY
    xor ecx, ecx
.find_scalars:
    mov rax, [rsi+8]
    cmp eax, 10
    jne .not_resid
    mov [sf_resid_topology], rcx
.not_resid:
    cmp eax, 11
    jne .not_x0
    mov [sf_x0_topology], rcx
    jmp .scalars_done
.not_x0:
    add rsi, 8*8
    inc rcx
    jmp .find_scalars
.scalars_done:
    xor r15d, r15d
.layer_loop:
    imul r12, r15, 21*8
    add r12, SF_LAYER
    SF_CUR sf_inputs, 30, sf_cur_input
    SF_CUR sf_projections, 32, sf_cur_projection
    SF_CUR sf_value_residuals, 29, sf_cur_value_residual
    SF_CUR sf_rotaries, 18, sf_cur_rotary
    SF_CUR sf_scores, 21, sf_cur_score
    SF_CUR sf_values, 28, sf_cur_value
    SF_CUR sf_outputs, 24, sf_cur_output
    SF_CUR sf_mlps, 44, sf_cur_mlp
    SF_CUR sf_forward, 131, sf_cur_forward
    call sf_make_input
    call sf_make_projection
    cmp qword [r12+2*8], 0
    je .without_value
    call sf_make_value_residual
.without_value:
    call sf_make_rotary
    call sf_make_score
    call sf_make_value
    call sf_make_output
    call sf_make_mlp
    inc r15
    cmp r15, SF_DEPTH
    jb .layer_loop
    xor r15d, r15d
.forward_loop:
    imul r12, r15, 21*8
    add r12, SF_LAYER
    SF_CUR sf_inputs, 30, sf_cur_input
    SF_CUR sf_value_residuals, 29, sf_cur_value_residual
    SF_CUR sf_rotaries, 18, sf_cur_rotary
    SF_CUR sf_scores, 21, sf_cur_score
    SF_CUR sf_values, 28, sf_cur_value
    SF_CUR sf_outputs, 24, sf_cur_output
    SF_CUR sf_mlps, 44, sf_cur_mlp
    SF_CUR sf_forward, 131, sf_cur_forward
    call sf_make_forward
    inc r15
    cmp r15, SF_DEPTH
    jb .forward_loop
    call sf_make_residency
    call sf_make_backward
    call sf_make_layer_probe
    call sf_make_value_stream
    ; The diagnostic probe table is the layer2/3 subset, with local ordinals.
    lea rsi, [sf_forward+2*131*8]
    lea rdi, [sf_forward_probe]
    mov ecx, 2*131
    rep movsq
    mov qword [sf_forward_probe+1*8], 0
    mov qword [sf_forward_probe+131*8+1*8], 1
    ; Layer3 has no successor in this two-row diagnostic table, even when the
    ; complete model has later layers.
    lea rdi, [sf_forward_probe+131*8+114*8]
    mov qword [rdi], 0
    add rdi, 8
    mov rax, -1
    mov ecx, 10
    rep stosq
    xor eax, eax
    mov ecx, 5
    rep stosq
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Build the transition into this layer; layer0 uses the initial-input sentinel.
sf_make_input:
    mov rdi, [sf_cur_input]
    mov rax, -1
    mov ecx, 30
    rep stosq
    mov rdi, [sf_cur_input]
    mov rax, r15
    dec rax
    mov [rdi], rax
    SF_SET 1, r15
    SF_SET 17, [sf_saved_rows+r15*8]
    SF_SET 18, [sf_saved_slots+r15*8]
    SF_SET 19, [sf_workspace_rows+6*8]
    SF_SET 20, [sf_workspace_slots+6*8]
    SF_SET 21, SF_CONTEXT
    SF_SET 22, SF_DIM
    SF_SET 23, [sf_model_values]
    mov rax, [sf_model_values]
    shl rax, 2
    mov [rdi+24*8], rax
    SF_SET 27, 256
    SF_SET 28, SF_CONTEXT
    SF_SET 29, 0x3c000000
    test r15, r15
    jz .done
    mov rcx, [sf_resid_topology]
    SF_SET 2, rcx
    imul r8, rcx, 5*8
    add r8, SF_DEVICE
    SF_SET 3, [r8]
    imul r8, rcx, 11*8
    add r8, SF_CHECKPOINT
    SF_SET 4, [r8+4*8]
    imul r8, rcx, 8*8
    add r8, SF_TOPOLOGY
    SF_SET 5, [r8+4*8]
    mov rcx, [sf_x0_topology]
    SF_SET 6, rcx
    imul r8, rcx, 5*8
    add r8, SF_DEVICE
    SF_SET 7, [r8]
    imul r8, rcx, 11*8
    add r8, SF_CHECKPOINT
    SF_SET 8, [r8+4*8]
    imul r8, rcx, 8*8
    add r8, SF_TOPOLOGY
    SF_SET 9, [r8+4*8]
    SF_SET 10, r15
    mov eax, [resid_lambda_seed+r15*4]
    mov [rdi+11*8], rax
    mov eax, [x0_lambda_seed+r15*4]
    mov [rdi+12*8], rax
    SF_SET 13, [sf_workspace_rows+22*8]
    SF_SET 14, [sf_workspace_slots+22*8]
    SF_SET 15, [sf_saved_rows]
    SF_SET 16, [sf_saved_slots]
    SF_SET 25, 256
    SF_GRID 26, [sf_model_values], 8
.done:
    ret


sf_make_projection:
    mov rdi, [sf_cur_projection]
    SF_SET 0, [r12+0*8]
    SF_SET 1, [r12+0*8]
    mov r8, [sf_cur_input]
    SF_SET 2, [r8+19*8]
    SF_SET 3, [r8+20*8]
    SF_SET 4, SF_CONTEXT
    SF_SET 5, SF_DIM
    SF_SET 6, SF_DIM
    SF_SET 7, [sf_dim_squared]
    mov rax, [sf_dim_squared]
    shl rax, 2
    mov [rdi+8*8], rax
    SF_SET 9, 16
    SF_GRID 10, SF_DIM, 4
    SF_SET 11, [sf_model_values]
    SF_SET 12, SF_HEADS
    SF_SET 13, 64
    SF_TENSOR 3
    SF_SET 14, [r12+3*8]
    SF_SET 15, [r12+11*8]
    SF_SET 16, [r10+4*8]
    SF_SET 17, [r9+4*8]
    SF_SET 18, [sf_workspace_rows+8*8]
    SF_SET 19, [sf_workspace_slots+8*8]
    SF_TENSOR 4
    SF_SET 20, [r12+4*8]
    SF_SET 21, [r12+12*8]
    SF_SET 22, [r10+4*8]
    SF_SET 23, [r9+4*8]
    SF_SET 24, [sf_workspace_rows+9*8]
    SF_SET 25, [sf_workspace_slots+9*8]
    SF_TENSOR 5
    SF_SET 26, [r12+5*8]
    SF_SET 27, [r12+13*8]
    SF_SET 28, [r10+4*8]
    SF_SET 29, [r9+4*8]
    SF_SET 30, [sf_workspace_rows+10*8]
    SF_SET 31, [sf_workspace_slots+10*8]
    ret

sf_make_value_residual:
    mov rdi, [sf_cur_value_residual]
    SF_SET 0, r15
    SF_SET 1, r15
    SF_TENSOR 7
    SF_SET 2, [r12+7*8]
    SF_SET 3, [r12+15*8]
    SF_SET 4, [r10+4*8]
    SF_SET 5, [r9+4*8]
    SF_SET 6, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+7*8], rax
    SF_TENSOR 10
    SF_SET 8, [r12+10*8]
    SF_SET 9, [r12+18*8]
    SF_SET 10, [r10+4*8]
    SF_SET 11, [r9+4*8]
    SF_SET 12, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+13*8], rax
    mov r8, [sf_cur_projection]
    SF_SET 14, [r8+2*8]
    SF_SET 15, [r8+3*8]
    SF_SET 16, [r8+30*8]
    SF_SET 17, [r8+31*8]
    SF_SET 18, [sf_workspace_rows+5*8]
    SF_SET 19, [sf_workspace_slots+5*8]
    SF_SET 20, SF_CONTEXT
    SF_SET 21, SF_HEADS
    SF_SET 22, 64
    SF_SET 23, 12
    SF_SET 24, [sf_model_values]
    mov rax, [sf_model_values]
    shl rax, 2
    mov [rdi+25*8], rax
    SF_SET 26, 256
    SF_GRID 27, [sf_model_values], 8
    SF_SET 28, 0x40400000
    ret

sf_make_rotary:
    mov rdi, [sf_cur_rotary]
    SF_SET 0, r15
    SF_SET 1, SF_CONTEXT
    SF_SET 2, SF_HEADS
    SF_SET 3, 64
    SF_SET 4, 32
    SF_SET 5, SF_CONTEXT
    SF_SET 6, 0x47c35000
    SF_SET 7, [sf_workspace_rows+8*8]
    SF_SET 8, [sf_workspace_slots+8*8]
    SF_SET 9, [sf_workspace_rows+9*8]
    SF_SET 10, [sf_workspace_slots+9*8]
    mov rax, SF_CONTEXT
    shl rax, 5
    mov [rdi+11*8], rax
    shl rax, 2
    mov [rdi+12*8], rax
    SF_SET 13, 64
    mov rax, SF_CONTEXT
    imul rax, SF_HEADS
    mov [rdi+14*8], rax
    SF_SET 15, 0x3c000000
    SF_SET 16, 0x3f99999a
    SF_SET 17, [sf_model_values]
    ret

sf_make_score:
    mov rdi, [sf_cur_score]
    SF_SET 0, r15
    SF_SET 1, r15
    SF_SET 2, [r12+8]
    SF_SET 3, SF_CONTEXT
    SF_SET 4, SF_HEADS
    SF_SET 5, 64
    SF_SET 6, [sf_workspace_rows+8*8]
    SF_SET 7, [sf_workspace_slots+8*8]
    SF_SET 8, [sf_workspace_rows+9*8]
    SF_SET 9, [sf_workspace_slots+9*8]
    SF_SET 10, [sf_workspace_rows+11*8]
    SF_SET 11, [sf_workspace_slots+11*8]
    mov r8, [sf_workspace_rows+11*8]
    imul r8, 10*8
    add r8, SF_ACTIVATION
    SF_SET 12, [r8+4*8]
    SF_SET 13, [r8+5*8]
    SF_SET 14, [sf_score_values]
    mov rax, [sf_score_values]
    shl rax, 1
    cmp qword [cfg_bf16_act], 0
    jne .score_bytes_ready
    shl rax, 1
.score_bytes_ready:
    mov [rdi+15*8], rax
    SF_SET 16, 0x3e000000
    SF_SET 17, 0xff800000
    SF_SET 18, 32
    SF_GRID 19, [sf_score_values], 5
    SF_SET 20, 1
    ret

sf_make_value:
    mov rdi, [sf_cur_value]
    SF_SET 0, r15
    SF_SET 1, SF_CONTEXT
    SF_SET 2, SF_HEADS
    SF_SET 3, 64
    SF_SET 4, [sf_score_values]
    mov r8, [sf_cur_score]
    mov rax, [r8+15*8]
    mov [rdi+5*8], rax
    SF_SET 6, [sf_workspace_rows+13*8]
    SF_SET 7, [sf_workspace_slots+13*8]
    mov r8, [sf_workspace_rows+13*8]
    imul r8, 10*8
    add r8, SF_ACTIVATION
    SF_SET 8, [r8+4*8]
    SF_SET 9, [r8+5*8]
    SF_SET 10, [sf_score_values]
    mov rax, [sf_score_values]
    shl rax, 2
    mov [rdi+11*8], rax
    SF_SET 12, [sf_workspace_rows+10*8]
    SF_SET 13, [sf_workspace_slots+10*8]
    SF_SET 14, [sf_workspace_rows+15*8]
    SF_SET 15, [sf_workspace_slots+15*8]
    mov r8, [sf_workspace_rows+15*8]
    imul r8, 10*8
    add r8, SF_ACTIVATION
    SF_SET 16, [r8+4*8]
    SF_SET 17, [r8+5*8]
    SF_SET 18, [sf_model_values]
    mov rax, [sf_model_values]
    shl rax, 2
    mov [rdi+19*8], rax
    mov rax, SF_CONTEXT
    imul rax, SF_HEADS
    mov [rdi+20*8], rax
    mov [rdi+23*8], rax
    SF_SET 21, SF_CONTEXT
    SF_SET 22, 32
    SF_SET 24, 256
    SF_GRID 25, [sf_model_values], 8
    SF_SET 26, 0
    SF_SET 27, 0x3f800000
    ret

sf_make_output:
    mov rdi, [sf_cur_output]
    SF_TENSOR 6
    SF_SET 0, r15
    SF_SET 1, r15
    SF_SET 2, [r12+6*8]
    SF_SET 3, [r12+14*8]
    SF_SET 4, [r10+4*8]
    SF_SET 5, [r9+4*8]
    SF_SET 6, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+7*8], rax
    SF_SET 8, [sf_workspace_rows+15*8]
    SF_SET 9, [sf_workspace_slots+15*8]
    SF_SET 10, [sf_workspace_rows+16*8]
    SF_SET 11, [sf_workspace_slots+16*8]
    SF_SET 12, [sf_saved_rows+r15*8]
    SF_SET 13, [sf_saved_slots+r15*8]
    SF_SET 14, [sf_workspace_rows+17*8]
    SF_SET 15, [sf_workspace_slots+17*8]
    SF_SET 16, SF_CONTEXT
    SF_SET 17, SF_DIM
    SF_SET 18, SF_DIM
    SF_SET 19, 16
    SF_GRID 20, SF_DIM, 4
    SF_SET 21, 256
    SF_GRID 22, [sf_model_values], 8
    SF_SET 23, [sf_model_values]
    ret

sf_make_mlp:
    mov rdi, [sf_cur_mlp]
    SF_SET 0, r15
    SF_SET 1, r15
    SF_SET 2, [sf_workspace_rows+17*8]
    SF_SET 3, [sf_workspace_slots+17*8]
    SF_SET 4, [sf_workspace_rows+18*8]
    SF_SET 5, [sf_workspace_slots+18*8]
    SF_SET 6, SF_CONTEXT
    SF_SET 7, SF_DIM
    SF_SET 8, [sf_model_values]
    mov rax, [sf_model_values]
    shl rax, 2
    mov [rdi+9*8], rax
    SF_SET 10, 0x3c000000
    SF_SET 11, 256
    SF_SET 12, SF_CONTEXT
    SF_TENSOR 8
    SF_SET 13, [r12+8*8]
    SF_SET 14, [r12+16*8]
    SF_SET 15, [r10+4*8]
    SF_SET 16, [r9+4*8]
    SF_SET 17, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+18*8], rax
    SF_SET 19, [sf_workspace_rows+19*8]
    SF_SET 20, [sf_workspace_slots+19*8]
    SF_SET 21, [sf_workspace_rows+20*8]
    SF_SET 22, [sf_workspace_slots+20*8]
    mov rax, SF_DIM
    shl rax, 2
    mov [rdi+23*8], rax
    SF_SET 24, [sf_mlp_values]
    mov rax, [sf_mlp_values]
    shl rax, 2
    mov [rdi+25*8], rax
    SF_SET 26, 16
    mov rax, SF_DIM
    add rax, 3
    shr rax, 2
    mov [rdi+27*8], rax
    SF_SET 28, 256
    SF_GRID 29, [sf_mlp_values], 8
    SF_TENSOR 9
    SF_SET 30, [r12+9*8]
    SF_SET 31, [r12+17*8]
    SF_SET 32, [r10+4*8]
    SF_SET 33, [r9+4*8]
    SF_SET 34, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+35*8], rax
    SF_SET 36, [sf_workspace_rows+21*8]
    SF_SET 37, [sf_workspace_slots+21*8]
    SF_SET 38, [sf_workspace_rows+22*8]
    SF_SET 39, [sf_workspace_slots+22*8]
    SF_SET 40, 16
    SF_GRID 41, SF_DIM, 4
    SF_SET 42, 256
    SF_GRID 43, [sf_model_values], 8
    ret


sf_make_forward:
    mov rdi, [sf_cur_forward]
    mov r8, [sf_cur_input]
    SF_SET 0, 1
    SF_SET 1, r15
    SF_SET 2, r15
    SF_SET 3, [r8]
    SF_SET 4, [r12+1*8]
    SF_SET 5, [r12+2*8]
    SF_SET 6, [r8+17*8]
    SF_SET 7, [r8+18*8]
    SF_SET 8, [r8+19*8]
    SF_SET 9, [r8+20*8]
    SF_SET 10, [r12+3*8]
    SF_SET 11, [r12+11*8]
    SF_SET 12, [r12+4*8]
    SF_SET 13, [r12+12*8]
    SF_SET 14, [r12+5*8]
    SF_SET 15, [r12+13*8]
    SF_SET 16, [r12+6*8]
    SF_SET 17, [r12+14*8]
    SF_SET 18, [r12+7*8]
    SF_SET 19, [r12+15*8]
    SF_SET 20, [r12+10*8]
    SF_SET 21, [r12+18*8]
    SF_SET 22, [r12+8*8]
    SF_SET 23, [r12+16*8]
    SF_SET 24, [r12+9*8]
    SF_SET 25, [r12+17*8]
    SF_SET 26, [sf_workspace_rows+22*8]
    SF_SET 27, [sf_workspace_slots+22*8]
    SF_SET 28, [r8+21*8]
    SF_SET 29, [r8+22*8]
    SF_SET 30, [r8+29*8]
    SF_SET 31, [r8+27*8]
    SF_SET 32, [r8+28*8]
    SF_SET 33, [sf_workspace_rows+8*8]
    SF_SET 34, [sf_workspace_slots+8*8]
    SF_SET 35, [sf_workspace_rows+9*8]
    SF_SET 36, [sf_workspace_slots+9*8]
    SF_SET 37, [sf_workspace_rows+10*8]
    SF_SET 38, [sf_workspace_slots+10*8]
    SF_SET 39, 16
    SF_GRID 40, SF_DIM, 4
    cmp qword [r12+2*8], 0
    je .without_value
    mov r8, [sf_cur_value_residual]
    SF_SET 41, [r8+18*8]
    SF_SET 42, [r8+19*8]
    SF_SET 43, [r8+21*8]
    SF_SET 44, [r8+22*8]
    SF_SET 45, [r8+23*8]
    SF_SET 46, [r8+26*8]
    SF_SET 47, [r8+27*8]
    SF_SET 48, [r8+28*8]
    jmp .value_done
.without_value:
    SF_SET 41, -1
    SF_SET 42, -1
    SF_SET 43, 0
    SF_SET 44, 0
    SF_SET 45, 0
    SF_SET 46, 0
    SF_SET 47, 0
    SF_SET 48, 0
.value_done:
    mov r8, [sf_cur_rotary]
    SF_SET 49, [r8+2*8]
    SF_SET 50, [r8+3*8]
    SF_SET 51, [r8+4*8]
    SF_SET 52, [r8+5*8]
    SF_SET 53, [r8+12*8]
    SF_SET 54, [r8+13*8]
    SF_SET 55, [r8+14*8]
    SF_SET 56, [r8+15*8]
    SF_SET 57, [r8+16*8]
    mov r8, [sf_cur_score]
    SF_SET 58, [r8+10*8]
    SF_SET 59, [r8+11*8]
    SF_SET 60, [r8+14*8]
    SF_SET 61, [r8+15*8]
    SF_SET 62, [r8+16*8]
    SF_SET 63, [r8+17*8]
    SF_SET 64, [r8+18*8]
    SF_SET 65, [r8+19*8]
    SF_SET 66, [r8+20*8]
    mov r8, [sf_cur_value]
    SF_SET 67, [r8+6*8]
    SF_SET 68, [r8+7*8]
    SF_SET 69, [r8+10*8]
    SF_SET 70, [r8+11*8]
    SF_SET 71, [r8+14*8]
    SF_SET 72, [r8+15*8]
    SF_SET 73, [r8+18*8]
    SF_SET 74, [r8+19*8]
    SF_SET 75, [r8+20*8]
    SF_SET 76, [r8+21*8]
    SF_SET 77, [r8+22*8]
    SF_SET 78, [r8+23*8]
    SF_SET 79, [r8+24*8]
    SF_SET 80, [r8+25*8]
    mov r8, [sf_cur_output]
    SF_SET 81, [r8+10*8]
    SF_SET 82, [r8+11*8]
    SF_SET 83, [r8+14*8]
    SF_SET 84, [r8+15*8]
    SF_SET 85, [r8+7*8]
    SF_SET 86, [r8+19*8]
    SF_SET 87, [r8+20*8]
    SF_SET 88, [r8+21*8]
    SF_SET 89, [r8+22*8]
    mov r8, [sf_cur_mlp]
    SF_SET 90, [r8+4*8]
    SF_SET 91, [r8+5*8]
    SF_SET 92, [r8+23*8]
    SF_SET 93, [r8+24*8]
    SF_SET 94, [r8+25*8]
    SF_SET 95, [r8+10*8]
    SF_SET 96, [r8+11*8]
    SF_SET 97, [r8+12*8]
    SF_SET 98, [r8+18*8]
    SF_SET 99, [r8+19*8]
    SF_SET 100, [r8+20*8]
    SF_SET 101, [r8+21*8]
    SF_SET 102, [r8+22*8]
    SF_SET 103, [r8+26*8]
    SF_SET 104, [r8+27*8]
    SF_SET 105, [r8+28*8]
    SF_SET 106, [r8+29*8]
    SF_SET 107, [r8+35*8]
    SF_SET 108, [r8+36*8]
    SF_SET 109, [r8+37*8]
    SF_SET 110, [r8+40*8]
    SF_SET 111, [r8+41*8]
    SF_SET 112, [r8+42*8]
    SF_SET 113, [r8+43*8]
    lea rax, [r15+1]
    cmp rax, SF_DEPTH
    jae .terminal
    imul r8, rax, 30*8
    add r8, sf_inputs
    SF_SET 114, 1
    SF_SET 115, [r8+1*8]
    SF_SET 116, [r8+3*8]
    SF_SET 117, [r8+7*8]
    SF_SET 118, [r8+10*8]
    SF_SET 119, [r8+15*8]
    SF_SET 120, [r8+16*8]
    SF_SET 121, [r8+17*8]
    SF_SET 122, [r8+18*8]
    SF_SET 123, [r8+19*8]
    SF_SET 124, [r8+20*8]
    SF_SET 125, [r8+25*8]
    SF_SET 126, [r8+26*8]
    SF_SET 127, [r8+27*8]
    SF_SET 128, [r8+28*8]
    SF_SET 129, [r8+29*8]
    jmp .successor_done
.terminal:
    SF_SET 114, 0
    SF_SET 115, -1
    SF_SET 116, -1
    SF_SET 117, -1
    SF_SET 118, -1
    SF_SET 119, -1
    SF_SET 120, -1
    SF_SET 121, -1
    SF_SET 122, -1
    SF_SET 123, -1
    SF_SET 124, -1
    SF_SET 125, 0
    SF_SET 126, 0
    SF_SET 127, 0
    SF_SET 128, 0
    SF_SET 129, 0
.successor_done:
    mov rax, [r12+2*8]
    shl rax, 2
    or rax, 0xfb
    mov [rdi+130*8], rax
    ret

sf_make_residency:
    mov rax, [sf_dim_squared]
    shl rax, 2
    mov rdx, [sf_mlp_values]
    shl rdx, 2
    cmp rax, rdx
    cmovb rax, rdx
    mov [sf_model_matrix_bytes], rax
    mov rax, [sf_dim_squared]
    shl rax, 4
    cmp rax, rdx
    cmovb rax, rdx
    mov [sf_mlp_matrix_bytes], rax
    mov rax, SF_HEADS
    imul rax, 12*4
    mov [sf_gate_bytes], rax
    mov rax, [sf_model_values]
    shl rax, 2
    mov [sf_hidden_bytes], rax
    imul rax, 3
    mov [sf_hidden_capacity], rax
    mov rax, [sf_model_matrix_bytes]
    shl rax, 2
    mov rdx, [sf_mlp_matrix_bytes]
    lea rax, [rax+rdx*2]
    add rax, [sf_gate_bytes]
    mov [sf_parameter_capacity], rax
    xor r15d, r15d
.loop:
    imul r8, r15, 131*8
    add r8, sf_forward
    imul rdi, r15, 29*8
    add rdi, sf_residency

    SF_SET 0, 1
    SF_SET 1, r15
    SF_SET 2, r15
    mov rax, r15
    and rax, 1
    mov [rdi+3*8], rax
    SF_SET 4, [r8+11*8]
    SF_SET 5, [r8+13*8]
    SF_SET 6, [r8+15*8]
    SF_SET 7, [r8+17*8]
    SF_SET 8, [r8+23*8]
    SF_SET 9, [r8+25*8]
    SF_SET 10, [r8+19*8]
    SF_SET 11, 0
    SF_SET 12, 1
    SF_SET 13, 2
    SF_SET 14, 3
    SF_SET 15, 4
    SF_SET 16, 5
    SF_SET 17, 6
    SF_SET 18, 0
    xor eax, eax
    test r15, r15
    jz .current_done
    lea rax, [r15-1]
    and rax, 1
    inc rax
.current_done:
    mov [rdi+19*8], rax
    mov rax, -1
    cmp qword [r8+114*8], 0
    je .successor_done
    mov rax, r15
    and rax, 1
    inc rax
.successor_done:
    mov [rdi+20*8], rax
    SF_SET 21, [sf_model_matrix_bytes]
    SF_SET 22, [sf_mlp_matrix_bytes]
    SF_SET 23, [sf_gate_bytes]
    SF_SET 24, [sf_hidden_bytes]
    mov rax, [sf_parameter_capacity]
    cmp qword [r8+5*8], 0
    jne .active_done
    sub rax, [sf_gate_bytes]
.active_done:
    mov [rdi+25*8], rax
    SF_SET 26, [sf_parameter_capacity]
    SF_SET 27, [sf_hidden_capacity]
    mov rax, [sf_parameter_capacity]
    add rax, [sf_hidden_capacity]
    mov [rdi+28*8], rax
    inc r15
    cmp r15, SF_DEPTH
    jb .loop
    ret

sf_make_backward:
    xor r14d, r14d
.loop:
    mov r15, SF_DEPTH
    dec r15
    sub r15, r14
    imul r12, r15, 21*8
    add r12, SF_LAYER
    imul r8, r15, 131*8
    add r8, sf_forward
    imul rdi, r14, 49*8
    add rdi, sf_backward

    SF_SET 0, 1
    SF_SET 1, r14
    SF_SET 2, r15
    SF_SET 3, r15
    SF_SET 4, [r12+2*8]
    xor eax, eax
    test r15, r15
    setnz al
    mov [rdi+5*8], rax
    SF_SET 6, [r12+3*8]
    SF_SET 13, [r12+11*8]
    mov rcx, [r12+3*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing0
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing0:
    mov [rdi+20*8], rax
    mov [rdi+27*8], rdx
    SF_SET 7, [r12+4*8]
    SF_SET 14, [r12+12*8]
    mov rcx, [r12+4*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing1
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing1:
    mov [rdi+21*8], rax
    mov [rdi+28*8], rdx
    SF_SET 8, [r12+5*8]
    SF_SET 15, [r12+13*8]
    mov rcx, [r12+5*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing2
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing2:
    mov [rdi+22*8], rax
    mov [rdi+29*8], rdx
    SF_SET 9, [r12+6*8]
    SF_SET 16, [r12+14*8]
    mov rcx, [r12+6*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing3
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing3:
    mov [rdi+23*8], rax
    mov [rdi+30*8], rdx
    SF_SET 10, [r12+7*8]
    SF_SET 17, [r12+15*8]
    mov rcx, [r12+7*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing4
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing4:
    mov [rdi+24*8], rax
    mov [rdi+31*8], rdx
    SF_SET 11, [r12+8*8]
    SF_SET 18, [r12+16*8]
    mov rcx, [r12+8*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing5
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing5:
    mov [rdi+25*8], rax
    mov [rdi+32*8], rdx
    SF_SET 12, [r12+9*8]
    SF_SET 19, [r12+17*8]
    mov rcx, [r12+9*8]
    mov rax, -1
    mov rdx, -1
    test rcx, rcx
    js .missing6
    imul rcx, 5*8
    add rcx, SF_DEVICE
    mov rax, [rcx+2*8]
    mov rdx, [rcx+1*8]
.missing6:
    mov [rdi+26*8], rax
    mov [rdi+33*8], rdx
    SF_SET 34, [r8+7*8]
    SF_SET 35, [r8+9*8]
    SF_SET 36, [r8+84*8]
    SF_SET 37, [r8+91*8]
    SF_SET 38, [r8+27*8]
    SF_SET 39, [r8+28*8]
    SF_SET 40, [r8+29*8]
    SF_SET 41, [r8+92*8]
    SF_SET 42, [r8+49*8]
    SF_SET 43, [r8+50*8]
    SF_SET 44, [r8+4*8]
    mov rax, r14
    and rax, 1
    mov [rdi+45*8], rax
    xor rax, 1
    mov [rdi+46*8], rax
    SF_SET 47, [r8+130*8]
    SF_SET 48, [r8+130*8]
    inc r14
    cmp r14, SF_DEPTH
    jb .loop
    ret

sf_make_layer_probe:
    xor r15d, r15d
.find_layer:
    imul r12, r15, 21*8
    add r12, SF_LAYER
    cmp qword [r12+2*8], 1
    je .found_layer
    inc r15
    cmp r15, SF_DEPTH
    jb .find_layer
    jmp schedule_fail
.found_layer:
    mov [sf_first_value_layer], r15
    lea rdi, [sf_layer_probe]
    SF_TENSOR 7

    SF_SET 0, r15
    SF_SET 1, r15
    SF_SET 2, [r12+1*8]
    SF_SET 3, [r12+7*8]
    SF_SET 4, [r12+15*8]
    SF_SET 5, [sf_saved_rows+r15*8]
    SF_SET 6, [sf_saved_slots+r15*8]
    mov rcx, [r12+7*8]
    imul rcx, 5*8
    add rcx, SF_DEVICE
    SF_SET 7, [rcx+2*8]
    SF_SET 8, [r10+4*8]
    SF_SET 9, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+10*8], rax
    SF_SET 11, [r9+1*8]
    SF_SET 12, [r9+6*8]
    SF_SET 13, [r9+7*8]
    SF_SET 14, 64
    SF_SET 15, [sf_stream_values]
    SF_SET 16, 32
    SF_GRID 17, [sf_stream_values], 5
    xor ecx, ecx
    mov r8, SF_STAGE
    mov rdx, [r12+7*8]
.find_stage:
    cmp rcx, SF_STAGE_COUNT
    jae schedule_fail
    cmp [r8], rdx
    je .found_stage
    add r8, 15*8
    inc rcx
    jmp .find_stage
.found_stage:
    mov [rdi+18*8], rcx
    ret

sf_make_value_stream:
    mov r15, [sf_first_value_layer]
    imul r12, r15, 21*8
    add r12, SF_LAYER
    lea rdi, [sf_value_stream]
    SF_TENSOR 10

    SF_SET 0, r15
    SF_SET 1, r15
    SF_SET 2, [r12+10*8]
    SF_SET 3, [r12+18*8]
    SF_SET 4, [r10+4*8]
    SF_SET 5, [r9+4*8]
    SF_SET 6, 0
    SF_SET 7, SF_DIM
    SF_SET 8, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+9*8], rax
    SF_SET 10, [sf_stream_values]
    mov rax, [sf_stream_values]
    shl rax, 2
    mov [rdi+11*8], rax
    SF_SET 12, [sf_workspace_rows+5*8]
    SF_SET 13, [sf_workspace_slots+5*8]
    SF_SET 14, [sf_layer_probe+7*8]
    SF_SET 15, [sf_layer_probe+7*8]
    SF_SET 16, 32
    SF_GRID 17, [sf_stream_values], 5
    SF_SET 18, 0
    SF_SET 19, [sf_layer_probe+5*8]
    SF_SET 20, [sf_layer_probe+6*8]
    SF_SET 21, 0
    SF_SET 22, [sf_stream_accum_values]
    mov rax, [sf_stream_accum_values]
    shl rax, 2
    mov [rdi+23*8], rax
    SF_SET 24, [sf_workspace_slots+5*8]
    SF_SET 25, 32
    SF_GRID 26, [sf_stream_accum_values], 5
    SF_SET 27, SF_CONTEXT
    SF_SET 28, SF_DIM
    SF_SET 29, [sf_workspace_rows+16*8]
    SF_SET 30, [sf_workspace_slots+16*8]
    SF_SET 31, [sf_workspace_rows+17*8]
    SF_SET 32, [sf_workspace_slots+17*8]
    SF_SET 33, [sf_workspace_slots+5*8]
    SF_SET 34, [sf_stream_accum_values]
    mov rax, [sf_stream_accum_values]
    shl rax, 2
    mov [rdi+35*8], rax
    SF_SET 36, 32
    SF_GRID 37, [sf_stream_accum_values], 5
    SF_SET 38, SF_CONTEXT
    SF_SET 39, SF_DIM
    SF_SET 40, [sf_workspace_rows+17*8]
    SF_SET 41, [sf_workspace_slots+17*8]
    SF_SET 42, [sf_workspace_rows+18*8]
    SF_SET 43, [sf_workspace_slots+18*8]
    SF_SET 44, [sf_model_values]
    mov rax, [sf_model_values]
    shl rax, 2
    mov [rdi+45*8], rax
    SF_SET 46, 256
    SF_SET 47, SF_CONTEXT
    SF_SET 48, SF_CONTEXT
    SF_SET 49, SF_DIM
    SF_SET 50, 0x3c000000
    SF_TENSOR 8
    SF_SET 51, [r12+8*8]
    SF_SET 52, [r12+16*8]
    SF_SET 53, [r10+4*8]
    SF_SET 54, [r9+4*8]
    SF_SET 55, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+56*8], rax
    SF_SET 57, [sf_workspace_rows+18*8]
    SF_SET 58, [sf_workspace_slots+18*8]
    SF_SET 59, [sf_workspace_rows+19*8]
    SF_SET 60, [sf_workspace_slots+19*8]
    SF_SET 61, [sf_workspace_rows+20*8]
    SF_SET 62, [sf_workspace_slots+20*8]
    SF_SET 63, SF_CONTEXT
    SF_SET 64, SF_DIM
    mov rax, SF_DIM
    shl rax, 2
    mov [rdi+65*8], rax
    SF_SET 66, 16
    mov rax, SF_DIM
    add rax, 3
    shr rax, 2
    mov [rdi+67*8], rax
    SF_SET 68, 256
    SF_GRID 69, [sf_mlp_values], 8
    SF_TENSOR 9
    SF_SET 70, [r12+9*8]
    SF_SET 71, [r12+17*8]
    SF_SET 72, [r10+4*8]
    SF_SET 73, [r9+4*8]
    SF_SET 74, [r9+5*8]
    mov rax, [r9+5*8]
    shl rax, 2
    mov [rdi+75*8], rax
    SF_SET 76, [sf_workspace_rows+20*8]
    SF_SET 77, [sf_workspace_slots+20*8]
    SF_SET 78, [sf_workspace_rows+21*8]
    SF_SET 79, [sf_workspace_slots+21*8]
    SF_SET 80, [sf_workspace_rows+17*8]
    SF_SET 81, [sf_workspace_slots+17*8]
    SF_SET 82, [sf_workspace_rows+22*8]
    SF_SET 83, [sf_workspace_slots+22*8]
    SF_SET 84, SF_CONTEXT
    mov rax, SF_DIM
    shl rax, 2
    mov [rdi+85*8], rax
    SF_SET 86, SF_DIM
    SF_SET 87, 16
    SF_GRID 88, SF_DIM, 4
    SF_SET 89, 256
    SF_GRID 90, [sf_model_values], 8
    SF_SET 91, [sf_model_values]
    ret

forward_emit:
    push rbp
    mov rbp, rsp

    SF_EMIT sf_suffix_layer_probe, sf_layer_probe, 19*8
    SF_EMIT sf_suffix_value_embed_stream, sf_value_stream, 92*8
    SF_EMIT sf_suffix_interlayer_probe, sf_inputs+2*30*8, 30*8
    SF_EMIT sf_suffix_block_transition, sf_inputs+3*30*8, 30*8
    SF_EMIT sf_suffix_attention_projection, sf_projections+2*32*8, 32*8
    SF_EMIT sf_suffix_rotary_qk, sf_rotaries+2*18*8, 18*8
    SF_EMIT sf_suffix_attention_score, sf_scores+2*21*8, 21*8
    SF_EMIT sf_suffix_attention_value, sf_values+2*28*8, 28*8
    SF_EMIT sf_suffix_attention_output, sf_outputs+2*24*8, 24*8
    SF_EMIT sf_suffix_block_mlp, sf_mlps+2*44*8, 44*8
    SF_EMIT sf_suffix_layer3_attention_projection, sf_projections+3*32*8, 32*8
    SF_EMIT sf_suffix_layer3_rotary_qk, sf_rotaries+3*18*8, 18*8
    SF_EMIT sf_suffix_layer3_attention_score, sf_scores+3*21*8, 21*8
    SF_EMIT sf_suffix_layer3_attention_value, sf_values+3*28*8, 28*8
    SF_EMIT sf_suffix_layer3_attention_output, sf_outputs+3*24*8, 24*8
    SF_EMIT sf_suffix_layer3_block_mlp, sf_mlps+3*44*8, 44*8
    SF_EMIT sf_suffix_layer3_value_residual, sf_value_residuals+3*29*8, 29*8
    SF_EMIT sf_suffix_layer_forward_probe_plan, sf_forward_probe, 262*8
    lea rdi, [sf_suffix_layer_forward_plan]
    lea rsi, [sf_forward]
    mov rdx, SF_DEPTH
    imul rdx, 131*8
    call SF_WRITE
    lea rdi, [sf_suffix_forward_residency_plan]
    lea rsi, [sf_residency]
    mov rdx, SF_DEPTH
    imul rdx, 29*8
    call SF_WRITE
    lea rdi, [sf_suffix_backward_plan]
    lea rsi, [sf_backward]
    mov rdx, SF_DEPTH
    imul rdx, 49*8
    call SF_WRITE
    pop rbp
    ret

section .rodata
sf_suffix_layer_probe db "_layer_probe_i64.bin", 0
sf_suffix_value_embed_stream db "_value_embed_stream_i64.bin", 0
sf_suffix_interlayer_probe db "_interlayer_probe_i64.bin", 0
sf_suffix_block_transition db "_block_transition_i64.bin", 0
sf_suffix_attention_projection db "_attention_projection_i64.bin", 0
sf_suffix_rotary_qk db "_rotary_qk_i64.bin", 0
sf_suffix_attention_score db "_attention_score_i64.bin", 0
sf_suffix_attention_value db "_attention_value_i64.bin", 0
sf_suffix_attention_output db "_attention_output_i64.bin", 0
sf_suffix_block_mlp db "_block_mlp_i64.bin", 0
sf_suffix_layer3_attention_projection db "_layer3_attention_projection_i64.bin", 0
sf_suffix_layer3_rotary_qk db "_layer3_rotary_qk_i64.bin", 0
sf_suffix_layer3_attention_score db "_layer3_attention_score_i64.bin", 0
sf_suffix_layer3_attention_value db "_layer3_attention_value_i64.bin", 0
sf_suffix_layer3_attention_output db "_layer3_attention_output_i64.bin", 0
sf_suffix_layer3_block_mlp db "_layer3_block_mlp_i64.bin", 0
sf_suffix_layer3_value_residual db "_layer3_value_residual_i64.bin", 0
sf_suffix_layer_forward_probe_plan db "_layer_forward_probe_plan_i64.bin", 0
sf_suffix_layer_forward_plan db "_layer_forward_plan_i64.bin", 0
sf_suffix_forward_residency_plan db "_forward_residency_plan_i64.bin", 0
sf_suffix_backward_plan db "_backward_plan_i64.bin", 0

section .text
