; Integer optimizer and token-window plans for one native GPU process.
section .bss
    alignb 8
muon_matrix_plan resq SCHEDULE_MAX_FRONTIER * 15
muon_matrix_plan_count resq 1
muon_gate_plan resq SCHEDULE_MAX_DEPTH * 15
muon_gate_plan_count resq 1
gradient_reduction_plan resq SCHEDULE_MAX_FRONTIER * 11
gradient_reduction_plan_count resq 1
gradient_contribution_plan resq SCHEDULE_MAX_GRAD_ACCUM * 8
gradient_contribution_plan_count resq 1
gradient_contribution_materialization resq SCHEDULE_MAX_FRONTIER * SCHEDULE_MAX_GRAD_ACCUM * 14
gradient_contribution_materialization_count resq 1
data_split_plan resq 2 * 13
data_split_plan_count resq 1
microbatch_plan resq (SCHEDULE_MAX_GRAD_ACCUM + 2) * 12
microbatch_plan_count resq 1
adamw_plan resq SCHEDULE_MAX_TOPOLOGY * 13
adamw_plan_count resq 1
adamw_gradient_reduction_plan resq SCHEDULE_MAX_TOPOLOGY * 11
adamw_gradient_reduction_plan_count resq 1
adamw_gradient_coverage resq SCHEDULE_MAX_TOPOLOGY * 13
adamw_gradient_coverage_count resq 1
adamw_chunk_plan resq SCHEDULE_MAX_TOPOLOGY * 13
adamw_chunk_plan_count resq 1
adamw_chunk_coverage resq SCHEDULE_MAX_TOPOLOGY * 15
adamw_chunk_coverage_count resq 1
adamw_kind_coverage resq 8 * 13
adamw_kind_coverage_count resq 1
optimizer_packed_values resq 1
optimizer_source_bytes resq 1

%macro OPT_SET 3
    mov rax, %3
    mov [%1 + %2*8], rax
%endmacro

section .text
schedule_optimizer_generate:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call optimizer_muon
    call optimizer_reduction
    call optimizer_windows
    call optimizer_adamw
    call optimizer_kinds
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

optimizer_muon:
    xor r12d, r12d
    mov qword [muon_gate_plan_count], 0
.row:
    cmp r12, [frontier_parameter_stream_count]
    jae .done
    imul r13, r12, 11*8
    add r13, frontier_parameter_stream
    mov r14, [r13 + 4*8]
    imul r14, 8*8
    add r14, topology_rows
    imul rbx, r12, 15*8
    add rbx, muon_matrix_plan
    OPT_SET rbx, 0, r12
    OPT_SET rbx, 1, [r13 + 2*8]
    OPT_SET rbx, 2, [r13 + 4*8]
    OPT_SET rbx, 3, [r13 + 1*8]
    OPT_SET rbx, 4, [r13 + 8*8]
    OPT_SET rbx, 5, [r13 + 7*8]
    mov r15, [topology_rows_count]
    add r15, [r13 + 4*8]
    imul r15, 10*8
    add r15, optimizer_state_index
    mov rax, [r15 + 3*8]
    shl rax, 2
    mov [rbx + 6*8], rax
    mov r15, [topology_rows_count]
    shl r15, 1
    add r15, [r13 + 4*8]
    imul r15, 10*8
    add r15, optimizer_state_index
    mov rax, [r15 + 3*8]
    shl rax, 2
    mov [rbx + 7*8], rax
    OPT_SET rbx, 8, [r14 + 5*8]
    OPT_SET rbx, 9, [r15 + 4*8]
    OPT_SET rbx, 10, [r14 + 6*8]
    OPT_SET rbx, 11, [r14 + 7*8]
    OPT_SET rbx, 12, [r14 + 3*8]
    mov rax, [r14 + 6*8]
    cmp rax, [r14 + 7*8]
    seta al
    movzx eax, al
    mov [rbx + 13*8], rax
    mov rax, [r14 + 6*8]
    cmp rax, [r14 + 7*8]
    setae al
    movzx eax, al
    mov [rbx + 14*8], rax
    cmp qword [r14 + 1*8], KIND_ATTN_VE_GATE
    jne .next
    mov rax, [muon_gate_plan_count]
    imul rdi, rax, 15*8
    add rdi, muon_gate_plan
    mov rdx, rdi
    mov rsi, rbx
    mov ecx, 15
    rep movsq
    mov [rdx], rax
    inc qword [muon_gate_plan_count]
.next:
    inc r12
    jmp .row
.done:
    mov [muon_matrix_plan_count], r12
    ret

optimizer_reduction:
    xor r12d, r12d
    xor r14d, r14d
.span:
    cmp r12, [frontier_parameter_stream_count]
    jae .span_done
    imul r13, r12, 11*8
    add r13, frontier_parameter_stream
    mov rax, [r13 + 7*8]
    add rax, [r13 + 10*8]
    cmp r14, rax
    cmovb r14, rax
    inc r12
    jmp .span
.span_done:
    mov [optimizer_source_bytes], r14
    mov rax, [cfg_grad_accum]
    mov [gradient_contribution_plan_count], rax
    xor r12d, r12d
.contribution:
    imul rbx, r12, 8*8
    add rbx, gradient_contribution_plan
    OPT_SET rbx, 0, r12
    OPT_SET rbx, 1, r12
    mov qword [rbx + 3*8], 1
    OPT_SET rbx, 4, r12
    mov rax, [optimizer_source_bytes]
    imul rax, r12
    mov [rbx + 5*8], rax
    mov qword [rbx + 6*8], 0x3f800000
    OPT_SET rbx, 7, [cfg_grad_accum]
    inc r12
    cmp r12, [cfg_grad_accum]
    jb .contribution
    xor r12d, r12d
.row:
    cmp r12, [frontier_parameter_stream_count]
    jae .done
    imul r13, r12, 11*8
    add r13, frontier_parameter_stream
    imul rbx, r12, 11*8
    add rbx, gradient_reduction_plan
    OPT_SET rbx, 0, r12
    OPT_SET rbx, 1, [r13 + 1*8]
    OPT_SET rbx, 2, [r13 + 2*8]
    OPT_SET rbx, 3, [r13 + 3*8]
    OPT_SET rbx, 4, [r13 + 7*8]
    OPT_SET rbx, 5, [r13 + 9*8]
    OPT_SET rbx, 6, [r13 + 10*8]
    OPT_SET rbx, 7, [cfg_grad_accum]
    mov qword [rbx + 8*8], 1
    OPT_SET rbx, 9, [cfg_grad_accum]
    OPT_SET rbx, 10, [cfg_grad_accum]
    mov rbp, r12
    imul rbp, [cfg_grad_accum]
    imul rbp, 14*8
    add rbp, gradient_contribution_materialization
    mov rax, r12
    imul rax, [cfg_grad_accum]
    mov [rbp], rax
    OPT_SET rbp, 1, r12
    mov qword [rbp + 5*8], 1
    OPT_SET rbp, 6, [r13 + 7*8]
    OPT_SET rbp, 8, [r13 + 9*8]
    OPT_SET rbp, 9, [r13 + 10*8]
    OPT_SET rbp, 10, [r13 + 9*8]
    OPT_SET rbp, 11, [r13 + 10*8]
    mov qword [rbp + 12*8], 1
    ; Representatives are the first matrix of each shape, in stream order.
    imul r14, r12, 15*8
    add r14, muon_matrix_plan
    xor r15d, r15d
.shape:
    cmp r15, r12
    jae .representative
    imul rdx, r15, 15*8
    add rdx, muon_matrix_plan
    mov rax, [rdx + 10*8]
    cmp rax, [r14 + 10*8]
    jne .shape_next
    mov rax, [rdx + 11*8]
    cmp rax, [r14 + 11*8]
    je .next
.shape_next:
    inc r15
    jmp .shape
.representative:
    mov qword [rbp + 13*8], 1
.next:
    mov r15d, 1
.expand:
    cmp r15, [cfg_grad_accum]
    jae .expanded
    imul rbx, r15, 14*8
    add rbx, rbp
    mov rdi, rbx
    mov rsi, rbp
    mov ecx, 14
    rep movsq
    add [rbx], r15
    mov [rbx + 2*8], r15
    mov [rbx + 3*8], r15
    mov rax, [optimizer_source_bytes]
    imul rax, r15
    mov [rbx + 7*8], rax
    inc r15
    jmp .expand
.expanded:
    inc r12
    jmp .row
.done:
    mov [gradient_reduction_plan_count], r12
    imul r12, [cfg_grad_accum]
    mov [gradient_contribution_materialization_count], r12
    ret

optimizer_windows:
    mov qword [data_split_plan_count], 2
    mov rax, [cfg_grad_accum]
    add rax, 2
    mov [microbatch_plan_count], rax
    mov r12, [cfg_rows]
    mov r13, [schedule_i64 + SCHEDULE_I64_TOTAL_TOKENS*8]
    lea r14, [data_split_plan]
    lea rax, [r13 + 1]
    mov [r14 + 2*8], rax
    mov [r14 + 3*8], r13
    mov rax, r13
    xor edx, edx
    div qword [cfg_context]
    mov [r14 + 4*8], rax
    mov [r14 + 5*8], r12
    mov [r14 + 6*8], r12
    OPT_SET r14, 7, [schedule_i64 + SCHEDULE_I64_TOTAL_BATCH_SIZE*8]
    OPT_SET r14, 8, [cfg_iterations]
    OPT_SET r14, 9, [cfg_context]
    OPT_SET r14, 10, [cfg_batch]
    mov qword [r14 + 11*8], 1
    OPT_SET r14, 12, [cfg_grad_accum]
    add r14, 13*8
    mov qword [r14], 1
    lea rax, [r13 + 1]
    mov [r14 + 1*8], rax
    lea rax, [r12*2 + 1]
    mov [r14 + 2*8], rax
    lea rax, [r12*2]
    mov [r14 + 3*8], rax
    mov rax, [cfg_batch]
    shl rax, 1
    mov [r14 + 4*8], rax
    mov [r14 + 5*8], r12
    mov [r14 + 6*8], r12
    mov [r14 + 7*8], r12
    mov qword [r14 + 8*8], 2
    OPT_SET r14, 9, [cfg_context]
    OPT_SET r14, 10, [cfg_batch]
    mov qword [r14 + 11*8], 1
    mov qword [r14 + 12*8], 1
    lea r14, [microbatch_plan]
    xor r15d, r15d
.micro:
    mov [r14 + 1*8], r15
    mov [r14 + 7*8], r12
    OPT_SET r14, 9, [cfg_batch]
    OPT_SET r14, 10, [cfg_context]
    OPT_SET r14, 11, [cfg_batch]
    mov rax, r15
    cmp r15, [cfg_grad_accum]
    jae .validation
    mov [r14 + 2*8], r15
    mov rax, r15
    imul rax, [cfg_batch]
    mov [r14 + 8*8], rax
    mov rax, r15
    imul rax, r12
    mov [r14 + 4*8], rax
    jmp .offset
.validation:
    mov qword [r14], 1
    sub rax, [cfg_grad_accum]
    mov rdx, rax
    imul rdx, [cfg_batch]
    mov [r14 + 8*8], rdx
    imul rax, r12
    mov [r14 + 4*8], rax
    add rax, r13
    inc rax
.offset:
    mov [r14 + 5*8], rax
    inc rax
    mov [r14 + 6*8], rax
    add r14, 12*8
    inc r15
    cmp r15, [microbatch_plan_count]
    jb .micro
    ret

optimizer_adamw:
    xor r12d, r12d
    xor r15d, r15d
.topology:
    cmp r12, [topology_rows_count]
    jae .done
    imul r14, r12, 8*8
    add r14, topology_rows
    cmp qword [r14 + 3*8], 6
    jae .next
    imul rbx, r15, 13*8
    add rbx, adamw_plan
    OPT_SET rbx, 0, r15
    OPT_SET rbx, 1, r12
    OPT_SET rbx, 2, [r14]
    OPT_SET rbx, 3, [r14 + 1*8]
    OPT_SET rbx, 4, [r14 + 2*8]
    mov rax, [r14 + 4*8]
    shl rax, 2
    mov [rbx + 5*8], rax
    mov [rbx + 6*8], rax
    mov rax, [topology_rows_count]
    add rax, r12
    imul rax, 10*8
    mov rax, [optimizer_state_index + rax + 3*8]
    shl rax, 2
    mov [rbx + 7*8], rax
    mov rax, [topology_rows_count]
    shl rax, 1
    add rax, r12
    imul rax, 10*8
    mov rax, [optimizer_state_index + rax + 3*8]
    shl rax, 2
    mov [rbx + 8*8], rax
    OPT_SET rbx, 9, [r14 + 5*8]
    OPT_SET rbx, 10, [r14 + 6*8]
    OPT_SET rbx, 11, [r14 + 7*8]
    OPT_SET rbx, 12, [r14 + 3*8]
    call optimizer_adamw_row
    inc r15
.next:
    inc r12
    jmp .topology
.done:
    mov [adamw_plan_count], r15
    mov [adamw_gradient_reduction_plan_count], r15
    mov [adamw_gradient_coverage_count], r15
    mov [adamw_chunk_plan_count], r15
    mov [adamw_chunk_coverage_count], r15
    ret

optimizer_adamw_row:
    imul r13, r15, 11*8
    add r13, adamw_gradient_reduction_plan
    OPT_SET r13, 0, r15
    OPT_SET r13, 1, r15
    OPT_SET r13, 2, r12
    OPT_SET r13, 3, [rbx + 3*8]
    OPT_SET r13, 4, [rbx + 6*8]
    OPT_SET r13, 5, [rbx + 9*8]
    mov rax, [rbx + 9*8]
    shl rax, 2
    mov [r13 + 6*8], rax
    OPT_SET r13, 7, [cfg_grad_accum]
    mov qword [r13 + 8*8], 1
    OPT_SET r13, 9, [cfg_grad_accum]
    OPT_SET r13, 10, [cfg_grad_accum]
    imul r13, r15, 13*8
    add r13, adamw_gradient_coverage
    OPT_SET r13, 0, r15
    OPT_SET r13, 1, r12
    OPT_SET r13, 2, [rbx + 3*8]
    OPT_SET r13, 3, [rbx + 4*8]
    OPT_SET r13, 4, [rbx + 9*8]
    mov qword [r13 + 9*8], -1
    mov qword [r13 + 10*8], -1
    mov rax, [rbx + 3*8]
    cmp rax, KIND_WTE
    je .wte
    cmp rax, KIND_LM_HEAD
    je .head
    cmp rax, KIND_VALUE_EMBED
    je .ve
    cmp rax, KIND_RESID_LAMBDAS
    je .resid
    cmp rax, KIND_X0_LAMBDAS
    je .x0
    OPT_SET r13, 6, [rbx + 9*8]
    jmp .coverage_done
.wte:
    mov qword [r13 + 8*8], 2
    mov qword [r13 + 9*8], 1
    jmp .dense
.head:
    mov qword [r13 + 8*8], 4
    mov qword [r13 + 9*8], 3
    jmp .dense
.ve:
    mov qword [r13 + 8*8], 3
    mov qword [r13 + 9*8], 2
    OPT_SET r13, 10, [rbx + 4*8]
    jmp .dense_count
.dense:
    mov qword [r13 + 10*8], 0
.dense_count:
    OPT_SET r13, 5, [rbx + 9*8]
    OPT_SET r13, 12, [rbx + 9*8]
    jmp .coverage_done
.resid:
    mov qword [r13 + 10*8], 0
    jmp .scalar
.x0:
    mov qword [r13 + 10*8], 1
.scalar:
    mov rax, [rbx + 9*8]
    dec rax
    mov [r13 + 5*8], rax
    mov [r13 + 12*8], rax
    mov qword [r13 + 6*8], 1
    mov qword [r13 + 8*8], 1
    mov qword [r13 + 9*8], 0
    mov qword [r13 + 11*8], 1
.coverage_done:
    ; Byte vocab tables fit in one AdamW chunk under the supported width cap.
    imul rbp, r15, 13*8
    add rbp, adamw_chunk_plan
    OPT_SET rbp, 0, r15
    OPT_SET rbp, 1, r15
    OPT_SET rbp, 2, r12
    OPT_SET rbp, 3, [rbx + 3*8]
    OPT_SET rbp, 4, [rbx + 4*8]
    OPT_SET rbp, 6, [rbx + 9*8]
    OPT_SET rbp, 7, [rbx + 5*8]
    OPT_SET rbp, 8, [rbx + 6*8]
    OPT_SET rbp, 9, [rbx + 7*8]
    OPT_SET rbp, 10, [rbx + 8*8]
    OPT_SET rbp, 11, [optimizer_packed_values]
    OPT_SET rbp, 12, [rbx + 12*8]
    mov rax, [rbx + 9*8]
    add [optimizer_packed_values], rax
    imul rdx, r15, 15*8
    add rdx, adamw_chunk_coverage
    OPT_SET rdx, 0, r15
    OPT_SET rdx, 1, r15
    OPT_SET rdx, 2, r12
    OPT_SET rdx, 3, [rbx + 3*8]
    OPT_SET rdx, 4, [rbx + 4*8]
    OPT_SET rdx, 6, [rbx + 9*8]
    OPT_SET rdx, 7, [r13 + 5*8]
    OPT_SET rdx, 8, [r13 + 6*8]
    OPT_SET rdx, 9, [r13 + 7*8]
    OPT_SET rdx, 10, [r13 + 8*8]
    OPT_SET rdx, 11, [r13 + 9*8]
    OPT_SET rdx, 12, [r13 + 10*8]
    OPT_SET rdx, 14, [r13 + 5*8]
    ret

optimizer_kinds:
    xor r12d, r12d
    mov qword [adamw_kind_coverage_count], 0
.kind:
    cmp r12, 15
    jae .done
    mov rax, [adamw_kind_coverage_count]
    imul rbx, rax, 13*8
    add rbx, adamw_kind_coverage
    xor r13d, r13d
.row:
    cmp r13, [adamw_plan_count]
    jae .kind_done
    imul r14, r13, 13*8
    add r14, adamw_gradient_coverage
    cmp [r14 + 2*8], r12
    jne .next
    mov [rbx], r12
    inc qword [rbx + 1*8]
    inc qword [rbx + 9*8]
    mov ecx, 4
.sums:
    mov rax, [r14 + rcx*8]
    add [rbx + rcx*8 - 2*8], rax
    inc rcx
    cmp rcx, 8
    jb .sums
    mov ecx, 5
.nonzero:
    cmp qword [r14 + rcx*8], 0
    je .nonzero_next
    inc qword [rbx + rcx*8 + 1*8]
    inc qword [rbx + rcx*8 + 5*8]
.nonzero_next:
    inc rcx
    cmp rcx, 8
    jb .nonzero
.next:
    inc r13
    jmp .row
.kind_done:
    cmp qword [rbx + 1*8], 0
    je .kind_next
    inc qword [adamw_kind_coverage_count]
.kind_next:
    inc r12
    jmp .kind
.done:
    ret

section .rodata
%macro OPT_FILE 2
    opt_name_ %+ %1 db "_", %str(%1), "_i64.bin", 0
%endmacro
OPT_FILE muon_matrix_plan, 15
OPT_FILE muon_gate_plan, 15
OPT_FILE gradient_reduction_plan, 11
OPT_FILE gradient_contribution_plan, 8
OPT_FILE gradient_contribution_materialization, 14
OPT_FILE data_split_plan, 13
OPT_FILE microbatch_plan, 12
OPT_FILE adamw_plan, 13
OPT_FILE adamw_gradient_reduction_plan, 11
OPT_FILE adamw_gradient_coverage, 13
OPT_FILE adamw_chunk_plan, 13
OPT_FILE adamw_chunk_coverage, 15
OPT_FILE adamw_kind_coverage, 13
    opt_scale_name db "_gradient_contribution_scales_f32.bin", 0
    opt_scale times SCHEDULE_MAX_GRAD_ACCUM dd 0x3f800000
    align 8
optimizer_output_list:
%macro OPT_DESC 2
    dq opt_name_ %+ %1, %1, %1 %+ _count, %2*8
%endmacro
OPT_DESC muon_matrix_plan, 15
OPT_DESC muon_gate_plan, 15
OPT_DESC gradient_reduction_plan, 11
OPT_DESC gradient_contribution_plan, 8
OPT_DESC gradient_contribution_materialization, 14
OPT_DESC data_split_plan, 13
OPT_DESC microbatch_plan, 12
OPT_DESC adamw_plan, 13
OPT_DESC adamw_gradient_reduction_plan, 11
OPT_DESC adamw_gradient_coverage, 13
OPT_DESC adamw_chunk_plan, 13
OPT_DESC adamw_chunk_coverage, 15
OPT_DESC adamw_kind_coverage, 13
    dq 0
section .text
optimizer_emit:
    push r12
    lea r12, [optimizer_output_list]
.file:
    mov rdi, [r12]
    test rdi, rdi
    jz .scale
    mov rsi, [r12 + 8]
    mov rax, [r12 + 16]
    mov rdx, [rax]
    imul rdx, [r12 + 24]
    call emit_file
    add r12, 32
    jmp .file
.scale:
    lea rdi, [opt_scale_name]
    lea rsi, [opt_scale]
    mov rdx, [cfg_grad_accum]
    shl rdx, 2
    call emit_file
    pop r12
    ret
