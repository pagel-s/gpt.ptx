; Native model/schedule float assets. Included by tools/schedule.asm.
; All recipe constants are shared across geometries; no profile arrays.
; SSE rounds explicit NumPy float32 intermediates. x87 supplies transcendental
; functions without libm; libm implementations can differ by one float32 ULP.
; Public entries preserve SysV nonvolatile registers and leave the x87 stack empty.
%include "schedule_schema.inc"

section .rodata
sf_one dd 1.0
sf_quarter dd 0.25
sf_theta dd 100000.0
sf_phase dd 0.17
sf_head_sin_scale dd 0.0025
sf_head_channel_scale dd 0.00075
sf_gate_scale dd 0.001
sf_eight dd 8.0
sf_six dd 6.0
sf_ten dd 10.0
sf_four dd 4.0
sf_twelve dd 12.0
sf_beta_table dd 0.8,0.96,0.995,0.95
sf_beta1 dd 0.8,0.8,0.8,0.8,0.96,0.8
sf_beta2 dd 0.96,0.995,0.995,0.95,0.95,0.95
sf_adamw_decay dd 0.01,0.001,0.01,0.05,0.0,0.0
sf_beta1_corr db 0,0,0,0,1,0
sf_beta2_corr db 1,2,2,3,3,3
align 8
sf_d_one dq 1.0
sf_d_two dq 2.0
sf_d_half dq 0.5
sf_d_ratio dq 2.0
sf_d_ref_batch dq 524288.0
; Reference d12 geometry: 12*(12*768^2)+6*(6*12)+32768*768 scaling parameters.
sf_d_reference_target dq 220201824.0
sf_d_weight_decay dq 0.28
sf_d_core_threshold dq 0.256525
sf_d_768 dq 768.0
sf_d_400 dq 400.0
sf_d_twelve dq 12.0
sf_d_32 dq 32.0
sf_d_pi dq 3.1415926535897932384626433832795
sf_d_final_lr dq 0.05
sf_d_early_momentum dq 0.85
sf_d_momentum dq 0.97
sf_d_final_momentum dq 0.90
sf_d_matrix_lr dq 0.02
sf_d_head_lr dq 0.008
sf_d_embed_lr dq 0.3
sf_d_scalar_lr dq 0.5
sf_d_scalar_scale dq 0.01
sf_d_smear_lr dq 0.2
sf_d_resid_base dq 1.15
sf_d_resid_range dq 0.10
sf_d_x0_base dq 0.20
sf_d_x0_range dq 0.15
sf_d_stream_base dq 0.01
sf_epsilon dd 1.0e-10
sf_muon_beta2 dd 0.9
sf_mxcsr dd 0x1f80
sf_f64_suffix db "_schedule_f64.bin",0
sf_optimizer_suffix db "_optimizer_schedule_f32.bin",0
sf_frontier_suffix db "_frontier_parameter_source_f32.bin",0
sf_q_suffix db "_attention_q_weight_seed_f32.bin",0
sf_k_suffix db "_attention_k_weight_seed_f32.bin",0
sf_v_suffix db "_attention_v_weight_seed_f32.bin",0
sf_out_suffix db "_attention_output_weight_seed_f32.bin",0
sf_fc_suffix db "_mlp_fc_weight_seed_f32.bin",0
sf_proj_suffix db "_mlp_proj_weight_seed_f32.bin",0
sf_gate_suffix db "_layer3_value_gate_seed_f32.bin",0
sf_head_suffix db "_lm_head_seed_f32.bin",0
sf_resid_suffix db "_resid_lambda_seed_f32.bin",0
sf_x0_suffix db "_x0_lambda_seed_f32.bin",0
sf_activation_suffix db "_rmsnorm_activation_seed_f32.bin",0
sf_attention_suffix db "_rmsnorm_attention_seed_f32.bin",0
sf_residual_suffix db "_rmsnorm_residual_seed_f32.bin",0
sf_hidden_suffix db "_interlayer_x0_seed_f32.bin",0
sf_stream_suffix db "_layer3_value_stream_seed_f32.bin",0
sf_cos_suffix db "_rotary_cos_seed_f32.bin",0
sf_sin_suffix db "_rotary_sin_seed_f32.bin",0
sf_seed_param_suffix db "_adamw_seed_param_f32.bin",0
sf_seed_grad_suffix db "_adamw_seed_grad_f32.bin",0
sf_seed_zero_suffix db "_adamw_seed_zero_f32.bin",0

section .bss
alignb 8
resid_lambda_seed resd SCHEDULE_MAX_DEPTH
x0_lambda_seed resd SCHEDULE_MAX_DEPTH
sf_adamw_base resq 6
sf_muon_base resq 4
sf_multiplier resq 1
sf_momentum resd 1
sf_decay resd 1
sf_corrections resd 4
sf_inv_freq resd 32
sf_angle resd 1
sf_head_sin resd 1

section .text
schedule_prepare_floats:
    push rbx
    push r12
    push r13
    push r14
    push r15
    fninit
    ldmxcsr [sf_mxcsr]
    movsd xmm0,[sf_d_ratio]
    movsd [schedule_f64+SCHEDULE_F64_TARGET_PARAM_DATA_RATIO*8],xmm0
    cvtsi2sd xmm0,qword [schedule_i64+SCHEDULE_I64_TOTAL_TOKENS*8]
    cvtsi2sd xmm1,qword [schedule_i64+SCHEDULE_I64_SCALING_PARAMS*8]
    divsd xmm0,xmm1
    movsd [schedule_f64+SCHEDULE_F64_ACTUAL_TOKENS_PER_SCALING_PARAM*8],xmm0
    cvtsi2sd xmm0,qword [schedule_i64+SCHEDULE_I64_TOTAL_BATCH_SIZE*8]
    movsd [schedule_f64+SCHEDULE_F64_PREDICTED_BATCH_SIZE*8],xmm0
    divsd xmm0,[sf_d_ref_batch]
    sqrtsd xmm0,xmm0
    movsd [cfg_batch_lr_scale],xmm0
    movsd [schedule_f64+SCHEDULE_F64_BATCH_LR_SCALE*8],xmm0
    mulsd xmm0,[sf_d_weight_decay]
    movsd xmm1,[sf_d_reference_target]
    cvtsi2sd xmm2,qword [schedule_i64+SCHEDULE_I64_TARGET_TOKENS*8]
    divsd xmm1,xmm2
    mulsd xmm0,xmm1
    movsd [cfg_weight_decay_scaled],xmm0
    movsd [schedule_f64+SCHEDULE_F64_WEIGHT_DECAY_SCALED*8],xmm0

    ; FLOPs: 6*scaling parameters + 12*dim*sum(min(window,context)).
    mov r12,[cfg_context]
    shr r12,2
    add r12,127
    and r12,-128
    cmp r12,[cfg_context]
    jbe .short_ready
    mov r12,[cfg_context]
.short_ready:
    xor r13d,r13d
    xor r14d,r14d
    mov r15,[cfg_depth]
    dec r15
.window:
    mov rax,r13
    and eax,3
    cmp eax,3
    je .long
    cmp r13,r15
    je .long
    add r14,r12
    jmp .window_next
.long:
    add r14,[cfg_context]
.window_next:
    inc r13
    cmp r13,[cfg_depth]
    jb .window
    imul r14,[cfg_dim]
    imul r14,12
    mov rax,[schedule_i64+SCHEDULE_I64_SCALING_PARAMS*8]
    imul rax,6
    add rax,r14
    cvtsi2sd xmm0,rax
    movsd [schedule_f64+SCHEDULE_F64_NUM_FLOPS_PER_TOKEN*8],xmm0
    imul rax,[schedule_i64+SCHEDULE_I64_TOTAL_TOKENS*8]
    cvtsi2sd xmm0,rax
    movsd [schedule_f64+SCHEDULE_F64_TOTAL_TRAINING_FLOPS*8],xmm0
    movsd xmm0,[sf_d_core_threshold]
    movsd [schedule_f64+SCHEDULE_F64_CORE_THRESHOLD*8],xmm0

    lea r12,[resid_lambda_seed]
    lea r13,[x0_lambda_seed]
    xor r14d,r14d
    mov rax,[cfg_depth]
    dec rax
    cvtsi2sd xmm3,rax
.lambda:
    cvtsi2sd xmm2,r14
    movsd xmm0,[sf_d_resid_range]
    mulsd xmm0,xmm2
    divsd xmm0,xmm3
    movsd xmm1,[sf_d_resid_base]
    subsd xmm1,xmm0
    cvtsd2ss xmm1,xmm1
    movss [r12+r14*4],xmm1
    movsd xmm0,[sf_d_x0_range]
    mulsd xmm0,xmm2
    divsd xmm0,xmm3
    movsd xmm1,[sf_d_x0_base]
    subsd xmm1,xmm0
    cvtsd2ss xmm1,xmm1
    movss [r13+r14*4],xmm1
    inc r14
    cmp r14,[cfg_depth]
    jb .lambda
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Reuses the root's scratch buffer; emit_file must complete each write before
; returning. The frontier's source image and individual seeds share one layout.
schedule_emit_floats:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[schedule_buffer]
    lea rdi,[sf_f64_suffix]
    lea rsi,[schedule_f64]
    mov edx,SCHEDULE_F64_FIELDS*8
    call emit_file
    lea rdi,[sf_resid_suffix]
    lea rsi,[resid_lambda_seed]
    mov rdx,[cfg_depth]
    shl rdx,2
    call emit_file
    lea rdi,[sf_x0_suffix]
    lea rsi,[x0_lambda_seed]
    mov rdx,[cfg_depth]
    shl rdx,2
    call emit_file

    mov rdi,r12
    call sf_generate_optimizer
    lea rdi,[sf_optimizer_suffix]
    mov rsi,r12
    mov rdx,[cfg_iterations]
    imul rdx,SCHEDULE_OPT_GROUPS*OPTIMIZER_SCHEDULE_FIELDS*4
    call emit_file

    mov rdi,r12
    call sf_generate_frontier
    mov r13,[cfg_dim]
    imul r13,r13
    shl r13,2
    mov r14,r12
    lea rdi,[sf_frontier_suffix]
    mov rsi,r12
    imul rdx,r13,12
    mov rax,[cfg_heads]
    imul rax,VE_GATE_CHANNELS*4
    add rdx,rax
    call emit_file
    lea rdi,[sf_q_suffix]
    mov rsi,r14
    mov rdx,r13
    call emit_file
    add r14,r13
    lea rdi,[sf_k_suffix]
    mov rsi,r14
    mov rdx,r13
    call emit_file
    add r14,r13
    lea rdi,[sf_v_suffix]
    mov rsi,r14
    mov rdx,r13
    call emit_file
    add r14,r13
    lea rdi,[sf_out_suffix]
    mov rsi,r14
    mov rdx,r13
    call emit_file
    add r14,r13
    lea rdi,[sf_fc_suffix]
    mov rsi,r14
    lea rdx,[r13*4]
    call emit_file
    lea r14,[r14+r13*4]
    lea rdi,[sf_proj_suffix]
    mov rsi,r14
    lea rdx,[r13*4]
    call emit_file
    lea r14,[r14+r13*4]
    lea rdi,[sf_gate_suffix]
    mov rsi,r14
    mov rdx,[cfg_heads]
    imul rdx,VE_GATE_CHANNELS*4
    call emit_file

    mov rdi,r12
    call sf_generate_head
    lea rdi,[sf_head_suffix]
    mov rsi,r12
    mov rdx,[cfg_vocab]
    imul rdx,[cfg_dim]
    shl rdx,2
    call emit_file

    mov rdi,r12
    mov esi,1
    mov edx,1
    call sf_fill_rows
    lea rdi,[sf_activation_suffix]
    call sf_emit_hidden
    mov rdi,r12
    mov esi,1
    mov edx,4
    call sf_fill_rows
    lea rdi,[sf_attention_suffix]
    call sf_emit_hidden
    mov rdi,r12
    mov esi,2
    mov edx,5
    call sf_fill_rows
    lea rdi,[sf_residual_suffix]
    call sf_emit_hidden
    mov rdi,r12
    call sf_generate_x0
    lea rdi,[sf_hidden_suffix]
    call sf_emit_hidden
    mov rdi,r12
    call sf_generate_stream
    lea rdi,[sf_stream_suffix]
    call sf_emit_hidden

    mov rdi,r12
    mov rax,[cfg_rows]
    imul rax,32*4
    lea rsi,[r12+rax]
    mov r13,rsi
    call sf_generate_rotary
    lea rdi,[sf_cos_suffix]
    mov rsi,r12
    mov rdx,[cfg_rows]
    imul rdx,32*4
    call emit_file
    lea rdi,[sf_sin_suffix]
    mov rsi,r13
    mov rdx,[cfg_rows]
    imul rdx,32*4
    call emit_file

    ; These are size holders only: native initial state and live gradients
    ; replace their contents. Extent covers the largest real native chunk.
    lea rdi,[sf_seed_param_suffix]
    call sf_emit_zero_seed
    lea rdi,[sf_seed_grad_suffix]
    call sf_emit_zero_seed
    lea rdi,[sf_seed_zero_suffix]
    call sf_emit_zero_seed
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

sf_emit_hidden:
    mov rsi,[schedule_buffer]
    mov rdx,[cfg_rows]
    imul rdx,[cfg_dim]
    shl rdx,2
    jmp emit_file
sf_emit_zero_seed:
    mov rdx,[cfg_vocab]
    imul rdx,[cfg_dim]
    shl rdx,2
    jmp emit_zero_file

; rdi: destination; rsi: row multiplier; rdx: row offset.
sf_fill_rows:
    xor r8d,r8d
.row:
    mov rax,r8
    imul rax,rsi
    add rax,rdx
    cvtsi2ss xmm0,rax
    xor r9d,r9d
.col:
    movss [rdi],xmm0
    add rdi,4
    inc r9
    cmp r9,[cfg_dim]
    jb .col
    inc r8
    cmp r8,[cfg_rows]
    jb .row
    ret

sf_generate_x0:
    movss xmm2,[sf_one]
    cvtsi2ss xmm3,qword [cfg_dim]
    divss xmm2,xmm3
    xor r8d,r8d
.row:
    lea rax,[r8+1]
    cvtsi2ss xmm1,rax
    mulss xmm1,[sf_quarter]
    xor r9d,r9d
.col:
    cvtsi2ss xmm0,r9
    mulss xmm0,xmm2
    addss xmm0,xmm1
    movss [rdi],xmm0
    add rdi,4
    inc r9
    cmp r9,[cfg_dim]
    jb .col
    inc r8
    cmp r8,[cfg_rows]
    jb .row
    ret

sf_generate_stream:
    xor r8d,r8d
    mov r10d,17
.row:
    lea rax,[r8+1]
    cvtsi2sd xmm1,rax
    mulsd xmm1,[sf_d_stream_base]
    cvtsd2ss xmm1,xmm1
    xor r9d,r9d
.col:
    mov rax,r9
    xor edx,edx
    div r10
    cvtsi2ss xmm0,rdx
    mulss xmm0,[sf_gate_scale]
    addss xmm0,xmm1
    movss [rdi],xmm0
    add rdi,4
    inc r9
    cmp r9,[cfg_dim]
    jb .col
    inc r8
    cmp r8,[cfg_rows]
    jb .row
    ret

; rdi points to a fresh complete frontier image (all six matrices + gate).
sf_generate_frontier:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[cfg_dim]
    mov r13,[cfg_heads]
    mov r14,rdi
    mov r15,r12
    imul r15,r15
    shl r15,2
    imul rcx,r15,12
    imul rax,r13,VE_GATE_CHANNELS*4
    add rcx,rax
    shr rcx,3
    xor eax,eax
    rep stosq
    mov rdi,r14
    mov rsi,r12
    mov rdx,r12
    mov ecx,1
    mov r8d,7
    mov r9d,3
    movss xmm0,[sf_eight]
    call sf_sparse_matrix
    add rdi,r15
    mov r8d,5
    mov r9d,2
    movss xmm0,[sf_six]
    call sf_sparse_matrix
    add rdi,r15
    mov r8d,9
    mov r9d,4
    movss xmm0,[sf_ten]
    call sf_sparse_matrix
    add rdi,r15
    mov r8d,11
    mov r9d,5
    movss xmm0,[sf_twelve]
    call sf_sparse_matrix
    add rdi,r15
    lea rsi,[r12*4]
    mov r8d,7
    mov r9d,3
    movss xmm0,[sf_eight]
    call sf_sparse_matrix
    lea rdi,[rdi+r15*4]
    mov rsi,r12
    lea rdx,[r12*4]
    mov ecx,4
    mov r8d,5
    mov r9d,2
    movss xmm0,[sf_four]
    call sf_sparse_matrix
    lea rdi,[rdi+r15*4]
    xor r8d,r8d
.gate_head:
    xor r9d,r9d
.gate_channel:
    lea rax,[r8+r9+1]
    cvtsi2ss xmm0,rax
    mulss xmm0,[sf_gate_scale]
    movss [rdi],xmm0
    add rdi,4
    inc r9
    cmp r9,VE_GATE_CHANNELS
    jb .gate_channel
    inc r8
    cmp r8,r13
    jb .gate_head
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Zeroed matrix: rows rsi, columns rdx, nonzero column=(row*rcx)%cols;
; coefficient f32((row%r8)-r9)/xmm0. Leaves all argument GPRs intact.
sf_sparse_matrix:
    push rdx
    mov r11,rdx
    xor r10d,r10d
.row:
    mov rax,r10
    xor edx,edx
    div r8
    sub rdx,r9
    cvtsi2ss xmm1,rdx
    divss xmm1,xmm0
    mov rax,r10
    imul rax,rcx
    xor edx,edx
    div r11
    mov rax,r10
    imul rax,r11
    add rax,rdx
    movss [rdi+rax*4],xmm1
    inc r10
    cmp r10,rsi
    jb .row
    pop rdx
    ret

sf_generate_head:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    xor r13d,r13d
    mov r15d,29
.token:
    lea rax,[r13+1]
    cvtsi2ss xmm0,rax
    mulss xmm0,[sf_phase]
    call sf_sinf
    mulss xmm0,[sf_head_sin_scale]
    movss [sf_head_sin],xmm0
    xor r14d,r14d
.channel:
    mov rax,r14
    xor edx,edx
    div r15
    sub edx,14
    cvtsi2ss xmm0,edx
    mulss xmm0,[sf_head_channel_scale]
    addss xmm0,[sf_head_sin]
    movss [r12],xmm0
    add r12,4
    inc r14
    cmp r14,[cfg_dim]
    jb .channel
    inc r13
    cmp r13,[cfg_vocab]
    jb .token
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Cosine/sine buffers each contain context*32 f32 values.
sf_generate_rotary:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    lea r14,[sf_inv_freq]
    xor r15d,r15d
.frequency:
    cvtsi2ss xmm1,r15
    mov eax,32
    cvtsi2ss xmm0,eax
    divss xmm1,xmm0
    movss xmm0,[sf_theta]
    call sf_powf
    movss xmm1,[sf_one]
    divss xmm1,xmm0
    movss [r14+r15*4],xmm1
    inc r15
    cmp r15,32
    jb .frequency
    xor r8d,r8d
    xor ebx,ebx
.position:
    mov rax,r8
    xor edx,edx
    div qword [cfg_context]
    cvtsi2ss xmm2,rdx
    xor r15d,r15d
.channel:
    movss xmm0,[r14+r15*4]
    mulss xmm0,xmm2
    movss [sf_angle],xmm0
    call sf_cosf
    movss [r12+rbx*4],xmm0
    movss xmm0,[sf_angle]
    call sf_sinf
    movss [r13+rbx*4],xmm0
    inc rbx
    inc r15
    cmp r15,32
    jb .channel
    inc r8
    cmp r8,[cfg_rows]
    jb .position
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Optimizer output layout: [iteration, 10 groups, 7 f32 fields].
sf_generate_optimizer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    cvtsi2sd xmm2,qword [cfg_dim]
    divsd xmm2,[sf_d_768]
    sqrtsd xmm2,xmm2
    movsd xmm3,[sf_d_one]
    divsd xmm3,xmm2
    movsd xmm0,[sf_d_head_lr]
    mulsd xmm0,[cfg_batch_lr_scale]
    mulsd xmm0,xmm3
    movsd [sf_adamw_base],xmm0
    movsd xmm0,[sf_d_embed_lr]
    mulsd xmm0,[cfg_batch_lr_scale]
    mulsd xmm0,xmm3
    movsd [sf_adamw_base+8],xmm0
    mulsd xmm0,[sf_d_half]
    movsd [sf_adamw_base+16],xmm0
    movsd xmm0,[sf_d_scalar_lr]
    mulsd xmm0,[cfg_batch_lr_scale]
    movsd [sf_adamw_base+32],xmm0
    mulsd xmm0,[sf_d_scalar_scale]
    movsd [sf_adamw_base+24],xmm0
    movsd xmm0,[sf_d_smear_lr]
    movsd [sf_adamw_base+40],xmm0
    movsd xmm0,[sf_d_matrix_lr]
    mulsd xmm0,[cfg_batch_lr_scale]
    movsd [sf_muon_base+8],xmm0
    movsd [sf_muon_base+16],xmm0
    movsd xmm1,xmm0
    mulsd xmm1,[sf_d_two]
    movsd [sf_muon_base+24],xmm1
    cvtsi2sd xmm1,qword [cfg_heads]
    divsd xmm1,[sf_d_twelve]
    maxsd xmm1,[sf_d_one]
    sqrtsd xmm1,xmm1
    mulsd xmm0,xmm1
    movsd [sf_muon_base],xmm0
    xor r13d,r13d
.step:
    ; LR warmup precedes constant and linear warmdown regions.
    cmp r13,[cfg_warmup]
    jae .not_warmup
    lea rax,[r13+1]
    cvtsi2sd xmm0,rax
    cvtsi2sd xmm1,qword [cfg_warmup]
    divsd xmm0,xmm1
    jmp .multiplier_ready
.not_warmup:
    mov rax,[cfg_iterations]
    sub rax,[cfg_warmdown]
    movsd xmm0,[sf_d_one]
    cmp r13,rax
    jbe .multiplier_ready
    mov rax,[cfg_iterations]
    sub rax,r13
    cvtsi2sd xmm0,rax
    cvtsi2sd xmm1,qword [cfg_warmdown]
    divsd xmm0,xmm1
    movsd xmm1,[sf_d_one]
    subsd xmm1,xmm0
    mulsd xmm1,[sf_d_final_lr]
    addsd xmm0,xmm1
.multiplier_ready:
    movsd [sf_multiplier],xmm0
    cmp r13,400
    jae .not_early
    cvtsi2sd xmm0,r13
    divsd xmm0,[sf_d_400]
    movsd xmm1,[sf_d_one]
    subsd xmm1,xmm0
    mulsd xmm1,[sf_d_early_momentum]
    mulsd xmm0,[sf_d_momentum]
    addsd xmm0,xmm1
    jmp .momentum_ready
.not_early:
    mov rax,[cfg_iterations]
    sub rax,[cfg_warmdown]
    movsd xmm0,[sf_d_momentum]
    cmp r13,rax
    jb .momentum_ready
    mov rdx,r13
    sub rdx,rax
    cvtsi2sd xmm0,rdx
    cvtsi2sd xmm1,qword [cfg_warmdown]
    divsd xmm0,xmm1
    movsd xmm1,[sf_d_one]
    subsd xmm1,xmm0
    mulsd xmm1,[sf_d_momentum]
    mulsd xmm0,[sf_d_final_momentum]
    addsd xmm0,xmm1
.momentum_ready:
    cvtsd2ss xmm0,xmm0
    movss [sf_momentum],xmm0
    cvtsi2sd xmm0,r13
    mulsd xmm0,[sf_d_pi]
    cvtsi2sd xmm1,qword [cfg_iterations]
    divsd xmm0,xmm1
    call sf_cos
    addsd xmm0,[sf_d_one]
    movsd xmm1,[cfg_weight_decay_scaled]
    mulsd xmm1,[sf_d_half]
    mulsd xmm0,xmm1
    cvtsd2ss xmm0,xmm0
    movss [sf_decay],xmm0
    xor r14d,r14d
.correction:
    lea rbx,[sf_beta_table]
    movss xmm0,[rbx+r14*4]
    lea rax,[r13+1]
    cvtsi2ss xmm1,rax
    call sf_powf
    movss xmm1,[sf_one]
    subss xmm1,xmm0
    lea rbx,[sf_corrections]
    movss [rbx+r14*4],xmm1
    inc r14
    cmp r14,4
    jb .correction
    xor r14d,r14d
.adamw:
    lea rbx,[sf_adamw_base]
    movsd xmm0,[rbx+r14*8]
    mulsd xmm0,[sf_multiplier]
    cvtsd2ss xmm0,xmm0
    movss [r12],xmm0
    lea rbx,[sf_beta1]
    mov eax,[rbx+r14*4]
    mov [r12+4],eax
    lea rbx,[sf_beta2]
    mov eax,[rbx+r14*4]
    mov [r12+8],eax
    mov eax,[sf_epsilon]
    mov [r12+12],eax
    lea rbx,[sf_adamw_decay]
    mov eax,[rbx+r14*4]
    mov [r12+16],eax
    lea rbx,[sf_beta1_corr]
    movzx eax,byte [rbx+r14]
    lea rbx,[sf_corrections]
    mov eax,[rbx+rax*4]
    mov [r12+20],eax
    lea rbx,[sf_beta2_corr]
    movzx eax,byte [rbx+r14]
    lea rbx,[sf_corrections]
    mov eax,[rbx+rax*4]
    mov [r12+24],eax
    add r12,28
    inc r14
    cmp r14,6
    jb .adamw
    xor r14d,r14d
.muon:
    lea rbx,[sf_muon_base]
    movsd xmm0,[rbx+r14*8]
    mulsd xmm0,[sf_multiplier]
    cvtsd2ss xmm0,xmm0
    movss [r12],xmm0
    mov eax,[sf_momentum]
    mov [r12+4],eax
    mov eax,[sf_muon_beta2]
    mov [r12+8],eax
    mov dword [r12+12],0
    mov eax,[sf_decay]
    mov [r12+16],eax
    mov qword [r12+20],0
    add r12,28
    inc r14
    cmp r14,4
    jb .muon
    inc r13
    cmp r13,[cfg_iterations]
    jb .step
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Positive base and finite exponent, f32 input/output. Each use here has a
; positive base; masked x87 underflow becomes zero for long-horizon beta powers.
sf_powf:
    sub rsp,16
    movss [rsp],xmm0
    movss [rsp+4],xmm1
    fld dword [rsp+4]
    fld dword [rsp]
    fyl2x
    fld st0
    frndint
    fsub st1,st0
    fxch st1
    f2xm1
    fld1
    faddp st1,st0
    fscale
    fstp st1
    fstp dword [rsp]
    movss xmm0,[rsp]
    add rsp,16
    ret
sf_sinf:
    sub rsp,16
    movss [rsp],xmm0
    fld dword [rsp]
    fsin
    fstp dword [rsp]
    movss xmm0,[rsp]
    add rsp,16
    ret
sf_cosf:
    sub rsp,16
    movss [rsp],xmm0
    fld dword [rsp]
    fcos
    fstp dword [rsp]
    movss xmm0,[rsp]
    add rsp,16
    ret
sf_cos:
    sub rsp,16
    movsd [rsp],xmm0
    fld qword [rsp]
    fcos
    fstp qword [rsp]
    movsd xmm0,[rsp]
    add rsp,16
    ret
