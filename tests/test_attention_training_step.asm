%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

section .data
    msg_ok db "Attention training step wrote updated parameters", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    matmul_name db "naive_matmul", 0
    rowwise_add_name db "rowwise_add", 0
    qkv_name db "qkv_split", 0
    bqk_name db "bmm_qk_trans", 0
    cms_name db "causal_mask_scale", 0
    softmax_name db "softmax", 0
    bsv_name db "bmm_sv", 0
    trans_name db "transpose_out", 0
    ce_name db "softmax_cross_entropy_grad", 0
    mba_name db "matmul_backward_a", 0
    mbb_name db "matmul_backward_b", 0
    rbg_name db "rowwise_bias_grad", 0
    tob_name db "transpose_out_backward", 0
    bsvbs_name db "bmm_sv_backward_scores", 0
    bsvbv_name db "bmm_sv_backward_v", 0
    smb_name db "softmax_backward", 0
    cmsb_name db "causal_mask_scale_backward", 0
    bqkbq_name db "bmm_qk_trans_backward_q", 0
    bqkbk_name db "bmm_qk_trans_backward_k", 0
    qkvb_name db "qkv_split_backward", 0
    adamw_name db "adamw_update", 0

    x_in incbin "tests/attention_training/x.bin"
    qkv_w_in incbin "tests/attention_training/qkv_w.bin"
    qkv_b_in incbin "tests/attention_training/qkv_b.bin"
    proj_w_in incbin "tests/attention_training/proj_w.bin"
    proj_b_in incbin "tests/attention_training/proj_b.bin"
    head_w_in incbin "tests/attention_training/head_w.bin"
    head_b_in incbin "tests/attention_training/head_b.bin"
    targets_in incbin "tests/attention_training/targets.bin"

    qkv_w_m_in incbin "tests/attention_training/qkv_w_m.bin"
    qkv_w_v_in incbin "tests/attention_training/qkv_w_v.bin"
    qkv_b_m_in incbin "tests/attention_training/qkv_b_m.bin"
    qkv_b_v_in incbin "tests/attention_training/qkv_b_v.bin"
    proj_w_m_in incbin "tests/attention_training/proj_w_m.bin"
    proj_w_v_in incbin "tests/attention_training/proj_w_v.bin"
    proj_b_m_in incbin "tests/attention_training/proj_b_m.bin"
    proj_b_v_in incbin "tests/attention_training/proj_b_v.bin"
    head_w_m_in incbin "tests/attention_training/head_w_m.bin"
    head_w_v_in incbin "tests/attention_training/head_w_v.bin"
    head_b_m_in incbin "tests/attention_training/head_b_m.bin"
    head_b_v_in incbin "tests/attention_training/head_b_v.bin"

    qkv_w_out_file db "tests/attention_training/qkv_w_updated_gpu.bin", 0
    qkv_b_out_file db "tests/attention_training/qkv_b_updated_gpu.bin", 0
    proj_w_out_file db "tests/attention_training/proj_w_updated_gpu.bin", 0
    proj_b_out_file db "tests/attention_training/proj_b_updated_gpu.bin", 0
    head_w_out_file db "tests/attention_training/head_w_updated_gpu.bin", 0
    head_b_out_file db "tests/attention_training/head_b_updated_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_matmul resq 1
    f_rowwise_add resq 1
    f_qkv resq 1
    f_bqk resq 1
    f_cms resq 1
    f_softmax resq 1
    f_bsv resq 1
    f_trans resq 1
    f_ce resq 1
    f_mba resq 1
    f_mbb resq 1
    f_rbg resq 1
    f_tob resq 1
    f_bsvbs resq 1
    f_bsvbv resq 1
    f_smb resq 1
    f_cmsb resq 1
    f_bqkbq resq 1
    f_bqkbk resq 1
    f_qkvb resq 1
    f_adamw resq 1
    kernel_args resq 16
    d_ptrs resq 64
    fd resq 1
    h_out resb 4096

section .text
global _start

; Device pointer slots:
; 0 x, 1 qkv_w, 2 qkv_b, 3 proj_w, 4 proj_b, 5 head_w, 6 head_b, 7 targets
; 8 qkv, 9 q, 10 k, 11 v, 12 scores, 13 masked, 14 probs, 15 attn_h
; 16 attn, 17 y, 18 logits, 19 dlogits, 20 dy, 21 d_head_w, 22 d_head_b
; 23 d_attn, 24 d_proj_w, 25 d_proj_b, 26 d_attn_h, 27 d_probs, 28 d_v
; 29 d_masked, 30 d_scores, 31 d_q, 32 d_k, 33 d_qkv, 34 d_qkv_w, 35 d_qkv_b
; 36..47 AdamW moment buffers for qkv/proj/head parameters.

%macro GET_FUNC 2
    lea rdi, [%1]
    mov rsi, [cu_module]
    lea rdx, [%2]
    call cuda_module_get_function
%endmacro

%macro ALLOC_COPY 3
    lea rdi, [d_ptrs + %1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [d_ptrs + %1]
    lea rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_htod
%endmacro

%macro ALLOC_EMPTY 2
    lea rdi, [d_ptrs + %1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

%macro SET_PTR_ARG 2
    lea rax, [d_ptrs + %2]
    mov [kernel_args + %1], rax
%endmacro

%macro PUSH_ARG 2
    push %2
    mov rax, rsp
    mov [kernel_args + %1], rax
%endmacro

%macro LAUNCH 5
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, 1
    mov r8, %4
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %5
    call cuda_ctx_synchronize
%endmacro

%macro ADAMW_UPDATE 5
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, %2
    SET_PTR_ARG 16, %3
    SET_PTR_ARG 24, %4
    mov eax, 0x3a83126f
    PUSH_ARG 88, rax
    mov eax, 0x3dcccccd
    PUSH_ARG 80, rax
    mov eax, 0x3c23d70a
    PUSH_ARG 72, rax
    mov eax, 0x322bcc77
    PUSH_ARG 64, rax
    mov eax, 0x3f7fbe77
    PUSH_ARG 56, rax
    mov eax, 0x3f666666
    PUSH_ARG 48, rax
    mov eax, 0x3ba3d70a
    PUSH_ARG 40, rax
    PUSH_ARG 32, %5
    LAUNCH f_adamw, 1, 1, 64, 64
%endmacro

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    mov rdi, [fd]
    call sys_close
%endmacro

%macro DUMP_DEV 3
    lea rdi, [h_out]
    mov rsi, [d_ptrs + %2]
    mov rdx, %3
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, h_out, %3
%endmacro

_start:
    xor rdi, rdi
    call cuda_init

    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get

    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create

    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data

    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_rowwise_add, rowwise_add_name
    GET_FUNC f_qkv, qkv_name
    GET_FUNC f_bqk, bqk_name
    GET_FUNC f_cms, cms_name
    GET_FUNC f_softmax, softmax_name
    GET_FUNC f_bsv, bsv_name
    GET_FUNC f_trans, trans_name
    GET_FUNC f_ce, ce_name
    GET_FUNC f_mba, mba_name
    GET_FUNC f_mbb, mbb_name
    GET_FUNC f_rbg, rbg_name
    GET_FUNC f_tob, tob_name
    GET_FUNC f_bsvbs, bsvbs_name
    GET_FUNC f_bsvbv, bsvbv_name
    GET_FUNC f_smb, smb_name
    GET_FUNC f_cmsb, cmsb_name
    GET_FUNC f_bqkbq, bqkbq_name
    GET_FUNC f_bqkbk, bqkbk_name
    GET_FUNC f_qkvb, qkvb_name
    GET_FUNC f_adamw, adamw_name

    ALLOC_COPY 0, x_in, 48
    ALLOC_COPY 8, qkv_w_in, 192
    ALLOC_COPY 16, qkv_b_in, 48
    ALLOC_COPY 24, proj_w_in, 64
    ALLOC_COPY 32, proj_b_in, 16
    ALLOC_COPY 40, head_w_in, 80
    ALLOC_COPY 48, head_b_in, 20
    ALLOC_COPY 56, targets_in, 12

    ALLOC_EMPTY 64, 144
    ALLOC_EMPTY 72, 48
    ALLOC_EMPTY 80, 48
    ALLOC_EMPTY 88, 48
    ALLOC_EMPTY 96, 72
    ALLOC_EMPTY 104, 72
    ALLOC_EMPTY 112, 72
    ALLOC_EMPTY 120, 48
    ALLOC_EMPTY 128, 48
    ALLOC_EMPTY 136, 48
    ALLOC_EMPTY 144, 60
    ALLOC_EMPTY 152, 60
    ALLOC_EMPTY 160, 48
    ALLOC_EMPTY 168, 80
    ALLOC_EMPTY 176, 20
    ALLOC_EMPTY 184, 48
    ALLOC_EMPTY 192, 64
    ALLOC_EMPTY 200, 16
    ALLOC_EMPTY 208, 48
    ALLOC_EMPTY 216, 72
    ALLOC_EMPTY 224, 48
    ALLOC_EMPTY 232, 72
    ALLOC_EMPTY 240, 72
    ALLOC_EMPTY 248, 48
    ALLOC_EMPTY 256, 48
    ALLOC_EMPTY 264, 144
    ALLOC_EMPTY 272, 192
    ALLOC_EMPTY 280, 48

    ALLOC_COPY 288, qkv_w_m_in, 192
    ALLOC_COPY 296, qkv_w_v_in, 192
    ALLOC_COPY 304, qkv_b_m_in, 48
    ALLOC_COPY 312, qkv_b_v_in, 48
    ALLOC_COPY 320, proj_w_m_in, 64
    ALLOC_COPY 328, proj_w_v_in, 64
    ALLOC_COPY 336, proj_b_m_in, 16
    ALLOC_COPY 344, proj_b_v_in, 16
    ALLOC_COPY 352, head_w_m_in, 80
    ALLOC_COPY 360, head_w_v_in, 80
    ALLOC_COPY 368, head_b_m_in, 20
    ALLOC_COPY 376, head_b_v_in, 20

    ; qkv = x @ qkv_w + qkv_b
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 64
    PUSH_ARG 40, 12
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 12, 3, 1, 24

    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 64
    PUSH_ARG 32, 12
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    ; q, k, v
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 72
    SET_PTR_ARG 16, 80
    SET_PTR_ARG 24, 88
    PUSH_ARG 48, 2
    PUSH_ARG 40, 2
    PUSH_ARG 32, 3
    LAUNCH f_qkv, 2, 3, 2, 24

    ; attention forward
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 96
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqk, 2, 3, 3, 24

    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 104
    mov eax, 0x3f3504f3
    PUSH_ARG 32, rax
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_cms, 2, 3, 3, 24

    SET_PTR_ARG 0, 104
    SET_PTR_ARG 8, 112
    PUSH_ARG 24, 3
    PUSH_ARG 16, 6
    LAUNCH f_softmax, 6, 1, 1, 16

    SET_PTR_ARG 0, 112
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, 120
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsv, 2, 3, 2, 24

    SET_PTR_ARG 0, 120
    SET_PTR_ARG 8, 128
    PUSH_ARG 32, 2
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_trans, 3, 2, 2, 24

    ; y = attn @ proj_w + proj_b
    SET_PTR_ARG 0, 128
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 136
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 4, 3, 1, 24

    SET_PTR_ARG 0, 136
    SET_PTR_ARG 8, 32
    SET_PTR_ARG 16, 136
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    ; logits = y @ head_w + head_b
    SET_PTR_ARG 0, 136
    SET_PTR_ARG 8, 40
    SET_PTR_ARG 16, 144
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 5, 3, 1, 24

    SET_PTR_ARG 0, 144
    SET_PTR_ARG 8, 48
    SET_PTR_ARG 16, 144
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    ; dlogits
    SET_PTR_ARG 0, 144
    SET_PTR_ARG 8, 56
    SET_PTR_ARG 16, 152
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_ce, 3, 1, 1, 16

    ; classifier head gradients and dy
    SET_PTR_ARG 0, 152
    SET_PTR_ARG 8, 40
    SET_PTR_ARG 16, 160
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mba, 4, 3, 1, 24

    SET_PTR_ARG 0, 136
    SET_PTR_ARG 8, 152
    SET_PTR_ARG 16, 168
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 5, 4, 1, 24

    SET_PTR_ARG 0, 152
    SET_PTR_ARG 8, 176
    PUSH_ARG 24, 5
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 5, 1, 1, 16

    ; projection gradients and attention output gradient
    SET_PTR_ARG 0, 160
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 184
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mba, 4, 3, 1, 24

    SET_PTR_ARG 0, 128
    SET_PTR_ARG 8, 160
    SET_PTR_ARG 16, 192
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 4, 4, 1, 24

    SET_PTR_ARG 0, 160
    SET_PTR_ARG 8, 200
    PUSH_ARG 24, 4
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 4, 1, 1, 16

    ; attention backward
    SET_PTR_ARG 0, 184
    SET_PTR_ARG 8, 208
    PUSH_ARG 32, 2
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_tob, 3, 2, 2, 24

    SET_PTR_ARG 0, 208
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, 216
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsvbs, 2, 3, 3, 24

    SET_PTR_ARG 0, 112
    SET_PTR_ARG 8, 208
    SET_PTR_ARG 16, 224
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsvbv, 2, 3, 2, 24

    SET_PTR_ARG 0, 112
    SET_PTR_ARG 8, 216
    SET_PTR_ARG 16, 232
    PUSH_ARG 32, 3
    PUSH_ARG 24, 6
    LAUNCH f_smb, 6, 1, 1, 16

    SET_PTR_ARG 0, 232
    SET_PTR_ARG 8, 240
    mov eax, 0x3f3504f3
    PUSH_ARG 32, rax
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_cmsb, 2, 3, 3, 24

    SET_PTR_ARG 0, 240
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 248
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqkbq, 2, 3, 2, 24

    SET_PTR_ARG 0, 240
    SET_PTR_ARG 8, 72
    SET_PTR_ARG 16, 256
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqkbk, 2, 3, 2, 24

    SET_PTR_ARG 0, 248
    SET_PTR_ARG 8, 256
    SET_PTR_ARG 16, 224
    SET_PTR_ARG 24, 264
    PUSH_ARG 48, 2
    PUSH_ARG 40, 2
    PUSH_ARG 32, 3
    LAUNCH f_qkvb, 2, 3, 2, 24

    ; qkv projection gradients
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 264
    SET_PTR_ARG 16, 272
    PUSH_ARG 40, 12
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 12, 4, 1, 24

    SET_PTR_ARG 0, 264
    SET_PTR_ARG 8, 280
    PUSH_ARG 24, 12
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 12, 1, 1, 16

    ; AdamW parameter updates
    ADAMW_UPDATE 8, 272, 288, 296, 48
    ADAMW_UPDATE 16, 280, 304, 312, 12
    ADAMW_UPDATE 24, 192, 320, 328, 16
    ADAMW_UPDATE 32, 200, 336, 344, 4
    ADAMW_UPDATE 40, 168, 352, 360, 20
    ADAMW_UPDATE 48, 176, 368, 376, 5

    DUMP_DEV qkv_w_out_file, 8, 192
    DUMP_DEV qkv_b_out_file, 16, 48
    DUMP_DEV proj_w_out_file, 24, 64
    DUMP_DEV proj_b_out_file, 32, 16
    DUMP_DEV head_w_out_file, 40, 80
    DUMP_DEV head_b_out_file, 48, 20

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit
