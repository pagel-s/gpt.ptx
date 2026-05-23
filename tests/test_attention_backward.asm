%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

section .data
    msg_ok db "Attention backward test wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    bsvbs_name db "bmm_sv_backward_scores", 0
    bsvbv_name db "bmm_sv_backward_v", 0
    smb_name db "softmax_backward", 0
    cmsb_name db "causal_mask_scale_backward", 0
    bqkbq_name db "bmm_qk_trans_backward_q", 0
    bqkbk_name db "bmm_qk_trans_backward_k", 0
    tob_name db "transpose_out_backward", 0
    qkvb_name db "qkv_split_backward", 0

    q_in incbin "tests/attention_backward/q.bin"
    k_in incbin "tests/attention_backward/k.bin"
    v_in incbin "tests/attention_backward/v.bin"
    probs_in incbin "tests/attention_backward/probs.bin"
    d_out_in incbin "tests/attention_backward/d_out.bin"
    d_transpose_out_in incbin "tests/attention_backward/d_transpose_out.bin"

    d_probs_out_file db "tests/attention_backward/d_probs_gpu.bin", 0
    d_v_out_file db "tests/attention_backward/d_v_gpu.bin", 0
    d_masked_out_file db "tests/attention_backward/d_masked_gpu.bin", 0
    d_scores_out_file db "tests/attention_backward/d_scores_gpu.bin", 0
    d_q_out_file db "tests/attention_backward/d_q_gpu.bin", 0
    d_k_out_file db "tests/attention_backward/d_k_gpu.bin", 0
    d_attn_out_file db "tests/attention_backward/d_attn_out_gpu.bin", 0
    d_qkv_out_file db "tests/attention_backward/d_qkv_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 8
    d_ptrs resq 14
    fd resq 1
    h_out resb 4096

section .text
global _start

; slots:
; 0 q, 1 k, 2 v, 3 probs, 4 d_out, 5 d_probs, 6 d_v, 7 d_masked, 8 d_scores, 9 d_q, 10 d_k
; 11 d_transpose_out, 12 d_attn_out, 13 d_qkv

%macro GET_FUNC 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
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
    mov rdi, [cu_func]
    mov rsi, %1
    mov rdx, %2
    mov rcx, 1
    mov r8, %3
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %4
    call cuda_ctx_synchronize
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

    ALLOC_COPY 0, q_in, 96
    ALLOC_COPY 8, k_in, 96
    ALLOC_COPY 16, v_in, 96
    ALLOC_COPY 24, probs_in, 72
    ALLOC_COPY 32, d_out_in, 96
    ALLOC_COPY 88, d_transpose_out_in, 96
    ALLOC_EMPTY 40, 72
    ALLOC_EMPTY 48, 96
    ALLOC_EMPTY 56, 72
    ALLOC_EMPTY 64, 72
    ALLOC_EMPTY 72, 96
    ALLOC_EMPTY 80, 96
    ALLOC_EMPTY 96, 96
    ALLOC_EMPTY 104, 288

    ; d_probs = d_out @ V^T
    GET_FUNC bsvbs_name
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 40
    PUSH_ARG 40, 4
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH 2, 3, 3, 24, 0
    DUMP_DEV d_probs_out_file, 40, 72

    ; d_v = probs^T @ d_out
    GET_FUNC bsvbv_name
    SET_PTR_ARG 0, 24
    SET_PTR_ARG 8, 32
    SET_PTR_ARG 16, 48
    PUSH_ARG 40, 4
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH 2, 3, 4, 24, 0
    DUMP_DEV d_v_out_file, 48, 96

    ; d_masked = softmax_backward(probs, d_probs)
    GET_FUNC smb_name
    SET_PTR_ARG 0, 24
    SET_PTR_ARG 8, 40
    SET_PTR_ARG 16, 56
    PUSH_ARG 32, 3
    PUSH_ARG 24, 6
    LAUNCH 6, 1, 1, 16, 0
    DUMP_DEV d_masked_out_file, 56, 72

    ; d_scores = causal_mask_scale_backward(d_masked)
    GET_FUNC cmsb_name
    SET_PTR_ARG 0, 56
    SET_PTR_ARG 8, 64
    mov eax, 0x3f000000
    PUSH_ARG 32, rax
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH 2, 3, 3, 24, 0
    DUMP_DEV d_scores_out_file, 64, 72

    ; d_q = d_scores @ K
    GET_FUNC bqkbq_name
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 72
    PUSH_ARG 40, 4
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH 2, 3, 4, 24, 0
    DUMP_DEV d_q_out_file, 72, 96

    ; d_k = d_scores^T @ Q
    GET_FUNC bqkbk_name
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 0
    SET_PTR_ARG 16, 80
    PUSH_ARG 40, 4
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH 2, 3, 4, 24, 0
    DUMP_DEV d_k_out_file, 80, 96

    ; d_attn_out = transpose_out_backward(d_transpose_out)
    GET_FUNC tob_name
    SET_PTR_ARG 0, 88
    SET_PTR_ARG 8, 96
    PUSH_ARG 32, 4
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH 3, 2, 4, 24, 0
    DUMP_DEV d_attn_out_file, 96, 96

    ; d_qkv = qkv_split_backward(d_q, d_k, d_v)
    GET_FUNC qkvb_name
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 48
    SET_PTR_ARG 24, 104
    PUSH_ARG 48, 4
    PUSH_ARG 40, 2
    PUSH_ARG 32, 3
    LAUNCH 2, 3, 4, 24, 0
    DUMP_DEV d_qkv_out_file, 104, 288

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    mov rdi, 0
    call sys_exit
