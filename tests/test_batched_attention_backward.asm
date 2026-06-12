%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

%define BATCH 2
%define SEQ_LEN 3
%define HEADS 2
%define HEAD_DIM 4
%define HIDDEN_DIM (HEADS * HEAD_DIM)
%define Q_BYTES (BATCH * HEADS * SEQ_LEN * HEAD_DIM * 4)
%define SCORE_BYTES (BATCH * HEADS * SEQ_LEN * SEQ_LEN * 4)
%define OUT_BYTES (BATCH * SEQ_LEN * HIDDEN_DIM * 4)
%define QKV_BYTES (BATCH * SEQ_LEN * 3 * HIDDEN_DIM * 4)
%define THREADS 64

section .data
    msg_ok db "Batched attention backward wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    bsvbs_name db "bmm_sv_backward_scores_batch", 0
    bsvbv_name db "bmm_sv_backward_v_batch", 0
    smb_name db "softmax_backward", 0
    cmsb_name db "causal_mask_scale_backward_batch", 0
    bqkbq_name db "bmm_qk_trans_backward_q_batch", 0
    bqkbk_name db "bmm_qk_trans_backward_k_batch", 0
    tob_name db "transpose_out_backward_batch", 0
    qkvb_name db "qkv_split_backward_batch", 0

    q_in incbin "tests/batched_attention_backward/q.bin"
    k_in incbin "tests/batched_attention_backward/k.bin"
    v_in incbin "tests/batched_attention_backward/v.bin"
    probs_in incbin "tests/batched_attention_backward/probs.bin"
    d_out_in incbin "tests/batched_attention_backward/d_out.bin"
    d_transpose_out_in incbin "tests/batched_attention_backward/d_transpose_out.bin"

    d_probs_out_file db "tests/batched_attention_backward/d_probs_gpu.bin", 0
    d_v_out_file db "tests/batched_attention_backward/d_v_gpu.bin", 0
    d_masked_out_file db "tests/batched_attention_backward/d_masked_gpu.bin", 0
    d_scores_out_file db "tests/batched_attention_backward/d_scores_gpu.bin", 0
    d_q_out_file db "tests/batched_attention_backward/d_q_gpu.bin", 0
    d_k_out_file db "tests/batched_attention_backward/d_k_gpu.bin", 0
    d_attn_out_file db "tests/batched_attention_backward/d_attn_gpu.bin", 0
    d_qkv_out_file db "tests/batched_attention_backward/d_qkv_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 12
    d_ptrs resq 14
    fd resq 1
    h_out resb 4096

section .text
global _start

; slots: 0 q, 1 k, 2 v, 3 probs, 4 d_out, 5 d_transpose_out, 6 d_probs, 7 d_v
; 8 d_masked, 9 d_scores, 10 d_q, 11 d_k, 12 d_attn, 13 d_qkv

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

%macro LAUNCH_GRID3 5
    mov rdi, [cu_func]
    mov rsi, %1
    mov rdx, %2
    mov rcx, %3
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

    ALLOC_COPY 0, q_in, Q_BYTES
    ALLOC_COPY 8, k_in, Q_BYTES
    ALLOC_COPY 16, v_in, Q_BYTES
    ALLOC_COPY 24, probs_in, SCORE_BYTES
    ALLOC_COPY 32, d_out_in, Q_BYTES
    ALLOC_COPY 40, d_transpose_out_in, OUT_BYTES
    ALLOC_EMPTY 48, SCORE_BYTES
    ALLOC_EMPTY 56, Q_BYTES
    ALLOC_EMPTY 64, SCORE_BYTES
    ALLOC_EMPTY 72, SCORE_BYTES
    ALLOC_EMPTY 80, Q_BYTES
    ALLOC_EMPTY 88, Q_BYTES
    ALLOC_EMPTY 96, Q_BYTES
    ALLOC_EMPTY 104, QKV_BYTES

    ; d_probs = d_out @ V^T
    GET_FUNC bsvbs_name
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 48
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV d_probs_out_file, 48, SCORE_BYTES

    ; d_v = probs^T @ d_out
    GET_FUNC bsvbv_name
    SET_PTR_ARG 0, 24
    SET_PTR_ARG 8, 32
    SET_PTR_ARG 16, 56
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV d_v_out_file, 56, Q_BYTES

    ; d_masked = softmax_backward(probs, d_probs)
    GET_FUNC smb_name
    SET_PTR_ARG 0, 24
    SET_PTR_ARG 8, 48
    SET_PTR_ARG 16, 64
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH * HEADS * SEQ_LEN
    LAUNCH_GRID3 BATCH * HEADS * SEQ_LEN, 1, 1, THREADS, 16
    DUMP_DEV d_masked_out_file, 64, SCORE_BYTES

    ; d_scores = causal_mask_scale_backward(d_masked)
    GET_FUNC cmsb_name
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 72
    mov eax, 0x3f000000
    PUSH_ARG 40, rax
    PUSH_ARG 32, HEADS
    PUSH_ARG 24, SEQ_LEN
    PUSH_ARG 16, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 24
    DUMP_DEV d_scores_out_file, 72, SCORE_BYTES

    ; d_q = d_scores @ K
    GET_FUNC bqkbq_name
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 80
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV d_q_out_file, 80, Q_BYTES

    ; d_k = d_scores^T @ Q
    GET_FUNC bqkbk_name
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 0
    SET_PTR_ARG 16, 88
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV d_k_out_file, 88, Q_BYTES

    ; d_attn = transpose_out_backward(d_transpose_out)
    GET_FUNC tob_name
    SET_PTR_ARG 0, 40
    SET_PTR_ARG 8, 96
    PUSH_ARG 40, HEAD_DIM
    PUSH_ARG 32, HEADS
    PUSH_ARG 24, SEQ_LEN
    PUSH_ARG 16, BATCH
    LAUNCH_GRID3 BATCH * SEQ_LEN, HEADS, 1, THREADS, 24
    DUMP_DEV d_attn_out_file, 96, Q_BYTES

    ; d_qkv = qkv_split_backward(d_q, d_k, d_v)
    GET_FUNC qkvb_name
    SET_PTR_ARG 0, 80
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, 56
    SET_PTR_ARG 24, 104
    PUSH_ARG 56, HEAD_DIM
    PUSH_ARG 48, HEADS
    PUSH_ARG 40, SEQ_LEN
    PUSH_ARG 32, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV d_qkv_out_file, 104, QKV_BYTES

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    mov rdi, 0
    call sys_exit
