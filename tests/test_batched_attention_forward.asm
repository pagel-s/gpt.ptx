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
%define QKV_BYTES (BATCH * SEQ_LEN * 3 * HIDDEN_DIM * 4)
%define Q_BYTES (BATCH * HEADS * SEQ_LEN * HEAD_DIM * 4)
%define SCORE_BYTES (BATCH * HEADS * SEQ_LEN * SEQ_LEN * 4)
%define OUT_BYTES (BATCH * SEQ_LEN * HIDDEN_DIM * 4)
%define THREADS 64

section .data
    msg_ok db "Batched attention forward wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    qkv_name db "qkv_split_batch", 0
    bqk_name db "bmm_qk_trans_batch", 0
    cms_name db "causal_mask_scale_batch", 0
    softmax_name db "softmax", 0
    bsv_name db "bmm_sv_batch", 0
    trans_name db "transpose_out_batch", 0

    qkv_in incbin "tests/batched_attention_forward/qkv.bin"

    q_out_file db "tests/batched_attention_forward/q_gpu.bin", 0
    k_out_file db "tests/batched_attention_forward/k_gpu.bin", 0
    v_out_file db "tests/batched_attention_forward/v_gpu.bin", 0
    scores_out_file db "tests/batched_attention_forward/scores_gpu.bin", 0
    masked_out_file db "tests/batched_attention_forward/masked_gpu.bin", 0
    probs_out_file db "tests/batched_attention_forward/probs_gpu.bin", 0
    attn_out_file db "tests/batched_attention_forward/attn_gpu.bin", 0
    out_out_file db "tests/batched_attention_forward/out_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 12
    d_ptrs resq 10
    fd resq 1
    h_out resb 4096

section .text
global _start

; slots: 0 qkv, 1 q, 2 k, 3 v, 4 scores, 5 masked, 6 probs, 7 attn, 8 out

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

    ALLOC_COPY 0, qkv_in, QKV_BYTES
    ALLOC_EMPTY 8, Q_BYTES
    ALLOC_EMPTY 16, Q_BYTES
    ALLOC_EMPTY 24, Q_BYTES
    ALLOC_EMPTY 32, SCORE_BYTES
    ALLOC_EMPTY 40, SCORE_BYTES
    ALLOC_EMPTY 48, SCORE_BYTES
    ALLOC_EMPTY 56, Q_BYTES
    ALLOC_EMPTY 64, OUT_BYTES

    ; q,k,v = qkv_split_batch(qkv)
    GET_FUNC qkv_name
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 16
    SET_PTR_ARG 24, 24
    PUSH_ARG 56, HEAD_DIM
    PUSH_ARG 48, HEADS
    PUSH_ARG 40, SEQ_LEN
    PUSH_ARG 32, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV q_out_file, 8, Q_BYTES
    DUMP_DEV k_out_file, 16, Q_BYTES
    DUMP_DEV v_out_file, 24, Q_BYTES

    ; scores = q @ k^T
    GET_FUNC bqk_name
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 32
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV scores_out_file, 32, SCORE_BYTES

    ; masked = causal_mask_scale_batch(scores)
    GET_FUNC cms_name
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 40
    mov eax, 0x3f000000
    PUSH_ARG 40, rax
    PUSH_ARG 32, HEADS
    PUSH_ARG 24, SEQ_LEN
    PUSH_ARG 16, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 24
    DUMP_DEV masked_out_file, 40, SCORE_BYTES

    ; probs = softmax(masked rows)
    GET_FUNC softmax_name
    SET_PTR_ARG 0, 40
    SET_PTR_ARG 8, 48
    PUSH_ARG 24, SEQ_LEN
    PUSH_ARG 16, BATCH * HEADS * SEQ_LEN
    LAUNCH_GRID3 BATCH * HEADS * SEQ_LEN, 1, 1, THREADS, 16
    DUMP_DEV probs_out_file, 48, SCORE_BYTES

    ; attn = probs @ v
    GET_FUNC bsv_name
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 56
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, SEQ_LEN
    PUSH_ARG 24, BATCH
    LAUNCH_GRID3 BATCH * HEADS, SEQ_LEN, 1, THREADS, 32
    DUMP_DEV attn_out_file, 56, Q_BYTES

    ; out = transpose_out_batch(attn)
    GET_FUNC trans_name
    SET_PTR_ARG 0, 56
    SET_PTR_ARG 8, 64
    PUSH_ARG 40, HEAD_DIM
    PUSH_ARG 32, HEADS
    PUSH_ARG 24, SEQ_LEN
    PUSH_ARG 16, BATCH
    LAUNCH_GRID3 BATCH * SEQ_LEN, HEADS, 1, THREADS, 24
    DUMP_DEV out_out_file, 64, OUT_BYTES

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    mov rdi, 0
    call sys_exit
