%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close

; Standalone check that attention_scores_f32_tiled / attention_value_f32_tiled
; reproduce the naive kernels bit-for-bit. Dims are chosen so partial tiles,
; partial head-dim chunks, causal-masked tiles and window-masked tiles all run.

%define ROWS 37
%define HEADS 3
%define HEAD_DIM 40
%define WINDOW 13
%define SCALE_BITS 0x3E21E89B          ; 1/sqrt(40) as f32

%define QKV_BYTES (ROWS * HEADS * HEAD_DIM * 4)
%define SCORE_BYTES (HEADS * ROWS * ROWS * 4)
%define SCORE_VALUES (HEADS * ROWS * ROWS)
%define OUT_VALUES (ROWS * HEADS * HEAD_DIM)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    scores_name db "attention_scores_f32", 0
    scores_tiled_name db "attention_scores_f32_tiled", 0
    value_name db "attention_value_f32", 0
    value_tiled_name db "attention_value_f32_tiled", 0

    q_in incbin "tests/golden/attn_tiled_Q.bin"
    k_in incbin "tests/golden/attn_tiled_K.bin"
    v_in incbin "tests/golden/attn_tiled_V.bin"
    p_in incbin "tests/golden/attn_tiled_P.bin"

    scores_naive_file db "tests/golden/attn_tiled_scores_naive.bin", 0
    scores_tiled_file db "tests/golden/attn_tiled_scores_tiled.bin", 0
    value_naive_file db "tests/golden/attn_tiled_value_naive.bin", 0
    value_tiled_file db "tests/golden/attn_tiled_value_tiled.bin", 0
    dprobs_name db "attention_value_backward_probs_f32", 0
    dprobs_tiled_name db "attention_value_backward_probs_f32_tiled", 0
    dprobs_naive_file db "tests/golden/attn_tiled_dprobs_naive.bin", 0
    dprobs_tiled_file db "tests/golden/attn_tiled_dprobs_tiled.bin", 0
    dq_name db "attention_scores_backward_q_f32", 0
    dk_name db "attention_scores_backward_k_f32", 0
    dv_name db "attention_value_backward_v_f32", 0
    colreduce_name db "attention_backward_colreduce_f32_tiled", 0
    dq_naive_file db "tests/golden/attn_tiled_dq_naive.bin", 0
    dq_tiled_file db "tests/golden/attn_tiled_dq_tiled.bin", 0
    dk_naive_file db "tests/golden/attn_tiled_dk_naive.bin", 0
    dk_tiled_file db "tests/golden/attn_tiled_dk_tiled.bin", 0
    dv_naive_file db "tests/golden/attn_tiled_dv_naive.bin", 0
    dv_tiled_file db "tests/golden/attn_tiled_dv_tiled.bin", 0

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    fd resq 1
    d_q resq 1
    d_k resq 1
    d_v resq 1
    d_p resq 1
    d_scores resq 1
    d_out resq 1
    p_rows resd 1
    p_heads resd 1
    p_head_dim resd 1
    p_window resd 1
    p_scale resd 1
    p_out_values resd 1
    h_scores resb SCORE_BYTES
    h_out resb QKV_BYTES

section .text
global _start

; %1 = host buffer, %2 = device ptr cell, %3 = byte count, %4 = filename
%macro DUMP 4
    lea rdi, [%1]
    mov rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_dtoh
    mov rdi, %4
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%1]
    mov rdx, %3
    call sys_write
    mov rdi, [fd]
    call sys_close
%endmacro

; %1 = grid.x, %2 = grid.y, %3 = grid.z, %4 = block.x
%macro LAUNCH 4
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
    call cuda_ctx_synchronize
%endmacro

; %1 = device ptr cell, %2 = byte count, %3 = host source
%macro UPLOAD 3
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
    mov rdi, [%1]
    lea rsi, [%3]
    mov rdx, %2
    call cuda_memcpy_htod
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

    UPLOAD d_q, QKV_BYTES, q_in
    UPLOAD d_k, QKV_BYTES, k_in
    UPLOAD d_v, QKV_BYTES, v_in
    UPLOAD d_p, SCORE_BYTES, p_in
    lea rdi, [d_scores]
    mov rsi, SCORE_BYTES
    call cuda_mem_alloc
    lea rdi, [d_out]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_head_dim], HEAD_DIM
    mov dword [p_window], WINDOW
    mov dword [p_scale], SCALE_BITS
    mov dword [p_out_values], OUT_VALUES

    ; ---- scores: Q, K, Scores, rows, heads, head_dim, window, scale
    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_head_dim]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_window]
    mov [kernel_args + 6 * 8], rax
    lea rax, [p_scale]
    mov [kernel_args + 7 * 8], rax

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [scores_name]
    call cuda_module_get_function
    LAUNCH (SCORE_VALUES + 31) / 32, 1, 1, 32
    DUMP h_scores, d_scores, SCORE_BYTES, scores_naive_file

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [scores_tiled_name]
    call cuda_module_get_function
    LAUNCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256
    DUMP h_scores, d_scores, SCORE_BYTES, scores_tiled_file

    ; ---- value: Probs, V, Out, rows, heads, head_dim, N
    lea rax, [d_p]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_v]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_out]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_head_dim]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_out_values]
    mov [kernel_args + 6 * 8], rax

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [value_name]
    call cuda_module_get_function
    LAUNCH (OUT_VALUES + 255) / 256, 1, 1, 256
    DUMP h_out, d_out, QKV_BYTES, value_naive_file

    lea rax, [p_window]
    mov [kernel_args + 7 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [value_tiled_name]
    call cuda_module_get_function
    LAUNCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256
    DUMP h_out, d_out, QKV_BYTES, value_tiled_file

    ; ---- dProbs backward: d_out (reuse Q), V, d_probs, rows, heads, head_dim, N, window
    mov dword [p_out_values], SCORE_VALUES
    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_v]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_head_dim]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_out_values]
    mov [kernel_args + 6 * 8], rax

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [dprobs_name]
    call cuda_module_get_function
    LAUNCH (SCORE_VALUES + 255) / 256, 1, 1, 256
    DUMP h_scores, d_scores, SCORE_BYTES, dprobs_naive_file

    lea rax, [p_window]
    mov [kernel_args + 7 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [dprobs_tiled_name]
    call cuda_module_get_function
    LAUNCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256
    DUMP h_scores, d_scores, SCORE_BYTES, dprobs_tiled_file

    ; ---- backward reductions. d_p (masked-zero probs) doubles as d_scores.
    ; dQ reduces the 2nd index -> attention_value_f32_tiled's exact shape.
    ; dK / dV reduce the 1st index -> attention_backward_colreduce_f32_tiled.
    mov dword [p_out_values], OUT_VALUES
    lea rax, [d_p]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_out]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_head_dim]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_out_values]
    mov [kernel_args + 6 * 8], rax

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [dq_name]
    call cuda_module_get_function
    LAUNCH (OUT_VALUES + 255) / 256, 1, 1, 256
    DUMP h_out, d_out, QKV_BYTES, dq_naive_file

    lea rax, [p_window]
    mov [kernel_args + 7 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [value_tiled_name]
    call cuda_module_get_function
    LAUNCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256
    DUMP h_out, d_out, QKV_BYTES, dq_tiled_file

    ; dK: W = d_p, X = Q
    lea rax, [d_q]
    mov [kernel_args + 1 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [dk_name]
    call cuda_module_get_function
    LAUNCH (OUT_VALUES + 255) / 256, 1, 1, 256
    DUMP h_out, d_out, QKV_BYTES, dk_naive_file

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [colreduce_name]
    call cuda_module_get_function
    LAUNCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256
    DUMP h_out, d_out, QKV_BYTES, dk_tiled_file

    ; dV: W = d_p, X = V
    lea rax, [d_v]
    mov [kernel_args + 1 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [dv_name]
    call cuda_module_get_function
    LAUNCH (OUT_VALUES + 255) / 256, 1, 1, 256
    DUMP h_out, d_out, QKV_BYTES, dv_naive_file

    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [colreduce_name]
    call cuda_module_get_function
    LAUNCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256
    DUMP h_out, d_out, QKV_BYTES, dv_tiled_file

    mov rdi, 0
    call sys_exit
