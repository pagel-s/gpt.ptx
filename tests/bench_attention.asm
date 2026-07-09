%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; Throughput of the naive vs tiled f32 attention kernels at the d24 seq512
; geometry (rows=512, heads=12, head_dim=64). Both window regimes are timed:
; the SSSL pattern gives 18 of 24 layers a 128-token window.

%define ITERS 50
%define ROWS 512
%define HEADS 12
%define HEAD_DIM 64
%define SCALE_BITS 0x3E000000          ; 1/sqrt(64) = 0.125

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
    dprobs_name db "attention_value_backward_probs_f32", 0
    dprobs_tiled_name db "attention_value_backward_probs_f32_tiled", 0

    msg_s_full db "scores naive   window=512 ns: ", 0
    msg_st_full db "scores tiled   window=512 ns: ", 0
    msg_s_short db "scores naive   window=128 ns: ", 0
    msg_st_short db "scores tiled   window=128 ns: ", 0
    msg_v db "value  naive             ns: ", 0
    msg_vt_full db "value  tiled   window=512 ns: ", 0
    msg_vt_short db "value  tiled   window=128 ns: ", 0
    msg_dp db "dprobs naive             ns: ", 0
    msg_dpt_full db "dprobs tiled   window=512 ns: ", 0
    msg_dpt_short db "dprobs tiled   window=128 ns: ", 0

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    ts0 resq 2
    ts1 resq 2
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

section .text
global _start

%macro ALLOC_ZERO 2
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
    mov rdi, [%1]
    xor rsi, rsi
    mov rdx, %2
    call cuda_mem_set_d8
%endmacro

%macro BIND 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
%endmacro

; %1 = grid.x, %2 = grid.y, %3 = grid.z, %4 = block.x, %5 = label
%macro BENCH 5
    mov r14, %1
    mov r15, %2
    mov r13, %3
    mov r12, %4
    call bench_kernel
    lea rdi, [%5]
    call print_elapsed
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

    ALLOC_ZERO d_q, QKV_BYTES
    ALLOC_ZERO d_k, QKV_BYTES
    ALLOC_ZERO d_v, QKV_BYTES
    ALLOC_ZERO d_p, SCORE_BYTES
    ALLOC_ZERO d_scores, SCORE_BYTES
    ALLOC_ZERO d_out, QKV_BYTES

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_head_dim], HEAD_DIM
    mov dword [p_scale], SCALE_BITS
    mov dword [p_out_values], OUT_VALUES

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

    mov dword [p_window], ROWS
    BIND scores_name
    BENCH (SCORE_VALUES + 31) / 32, 1, 1, 32, msg_s_full
    BIND scores_tiled_name
    BENCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256, msg_st_full

    mov dword [p_window], 128
    BIND scores_name
    BENCH (SCORE_VALUES + 31) / 32, 1, 1, 32, msg_s_short
    BIND scores_tiled_name
    BENCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256, msg_st_short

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

    BIND value_name
    BENCH (OUT_VALUES + 255) / 256, 1, 1, 256, msg_v

    lea rax, [p_window]
    mov [kernel_args + 7 * 8], rax
    BIND value_tiled_name
    mov dword [p_window], ROWS
    BENCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256, msg_vt_full
    mov dword [p_window], 128
    BENCH (HEAD_DIM + 63) / 64, (ROWS + 15) / 16, HEADS, 256, msg_vt_short

    ; dprobs: d_out, V, d_probs, rows, heads, head_dim, N, window
    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_v]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_scores]
    mov [kernel_args + 2 * 8], rax
    mov dword [p_out_values], SCORE_VALUES
    lea rax, [p_out_values]
    mov [kernel_args + 6 * 8], rax
    BIND dprobs_name
    BENCH (SCORE_VALUES + 255) / 256, 1, 1, 256, msg_dp
    lea rax, [p_window]
    mov [kernel_args + 7 * 8], rax
    BIND dprobs_tiled_name
    mov dword [p_window], ROWS
    BENCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256, msg_dpt_full
    mov dword [p_window], 128
    BENCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256, msg_dpt_short

    mov rdi, 0
    call sys_exit

; launches [cu_func] ITERS times with grid (r14,r15,r13) block (r12,1,1)
bench_kernel:
    push r12
    push r13
    push r14
    push r15
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.loop:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, r13
    mov r8, r12
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    dec rbx
    jnz .loop
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; rdi = NUL-terminated label; prints it then elapsed ns for the last bench
print_elapsed:
    xor rax, rax
.len:
    cmp byte [rdi + rax], 0
    je .got
    inc rax
    jmp .len
.got:
    mov rsi, rax
    call sys_print
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, 1000000000
    mov rcx, [ts1 + 8]
    sub rcx, [ts0 + 8]
    add rax, rcx
    mov rdi, rax
    call print_uint
    ret
