%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_clock_gettime
extern sys_print
extern print_uint

; Benchmark: C[M,N] = A[M,K] @ B[N,K]^T at M=1024 K=768 N=3072 (a seq1024 MLP
; matmul), timing matmul_transb (f32 tiled), matmul_transb_bf16 (scalar bf16),
; and matmul_transb_mma (tensor-core bf16). ITERS launches each, synced, and
; prints total elapsed nanoseconds for the launch loop.

%define BM_M 1024
%define BM_K 768
%define BM_N 3072
%define ITERS 200
%define A_F32 (BM_M * BM_K * 4)
%define B_F32 (BM_N * BM_K * 4)
%define A_BF16 (BM_M * BM_K * 2)
%define B_BF16 (BM_N * BM_K * 2)
%define C_BYTES (BM_M * BM_N * 4)
%define DC_BF16 (BM_M * BM_N * 2)
%define DA_BYTES (BM_M * BM_K * 4)
%define DB_BYTES (BM_N * BM_K * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    name_f32 db "matmul_transb", 0
    name_bf16 db "matmul_transb_bf16", 0
    name_mma db "matmul_transb_mma", 0
    name_strip db "matmul_transb_mma_strip", 0
    name_bwd_a db "matmul_transb_mma_backward_a", 0
    name_bwd_b db "matmul_transb_mma_backward_b", 0
    name_bwd_a_tiled db "matmul_transb_mma_backward_a_tiled", 0
    name_bwd_b_tiled db "matmul_transb_mma_backward_b_tiled", 0
    msg_f32 db "f32_tiled_ns="
    msg_f32_len equ $ - msg_f32
    msg_bf16 db "bf16_scalar_ns="
    msg_bf16_len equ $ - msg_bf16
    msg_mma db "bf16_mma_ns="
    msg_mma_len equ $ - msg_mma
    msg_strip db "bf16_mma_strip_ns="
    msg_strip_len equ $ - msg_strip
    name_tiled db "matmul_transb_mma_tiled", 0
    msg_tiled db "bf16_mma_tiled_ns="
    msg_tiled_len equ $ - msg_tiled
    msg_bwd_a db "bf16_mma_backward_a_ns="
    msg_bwd_a_len equ $ - msg_bwd_a
    msg_bwd_b db "bf16_mma_backward_b_ns="
    msg_bwd_b_len equ $ - msg_bwd_b
    msg_bwd_a_tiled db "bf16_mma_backward_a_tiled_ns="
    msg_bwd_a_tiled_len equ $ - msg_bwd_a_tiled
    msg_bwd_b_tiled db "bf16_mma_backward_b_tiled_ns="
    msg_bwd_b_tiled_len equ $ - msg_bwd_b_tiled

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    d_a resq 1
    d_b resq 1
    d_c resq 1
    d_dc resq 1
    d_da resq 1
    d_db resq 1
    dim_m resd 1
    dim_k resd 1
    dim_n resd 1
    ts0 resq 2
    ts1 resq 2

section .text
global _start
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

    ; largest allocation covers either layout
    lea rdi, [d_a]
    mov rsi, A_F32
    call cuda_mem_alloc
    lea rdi, [d_b]
    mov rsi, B_F32
    call cuda_mem_alloc
    lea rdi, [d_c]
    mov rsi, C_BYTES
    call cuda_mem_alloc
    lea rdi, [d_dc]
    mov rsi, DC_BF16
    call cuda_mem_alloc
    lea rdi, [d_da]
    mov rsi, DA_BYTES
    call cuda_mem_alloc
    lea rdi, [d_db]
    mov rsi, DB_BYTES
    call cuda_mem_alloc

    mov dword [dim_m], BM_M
    mov dword [dim_k], BM_K
    mov dword [dim_n], BM_N
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 5 * 8], rax

    ; --- f32 tiled: 16x16 blocks, grid (N/16, M/16) ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_f32]
    call cuda_module_get_function
    mov r14, (BM_N + 15) / 16
    mov r15, (BM_M + 15) / 16
    mov r13, 16
    mov r12, 16
    call bench_kernel
    lea rdi, [msg_f32]
    mov rsi, msg_f32_len
    call print_elapsed

    ; --- bf16 scalar: same 16x16 tiling ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_bf16]
    call cuda_module_get_function
    mov r14, (BM_N + 15) / 16
    mov r15, (BM_M + 15) / 16
    mov r13, 16
    mov r12, 16
    call bench_kernel
    lea rdi, [msg_bf16]
    mov rsi, msg_bf16_len
    call print_elapsed

    ; --- bf16 tensor-core: warp per 16x16 tile, block (32,1) ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_mma]
    call cuda_module_get_function
    mov r14, (BM_N + 15) / 16
    mov r15, (BM_M + 15) / 16
    mov r13, 32
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_mma]
    mov rsi, msg_mma_len
    call print_elapsed

    ; --- bf16 tensor-core A-stationary strip: warp per 16x64 tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_strip]
    call cuda_module_get_function
    mov r14, (BM_N + 63) / 64
    mov r15, (BM_M + 15) / 16
    mov r13, 32
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_strip]
    mov rsi, msg_strip_len
    call print_elapsed

    ; --- bf16 tensor-core smem-tiled: 128-thread block per 64x64 tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_tiled]
    call cuda_module_get_function
    mov r14, (BM_N + 63) / 64
    mov r15, (BM_M + 63) / 64
    mov r13, 128
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_tiled]
    mov rsi, msg_tiled_len
    call print_elapsed

    ; --- bf16 tensor-core backward_a: dA[M,K] = dC[M,N] @ B[N,K] ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_bwd_a]
    call cuda_module_get_function
    lea rax, [d_dc]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_da]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 5 * 8], rax
    mov r14, (BM_K + 15) / 16
    mov r15, (BM_M + 15) / 16
    mov r13, 32
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_bwd_a]
    mov rsi, msg_bwd_a_len
    call print_elapsed

    ; --- bf16 tensor-core backward_a smem-tiled: 128-thread block per 64x64 tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_bwd_a_tiled]
    call cuda_module_get_function
    mov r14, (BM_K + 63) / 64
    mov r15, (BM_M + 63) / 64
    mov r13, 128
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_bwd_a_tiled]
    mov rsi, msg_bwd_a_tiled_len
    call print_elapsed

    ; --- bf16 tensor-core backward_b: dB[N,K] = dC^T[N,M] @ A[M,K] ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_bwd_b]
    call cuda_module_get_function
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_dc]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_db]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 5 * 8], rax
    mov r14, (BM_K + 15) / 16
    mov r15, (BM_N + 15) / 16
    mov r13, 32
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_bwd_b]
    mov rsi, msg_bwd_b_len
    call print_elapsed

    ; --- bf16 tensor-core backward_b smem-tiled: 128-thread block per 64x64 tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [name_bwd_b_tiled]
    call cuda_module_get_function
    mov r14, (BM_K + 63) / 64
    mov r15, (BM_N + 63) / 64
    mov r13, 128
    mov r12, 1
    call bench_kernel
    lea rdi, [msg_bwd_b_tiled]
    mov rsi, msg_bwd_b_tiled_len
    call print_elapsed

    mov rdi, 0
    call sys_exit

; launches [cu_func] ITERS times with grid (r14,r15,1) block (r13,r12,1),
; timing the synced loop into ts0..ts1
bench_kernel:
    push r12
    push r13
    push r14
    push r15
    call cuda_ctx_synchronize
    mov rdi, 1                  ; CLOCK_MONOTONIC
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.loop:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, r13
    mov r9, r12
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

; prints [rdi label / rsi len] then elapsed ns (ts1 - ts0); print_uint
; already appends a newline
print_elapsed:
    call sys_print             ; rdi=ptr, rsi=len
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, 1000000000
    mov rcx, [ts1 + 8]
    sub rcx, [ts0 + 8]
    add rax, rcx
    mov rdi, rax
    call print_uint
    ret
