%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; Does a bigger matmul M actually buy efficiency? Times the f32 and bf16 tiled
; matmuls at the d24 layer shape (K = N = 1536) for M = 2048 (one 2048-token
; sequence, what the runtime does today) and M = 32768 (device_batch_size = 16
; sequences, what nanochat does). Same FLOPs per row either way, so the number to
; compare is ns per row.

%define ITERS 10
%define M_SMALL 2048
%define M_BIG 32768
%define KDIM 1536
%define NDIM 1536

%define A_BYTES (M_BIG * KDIM * 4)
%define A_BF16_BYTES (M_BIG * KDIM * 2)
%define B_BYTES (NDIM * KDIM * 4)
%define B_BF16_BYTES (NDIM * KDIM * 2)
%define C_BYTES (M_BIG * NDIM * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    f32_name db "matmul_transb_tiled64", 0
    mma_name db "matmul_transb_mma_tiled", 0

    msg_f32_small db "f32_tiled64   M=2048  ns: ", 0
    msg_f32_big   db "f32_tiled64   M=32768 ns: ", 0
    msg_mma_small db "bf16_mma_tiled M=2048  ns: ", 0
    msg_mma_big   db "bf16_mma_tiled M=32768 ns: ", 0

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    ts0 resq 2
    ts1 resq 2
    d_a resq 1
    d_b resq 1
    d_c resq 1
    d_a_bf16 resq 1
    d_b_bf16 resq 1
    p_m resd 1
    p_k resd 1
    p_n resd 1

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

; %1 = grid.x, %2 = grid.y, %3 = block.x, %4 = block.y, %5 = label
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

    ALLOC_ZERO d_a, A_BYTES
    ALLOC_ZERO d_b, B_BYTES
    ALLOC_ZERO d_c, C_BYTES
    ALLOC_ZERO d_a_bf16, A_BF16_BYTES
    ALLOC_ZERO d_b_bf16, B_BF16_BYTES

    mov dword [p_k], KDIM
    mov dword [p_n], NDIM
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_n]
    mov [kernel_args + 5 * 8], rax

    BIND f32_name
    mov dword [p_m], M_SMALL
    BENCH (NDIM + 63) / 64, (M_SMALL + 63) / 64, 16, 16, msg_f32_small
    mov dword [p_m], M_BIG
    BENCH (NDIM + 63) / 64, (M_BIG + 63) / 64, 16, 16, msg_f32_big

    lea rax, [d_a_bf16]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b_bf16]
    mov [kernel_args + 1 * 8], rax
    BIND mma_name
    mov dword [p_m], M_SMALL
    BENCH (NDIM + 63) / 64, (M_SMALL + 63) / 64, 128, 1, msg_mma_small
    mov dword [p_m], M_BIG
    BENCH (NDIM + 63) / 64, (M_BIG + 63) / 64, 128, 1, msg_mma_big

    mov rdi, 0
    call sys_exit

; launches [cu_func] ITERS times with grid (r14,r15,1) block (r13,r12,1)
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
