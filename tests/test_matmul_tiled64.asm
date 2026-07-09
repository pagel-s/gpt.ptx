%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print
extern sys_clock_gettime
extern print_uint

; matmul_transb_tiled64 must reproduce matmul_transb bit-for-bit. Correctness
; dims sit off the 16/64 tile boundaries with a short final k chunk; the
; benchmark then times both at a d24 layer shape.

%define MM 37
%define KK 70
%define NN 45
%define A_BYTES (MM * KK * 4)
%define B_BYTES (NN * KK * 4)
%define C_BYTES (MM * NN * 4)

%define BM 512
%define BK 1536
%define BN 1536
%define BA_BYTES (BM * BK * 4)
%define BB_BYTES (BN * BK * 4)
%define BC_BYTES (BM * BN * 4)
%define ITERS 20

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    naive_name db "matmul_transb", 0
    tiled_name db "matmul_transb_tiled64", 0
    a_in incbin "tests/golden/mtb64_A.bin"
    b_in incbin "tests/golden/mtb64_B.bin"
    naive_file db "tests/golden/mtb64_naive.bin", 0
    tiled_file db "tests/golden/mtb64_tiled.bin", 0
    msg_naive db "matmul_transb          512x1536x1536 ns: ", 0
    msg_tiled db "matmul_transb_tiled64  512x1536x1536 ns: ", 0

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    ts0 resq 2
    ts1 resq 2
    fd resq 1
    d_a resq 1
    d_b resq 1
    d_c resq 1
    p_m resd 1
    p_k resd 1
    p_n resd 1
    h_out resb C_BYTES

section .text
global _start

%macro BIND 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
%endmacro

%macro LAUNCH 4
    mov rdi, [cu_func]
    mov rsi, %1
    mov rdx, %2
    mov rcx, 1
    mov r8, %3
    mov r9, %4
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

%macro DUMP 1
    lea rdi, [h_out]
    mov rsi, [d_c]
    mov rdx, C_BYTES
    call cuda_memcpy_dtoh
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, C_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close
%endmacro

%macro ALLOC_ZERO 2
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
    mov rdi, [%1]
    xor rsi, rsi
    mov rdx, %2
    call cuda_mem_set_d8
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

    ; ---- correctness
    lea rdi, [d_a]
    mov rsi, A_BYTES
    call cuda_mem_alloc
    mov rdi, [d_a]
    lea rsi, [a_in]
    mov rdx, A_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_b]
    mov rsi, B_BYTES
    call cuda_mem_alloc
    mov rdi, [d_b]
    lea rsi, [b_in]
    mov rdx, B_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_c]
    mov rsi, C_BYTES
    call cuda_mem_alloc

    mov dword [p_m], MM
    mov dword [p_k], KK
    mov dword [p_n], NN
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

    BIND naive_name
    LAUNCH (NN + 15) / 16, (MM + 15) / 16, 16, 16
    DUMP naive_file

    BIND tiled_name
    LAUNCH (NN + 63) / 64, (MM + 63) / 64, 16, 16
    DUMP tiled_file

    mov rdi, [d_a]
    call cuda_mem_free
    mov rdi, [d_b]
    call cuda_mem_free
    mov rdi, [d_c]
    call cuda_mem_free

    ; ---- benchmark
    ALLOC_ZERO d_a, BA_BYTES
    ALLOC_ZERO d_b, BB_BYTES
    ALLOC_ZERO d_c, BC_BYTES
    mov dword [p_m], BM
    mov dword [p_k], BK
    mov dword [p_n], BN
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax

    BIND naive_name
    mov r14, (BN + 15) / 16
    mov r15, (BM + 15) / 16
    call bench_kernel
    lea rdi, [msg_naive]
    call print_elapsed

    BIND tiled_name
    mov r14, (BN + 63) / 64
    mov r15, (BM + 63) / 64
    call bench_kernel
    lea rdi, [msg_tiled]
    call print_elapsed

    mov rdi, 0
    call sys_exit

bench_kernel:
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
    mov r8, 16
    mov r9, 16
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
