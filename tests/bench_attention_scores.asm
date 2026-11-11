%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; attention_scores_f32_tiled vs attention_scores_mma at the real d24 seq2048 shape,
; including the causal tile skip both kernels perform. Device buffers are zeroed;
; the work done (and skipped) is identical either way.

%define ROWS 2048
%define HEADS 12
%define HEAD_DIM 128
%define WINDOW 2048
%define SCALE_BITS 0x3DB504F3          ; 1/sqrt(128)

%define QK_VALUES (ROWS * HEADS * HEAD_DIM)
%define QK32_BYTES (QK_VALUES * 4)
%define QK16_BYTES (QK_VALUES * 2)
%define S_BYTES (HEADS * ROWS * ROWS * 4)
%define ITERS 10

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    f32_name db "attention_scores_f32_tiled", 0
    mma_name db "attention_scores_mma", 0
    hdr db "--- attention scores, rows=2048 heads=12 head_dim=128, causal ---", 10
    hdr_len equ $ - hdr
    m_f32 db "  attention_scores_f32_tiled ns: "
    m_f32_len equ $ - m_f32
    m_mma db "  attention_scores_mma       ns: "
    m_mma_len equ $ - m_mma
    scale_val dd SCALE_BITS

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
    d_s resq 1
    p_rows resd 1
    p_heads resd 1
    p_hd resd 1
    p_win resd 1
    p_scale resd 1

section .text
global _start

%macro BIND 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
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

    lea rdi, [hdr]
    mov rsi, hdr_len
    call sys_print

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_hd], HEAD_DIM
    mov dword [p_win], WINDOW
    mov eax, [scale_val]
    mov [p_scale], eax

    ALLOC_ZERO d_s, S_BYTES

    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_s]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_hd]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_win]
    mov [kernel_args + 6 * 8], rax
    lea rax, [p_scale]
    mov [kernel_args + 7 * 8], rax

    ALLOC_ZERO d_q, QK32_BYTES
    ALLOC_ZERO d_k, QK32_BYTES
    BIND f32_name
    mov r14, (ROWS + 31) / 32
    mov r15, (ROWS + 31) / 32
    mov r12, 256
    call bench_kernel
    lea rdi, [m_f32]
    mov rsi, m_f32_len
    call print_elapsed
    mov rdi, [d_q]
    call cuda_mem_free
    mov rdi, [d_k]
    call cuda_mem_free

    ALLOC_ZERO d_q, QK16_BYTES
    ALLOC_ZERO d_k, QK16_BYTES
    BIND mma_name
    mov r14, (ROWS + 63) / 64
    mov r15, (ROWS + 63) / 64
    mov r12, 128
    call bench_kernel
    lea rdi, [m_mma]
    mov rsi, m_mma_len
    call print_elapsed

    xor rdi, rdi
    call sys_exit

; bench_kernel: r14 = grid.x, r15 = grid.y, r12 = block.x
bench_kernel:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, HEADS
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
    call cuda_ctx_synchronize

    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov r13, ITERS
.loop:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, HEADS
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
    dec r13
    jnz .loop
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ret

print_elapsed:
    call sys_print
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, 1000000000
    mov rdx, [ts1 + 8]
    sub rdx, [ts0 + 8]
    add rax, rdx
    xor rdx, rdx
    mov rcx, ITERS
    div rcx
    mov rdi, rax
    call print_uint
    ret
