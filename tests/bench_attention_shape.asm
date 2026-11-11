%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; Does bf16 wmma actually help at the ATTENTION scores shape?
;
; attention_scores computes, per head, S[rows,rows] = Q[rows,head_dim] @
; K[rows,head_dim]^T -- an NT matmul with a SHORT reduction (head_dim = 128),
; unlike the layer matmuls (K = 1536 / 6144) where wmma wins ~6x. A short K means
; less compute per byte of output, so the win may be much smaller. Measure before
; writing an attention_scores_mma kernel.
;
; matmul_transb_mma_tiled's contract is M,N % 16 == 0 and K % 64 == 0; head_dim
; 128 and rows 2048 both qualify, so it can run this shape as-is.

%define AM 2048          ; rows
%define AK 128           ; head_dim
%define AN 2048          ; rows
%define A32_BYTES (AM * AK * 4)
%define B32_BYTES (AN * AK * 4)
%define A16_BYTES (AM * AK * 2)
%define B16_BYTES (AN * AK * 2)
%define C_BYTES (AM * AN * 4)

; a layer matmul, for contrast: K = 1536
%define LM 2048
%define LK 1536
%define LN 1536
%define LA32_BYTES (LM * LK * 4)
%define LB32_BYTES (LN * LK * 4)
%define LA16_BYTES (LM * LK * 2)
%define LB16_BYTES (LN * LK * 2)
%define LC_BYTES (LM * LN * 4)

%define ITERS 10

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    t64_name db "matmul_transb_tiled64", 0
    t128_name db "matmul_transb_tiled128", 0
    mma_name db "matmul_transb_mma_tiled", 0

    hdr_attn db "--- attention scores shape: 2048 x 128 x 2048 (K = head_dim) ---", 10
    hdr_attn_len equ $ - hdr_attn
    hdr_layer db "--- layer matmul shape: 2048 x 1536 x 1536 ---", 10
    hdr_layer_len equ $ - hdr_layer

    m_t64 db "  matmul_transb_tiled64   ns: "
    m_t64_len equ $ - m_t64
    m_t128 db "  matmul_transb_tiled128  ns: "
    m_t128_len equ $ - m_t128
    m_mma db "  matmul_transb_mma_tiled ns: "
    m_mma_len equ $ - m_mma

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
    p_m resd 1
    p_k resd 1
    p_n resd 1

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

%macro FREE3 0
    mov rdi, [d_a]
    call cuda_mem_free
    mov rdi, [d_b]
    call cuda_mem_free
    mov rdi, [d_c]
    call cuda_mem_free
%endmacro

%macro BIND_ARGS 0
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
%endmacro

; RUN_F32 name, msg, msglen, gridx, gridy, blockx
%macro RUN 6
    BIND %1
    mov r14, %4
    mov r15, %5
    mov r12, %6
    call bench_kernel
    lea rdi, [%2]
    mov rsi, %3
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

    ; ================= attention scores shape =================
    lea rdi, [hdr_attn]
    mov rsi, hdr_attn_len
    call sys_print

    mov dword [p_m], AM
    mov dword [p_k], AK
    mov dword [p_n], AN

    ALLOC_ZERO d_a, A32_BYTES
    ALLOC_ZERO d_b, B32_BYTES
    ALLOC_ZERO d_c, C_BYTES
    BIND_ARGS
    RUN t64_name,  m_t64,  m_t64_len,  (AN + 63) / 64,   (AM + 63) / 64,   16
    RUN t128_name, m_t128, m_t128_len, (AN + 127) / 128, (AM + 127) / 128, 16
    FREE3

    ALLOC_ZERO d_a, A16_BYTES
    ALLOC_ZERO d_b, B16_BYTES
    ALLOC_ZERO d_c, C_BYTES
    BIND_ARGS
    RUN mma_name, m_mma, m_mma_len, (AN + 63) / 64, (AM + 63) / 64, 128
    FREE3

    ; ================= layer matmul shape =================
    lea rdi, [hdr_layer]
    mov rsi, hdr_layer_len
    call sys_print

    mov dword [p_m], LM
    mov dword [p_k], LK
    mov dword [p_n], LN

    ALLOC_ZERO d_a, LA32_BYTES
    ALLOC_ZERO d_b, LB32_BYTES
    ALLOC_ZERO d_c, LC_BYTES
    BIND_ARGS
    RUN t128_name, m_t128, m_t128_len, (LN + 127) / 128, (LM + 127) / 128, 16
    FREE3

    ALLOC_ZERO d_a, LA16_BYTES
    ALLOC_ZERO d_b, LB16_BYTES
    ALLOC_ZERO d_c, LC_BYTES
    BIND_ARGS
    RUN mma_name, m_mma, m_mma_len, (LN + 63) / 64, (LM + 63) / 64, 128
    FREE3

    xor rdi, rdi
    call sys_exit

; bench_kernel: r14 = grid.x, r15 = grid.y, r12 = block.x (block.y = 16 when r12 = 16)
bench_kernel:
    mov r10, 1
    cmp r12, 16
    jne .flat
    mov r10, 16
.flat:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, r12
    mov r9, r10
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
    mov r10, 1
    cmp r12, 16
    jne .flat2
    mov r10, 16
.flat2:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, r12
    mov r9, r10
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

; print_elapsed: rdi = label, rsi = len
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
