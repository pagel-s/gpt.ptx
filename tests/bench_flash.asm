; Time attention_flash_forward at the d24 seq2048 attention shape, vs the current
; pipeline cost (attention_scores_mma_f32qk + softmax + attention_value_mma). Buffers
; are memset to 0 (timing is value-independent); ITERS synced launches, ns for each.
%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_module_load_data
extern cuda_module_get_function
extern cuda_mem_alloc
extern cuda_mem_set_d8
extern cuda_launch_kernel
extern cuda_func_set_attribute
extern cuda_ctx_synchronize
extern sys_exit
extern sys_clock_gettime
extern sys_print
extern print_uint

%define ROWS 2048
%define HEADS 12
%define HEAD_DIM 128
%define WINDOW 1024
%define SCALE_BITS 0x3DB504F3
%define ITERS 100
%define QKV_BYTES (ROWS * HEADS * HEAD_DIM * 4)
%define SCORE_BYTES (HEADS * ROWS * ROWS * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    flash_name db "attention_flash_forward", 0
    scores_name db "attention_scores_mma_f32qk", 0
    softmax_name db "softmax", 0
    value_name db "attention_value_mma", 0
    scale_val dd SCALE_BITS
    hdr db "--- flash vs scores+softmax+value @ 2048x12x128 win1024, 100 iters ---", 10
    hdr_len equ $ - hdr
    m_flash db "flash_ns          : "
    m_flash_len equ $ - m_flash
    m_scores db "scores_mma_ns     : "
    m_scores_len equ $ - m_scores
    m_soft db "softmax_ns        : "
    m_soft_len equ $ - m_soft
    m_value db "value_mma_ns      : "
    m_value_len equ $ - m_value

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    d_q resq 1
    d_k resq 1
    d_v resq 1
    d_o resq 1
    d_sc resq 1
    p_rows resd 1
    p_heads resd 1
    p_hd resd 1
    p_win resd 1
    p_scale resd 1
    p_hr resd 1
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

    ; alloc + zero Q,K,V,O and the scores buffer
    lea rdi, [d_q]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc
    lea rdi, [d_k]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc
    lea rdi, [d_v]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc
    lea rdi, [d_o]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc
    lea rdi, [d_sc]
    mov rsi, SCORE_BYTES
    call cuda_mem_alloc
    mov rdi, [d_q]
    xor rsi, rsi
    mov rdx, QKV_BYTES
    call cuda_mem_set_d8
    mov rdi, [d_k]
    xor rsi, rsi
    mov rdx, QKV_BYTES
    call cuda_mem_set_d8
    mov rdi, [d_v]
    xor rsi, rsi
    mov rdx, QKV_BYTES
    call cuda_mem_set_d8

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_hd], HEAD_DIM
    mov dword [p_win], WINDOW
    mov eax, [scale_val]
    mov [p_scale], eax
    mov dword [p_hr], HEADS * ROWS

    lea rdi, [hdr]
    mov rsi, hdr_len
    call sys_print

    ; ================= flash =================
    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_v]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_o]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_hd]
    mov [kernel_args + 6 * 8], rax
    lea rax, [p_win]
    mov [kernel_args + 7 * 8], rax
    lea rax, [p_scale]
    mov [kernel_args + 8 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [flash_name]
    call cuda_module_get_function
    mov rdi, [cu_func]
    mov rsi, 8
    mov rdx, 92160
    call cuda_func_set_attribute
    mov r14, (ROWS + 63) / 64
    mov r15, HEADS
    mov r13, 128
    call bench_current
    lea rdi, [m_flash]
    mov rsi, m_flash_len
    call print_elapsed

    ; ================= scores_mma_f32qk =================
    lea rax, [d_q]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_sc]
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
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [scores_name]
    call cuda_module_get_function
    mov r14, (ROWS + 63) / 64
    mov r15, (ROWS + 63) / 64
    mov r13, 128
    call bench_scores
    lea rdi, [m_scores]
    mov rsi, m_scores_len
    call print_elapsed

    ; ================= softmax =================
    lea rax, [d_sc]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_sc]
    mov [kernel_args + 1 * 8], rax
    lea rax, [p_hr]             ; R = heads*rows (one block per score row)
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [softmax_name]
    call cuda_module_get_function
    mov r14, HEADS * ROWS       ; grid = R rows (one block per row)
    mov r15, 1
    mov r13, 256
    call bench_softmax
    lea rdi, [m_soft]
    mov rsi, m_soft_len
    call print_elapsed

    ; ================= value_mma =================
    lea rax, [d_sc]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_v]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_o]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_heads]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_hd]
    mov [kernel_args + 5 * 8], rax
    lea rax, [p_rows]
    mov [kernel_args + 6 * 8], rax
    lea rax, [p_win]
    mov [kernel_args + 7 * 8], rax
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [value_name]
    call cuda_module_get_function
    mov r14, (HEAD_DIM + 63) / 64
    mov r15, (ROWS + 63) / 64
    mov r13, 128
    mov r12, HEADS
    call bench_value
    lea rdi, [m_value]
    mov rsi, m_value_len
    call print_elapsed

    xor rdi, rdi
    call sys_exit

; each timer: sync, t0, ITERS launches grid(r14,r15,gz) block(r13,..), sync, t1
bench_current:                  ; gz=1 by=1
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.l:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, r13
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 92160
    push 1
    call cuda_launch_kernel
    add rsp, 40
    dec rbx
    jnz .l
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ret
bench_scores:                   ; gz = HEADS
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.l:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, HEADS
    mov r8, r13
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
    jnz .l
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ret
bench_softmax:                  ; gy=1 gz=1
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.l:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, 1
    mov rcx, 1
    mov r8, r13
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
    jnz .l
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ret
bench_value:                    ; gz = r12 (HEADS)
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.l:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, r12
    mov r8, r13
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
    jnz .l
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
    mov rcx, [ts1 + 8]
    sub rcx, [ts0 + 8]
    add rax, rcx
    mov rdi, rax
    call print_uint
    ret
