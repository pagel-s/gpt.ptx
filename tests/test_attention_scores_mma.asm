%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print
extern sys_clock_gettime
extern print_uint

; attention_scores_mma vs attention_scores_f32_tiled.
;
; This one is NOT bit-exact: the dot product moves to bf16 wmma, so accumulation
; order and input precision both change. What MUST match exactly is the mask -- an
; entry is -inf in one kernel iff it is -inf in the other. The checker enforces
; that, then applies a tolerance to the finite entries.
;
; Shape mirrors d24 (head_dim 128) at a size that fits a 16GB card.

%define ROWS 256
%define HEADS 4
%define HEAD_DIM 128
%define WINDOW 1024                     ; >= ROWS -> causal only, no window clipping
%define SCALE_BITS 0x3DB504F3           ; 1/sqrt(128) = 0.08838835

%define QK_VALUES (ROWS * HEADS * HEAD_DIM)
%define QK32_BYTES (QK_VALUES * 4)
%define QK16_BYTES (QK_VALUES * 2)
%define S_BYTES (HEADS * ROWS * ROWS * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    f32_name db "attention_scores_f32_tiled", 0
    mma_name db "attention_scores_mma", 0
    cvt_name db "f32_to_bf16", 0
    q_in incbin "tests/golden/attn_mma_Q.bin"
    k_in incbin "tests/golden/attn_mma_K.bin"
    ref_file db "tests/golden/attn_mma_ref.bin", 0
    out_file db "tests/golden/attn_mma_out.bin", 0
    scale_val dd SCALE_BITS
    msg_done db "attention_scores_mma: both kernels ran", 10
    msg_done_len equ $ - msg_done

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    fd resq 1
    d_q resq 1
    d_k resq 1
    d_qb resq 1
    d_kb resq 1
    d_s resq 1
    p_rows resd 1
    p_heads resd 1
    p_hd resd 1
    p_win resd 1
    p_scale resd 1
    p_count resd 1
    h_out resb S_BYTES

section .text
global _start

%macro BIND 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
%endmacro

; LAUNCH gx, gy, gz, bx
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

%macro UPLOAD 3
    lea rdi, [%1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [%1]
    lea rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_htod
%endmacro

%macro DUMP 1
    lea rdi, [h_out]
    mov rsi, [d_s]
    mov rdx, S_BYTES
    call cuda_memcpy_dtoh
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, S_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close
%endmacro

; CONVERT src, dst, count_bytes_unused
%macro CONVERT 2
    lea rax, [%1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [%2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [p_count]
    mov [kernel_args + 2 * 8], rax
    BIND cvt_name
    LAUNCH (QK_VALUES + 255) / 256, 1, 1, 256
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

    UPLOAD d_q, q_in, QK32_BYTES
    UPLOAD d_k, k_in, QK32_BYTES
    lea rdi, [d_qb]
    mov rsi, QK16_BYTES
    call cuda_mem_alloc
    lea rdi, [d_kb]
    mov rsi, QK16_BYTES
    call cuda_mem_alloc
    lea rdi, [d_s]
    mov rsi, S_BYTES
    call cuda_mem_alloc

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_hd], HEAD_DIM
    mov dword [p_win], WINDOW
    mov eax, [scale_val]
    mov [p_scale], eax
    mov dword [p_count], QK_VALUES

    ; ---- reference: f32 tiled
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
    BIND f32_name
    LAUNCH (ROWS + 31) / 32, (ROWS + 31) / 32, HEADS, 256
    DUMP ref_file

    ; ---- candidate: bf16 wmma
    CONVERT d_q, d_qb
    CONVERT d_k, d_kb

    lea rax, [d_qb]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_kb]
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
    BIND mma_name
    LAUNCH (ROWS + 63) / 64, (ROWS + 63) / 64, HEADS, 128
    DUMP out_file

    lea rdi, [msg_done]
    mov rsi, msg_done_len
    call sys_print
    xor rdi, rdi
    call sys_exit
