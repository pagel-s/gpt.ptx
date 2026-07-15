%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

; Runs attention_flash_forward on the fixture and dumps flash_out.bin.
; Config MUST match tools/gen_flash_fixture.py / tools/check_flash.py.
%define ROWS 256
%define HEADS 4
%define HEAD_DIM 128
%define WINDOW 96
%define SCALE_BITS 0x3DB504F3            ; 1/sqrt(128)
%define QKV_VALUES (ROWS * HEADS * HEAD_DIM)
%define QKV_BYTES (QKV_VALUES * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    flash_name db "attention_flash_forward", 0
    q_in incbin "tests/golden/flash_Q.bin"
    k_in incbin "tests/golden/flash_K.bin"
    v_in incbin "tests/golden/flash_V.bin"
    out_file db "tests/golden/flash_out.bin", 0
    scale_val dd SCALE_BITS
    msg_done db "attention_flash_forward ran", 10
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
    d_v resq 1
    d_o resq 1
    p_rows resd 1
    p_heads resd 1
    p_hd resd 1
    p_win resd 1
    p_scale resd 1
    h_out resb QKV_BYTES

section .text
global _start

%macro UPLOAD 3
    lea rdi, [%1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [%1]
    lea rsi, [%2]
    mov rdx, %3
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

    UPLOAD d_q, q_in, QKV_BYTES
    UPLOAD d_k, k_in, QKV_BYTES
    UPLOAD d_v, v_in, QKV_BYTES
    lea rdi, [d_o]
    mov rsi, QKV_BYTES
    call cuda_mem_alloc

    mov dword [p_rows], ROWS
    mov dword [p_heads], HEADS
    mov dword [p_hd], HEAD_DIM
    mov dword [p_win], WINDOW
    mov eax, [scale_val]
    mov [p_scale], eax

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
    ; opt into >48KB dynamic shared, then grid = (ceil(ROWS/64), HEADS, 1), block 128
    mov rdi, [cu_func]
    mov rsi, 8
    mov rdx, 92160
    call cuda_func_set_attribute
    mov rdi, [cu_func]
    mov rsi, (ROWS + 63) / 64
    mov rdx, HEADS
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 92160
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_o]
    mov rdx, QKV_BYTES
    call cuda_memcpy_dtoh
    mov rdi, out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, QKV_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    mov rdi, msg_done
    mov rsi, msg_done_len
    call sys_print
    xor rdi, rdi
    call sys_exit
