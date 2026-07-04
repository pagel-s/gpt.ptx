%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

%define HEADS 12
%define HEAD_DIM 128
%define CONTEXT_LEN 2
%define POSITION 1
%define TOKEN_ELEMS (HEADS * HEAD_DIM)
%define CACHE_ELEMS (CONTEXT_LEN * HEADS * HEAD_DIM)
%define TOKEN_BYTES (TOKEN_ELEMS * 4)
%define CACHE_BYTES (CACHE_ELEMS * 4)
%define THREADS 64

section .data
    msg_ok db "KV cache decode wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    append_name db "kv_cache_append_f32", 0
    decode_name db "kv_cache_decode_attention_f32", 0

    q_in incbin "tests/kv_cache_decode/q.bin"
    k_in incbin "tests/kv_cache_decode/k_in.bin"
    v_in incbin "tests/kv_cache_decode/v_in.bin"
    k_cache_initial incbin "tests/kv_cache_decode/k_cache_initial.bin"
    v_cache_initial incbin "tests/kv_cache_decode/v_cache_initial.bin"

    k_cache_out_file db "tests/kv_cache_decode/k_cache_gpu.bin", 0
    v_cache_out_file db "tests/kv_cache_decode/v_cache_gpu.bin", 0
    out_out_file db "tests/kv_cache_decode/out_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 12
    d_ptrs resq 8
    fd resq 1
    h_out resb 16384

section .text
global _start

; slots: 0 q, 1 k_in, 2 v_in, 3 k_cache, 4 v_cache, 5 out

%macro GET_FUNC 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
%endmacro

%macro ALLOC_COPY 3
    lea rdi, [d_ptrs + %1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [d_ptrs + %1]
    lea rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_htod
%endmacro

%macro ALLOC_EMPTY 2
    lea rdi, [d_ptrs + %1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

%macro SET_PTR_ARG 2
    lea rax, [d_ptrs + %2]
    mov [kernel_args + %1], rax
%endmacro

%macro PUSH_ARG 2
    push %2
    mov rax, rsp
    mov [kernel_args + %1], rax
%endmacro

%macro LAUNCH_GRID1 3
    mov rdi, [cu_func]
    mov rsi, %1
    mov rdx, 1
    mov rcx, 1
    mov r8, %2
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %3
    call cuda_ctx_synchronize
%endmacro

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    mov rdi, [fd]
    call sys_close
%endmacro

%macro DUMP_DEV 3
    lea rdi, [h_out]
    mov rsi, [d_ptrs + %2]
    mov rdx, %3
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, h_out, %3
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

    ALLOC_COPY 0, q_in, TOKEN_BYTES
    ALLOC_COPY 8, k_in, TOKEN_BYTES
    ALLOC_COPY 16, v_in, TOKEN_BYTES
    ALLOC_COPY 24, k_cache_initial, CACHE_BYTES
    ALLOC_COPY 32, v_cache_initial, CACHE_BYTES
    ALLOC_EMPTY 40, TOKEN_BYTES

    ; append K/V at POSITION.
    GET_FUNC append_name
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 24
    SET_PTR_ARG 24, 32
    PUSH_ARG 56, TOKEN_ELEMS
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, POSITION
    LAUNCH_GRID1 ((TOKEN_ELEMS + THREADS - 1) / THREADS), THREADS, 32
    DUMP_DEV k_cache_out_file, 24, CACHE_BYTES
    DUMP_DEV v_cache_out_file, 32, CACHE_BYTES

    ; decode current Q against the full cache prefix.
    GET_FUNC decode_name
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 32
    SET_PTR_ARG 24, 40
    PUSH_ARG 64, TOKEN_ELEMS
    mov eax, 0x3db504f3
    PUSH_ARG 56, rax
    PUSH_ARG 48, HEAD_DIM
    PUSH_ARG 40, HEADS
    PUSH_ARG 32, CONTEXT_LEN
    LAUNCH_GRID1 ((TOKEN_ELEMS + THREADS - 1) / THREADS), THREADS, 40
    DUMP_DEV out_out_file, 40, TOKEN_BYTES

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    mov rdi, 0
    call sys_exit
