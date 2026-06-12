%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

%define SEQ_LEN 4
%define STEPS 3
%define STREAM_BYTES 52
%define OUT_BYTES 48
%define STEP_BYTES 16

section .data
    msg_ok db "GPU token batch test wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    shift_kernel_name db "token_batch_shift", 0
    current_kernel_name db "token_batch_current", 0
    shard_in incbin "tests/token_batches/shard_i32.bin"
    tokens_out_file db "tests/token_batches/tokens_gpu.bin", 0
    targets_out_file db "tests/token_batches/targets_gpu.bin", 0
    tokens_step0_out_file db "tests/token_batches/tokens_step0_gpu.bin", 0
    targets_step0_out_file db "tests/token_batches/targets_step0_gpu.bin", 0
    tokens_step1_out_file db "tests/token_batches/tokens_step1_gpu.bin", 0
    targets_step1_out_file db "tests/token_batches/targets_step1_gpu.bin", 0
    tokens_step2_out_file db "tests/token_batches/tokens_step2_gpu.bin", 0
    targets_step2_out_file db "tests/token_batches/targets_step2_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_shift resq 1
    f_current resq 1
    d_shard resq 1
    d_tokens resq 1
    d_targets resq 1
    d_tokens_current resq 1
    d_targets_current resq 1
    kernel_args resq 8
    fd resq 1
    h_out resb OUT_BYTES

section .text
global _start

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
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
    mov rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, h_out, %3
%endmacro

%macro LAUNCH_BATCH 4
    lea rax, [d_shard]
    mov [kernel_args + 0], rax
    lea rax, [%2]
    mov [kernel_args + 8], rax
    lea rax, [%3]
    mov [kernel_args + 16], rax
    push %1
    mov rax, rsp
    mov [kernel_args + 24], rax
    push SEQ_LEN
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [%4]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, SEQ_LEN
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 16
    call cuda_ctx_synchronize
%endmacro

%macro LAUNCH_FLAT_STEP 1
    LAUNCH_BATCH %1, d_tokens, d_targets, f_shift
%endmacro

%macro LAUNCH_CURRENT_STEP 1
    LAUNCH_BATCH %1, d_tokens_current, d_targets_current, f_current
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

    lea rdi, [f_shift]
    mov rsi, [cu_module]
    lea rdx, [shift_kernel_name]
    call cuda_module_get_function

    lea rdi, [f_current]
    mov rsi, [cu_module]
    lea rdx, [current_kernel_name]
    call cuda_module_get_function

    lea rdi, [d_shard]
    mov rsi, STREAM_BYTES
    call cuda_mem_alloc
    lea rdi, [d_tokens]
    mov rsi, OUT_BYTES
    call cuda_mem_alloc
    lea rdi, [d_targets]
    mov rsi, OUT_BYTES
    call cuda_mem_alloc
    lea rdi, [d_tokens_current]
    mov rsi, STEP_BYTES
    call cuda_mem_alloc
    lea rdi, [d_targets_current]
    mov rsi, STEP_BYTES
    call cuda_mem_alloc

    mov rdi, [d_shard]
    lea rsi, [shard_in]
    mov rdx, STREAM_BYTES
    call cuda_memcpy_htod

    LAUNCH_FLAT_STEP 0
    LAUNCH_FLAT_STEP 1
    LAUNCH_FLAT_STEP 2

    DUMP_DEV tokens_out_file, d_tokens, OUT_BYTES
    DUMP_DEV targets_out_file, d_targets, OUT_BYTES

    LAUNCH_CURRENT_STEP 0
    DUMP_DEV tokens_step0_out_file, d_tokens_current, STEP_BYTES
    DUMP_DEV targets_step0_out_file, d_targets_current, STEP_BYTES

    LAUNCH_CURRENT_STEP 1
    DUMP_DEV tokens_step1_out_file, d_tokens_current, STEP_BYTES
    DUMP_DEV targets_step1_out_file, d_targets_current, STEP_BYTES

    LAUNCH_CURRENT_STEP 2
    DUMP_DEV tokens_step2_out_file, d_tokens_current, STEP_BYTES
    DUMP_DEV targets_step2_out_file, d_targets_current, STEP_BYTES

    mov rdi, [d_shard]
    call cuda_mem_free
    mov rdi, [d_tokens]
    call cuda_mem_free
    mov rdi, [d_targets]
    call cuda_mem_free
    mov rdi, [d_tokens_current]
    call cuda_mem_free
    mov rdi, [d_targets_current]
    call cuda_mem_free
    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    xor rdi, rdi
    call sys_exit
