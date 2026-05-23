%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

section .data
    msg_ok db "MLP training step wrote updated parameters", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    matmul_name db "naive_matmul", 0
    rowwise_add_name db "rowwise_add", 0
    gelu_name db "gelu", 0
    ce_name db "softmax_cross_entropy_grad", 0
    mba_name db "matmul_backward_a", 0
    mbb_name db "matmul_backward_b", 0
    rbg_name db "rowwise_bias_grad", 0
    gelu_bwd_name db "gelu_backward", 0
    sgd_name db "sgd_update", 0

    x_in incbin "tests/mlp_training/x.bin"
    w1_in incbin "tests/mlp_training/w1.bin"
    b1_in incbin "tests/mlp_training/b1.bin"
    w2_in incbin "tests/mlp_training/w2.bin"
    b2_in incbin "tests/mlp_training/b2.bin"
    targets_in incbin "tests/mlp_training/targets.bin"

    w1_out_file db "tests/mlp_training/w1_updated_gpu.bin", 0
    b1_out_file db "tests/mlp_training/b1_updated_gpu.bin", 0
    w2_out_file db "tests/mlp_training/w2_updated_gpu.bin", 0
    b2_out_file db "tests/mlp_training/b2_updated_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_matmul resq 1
    f_rowwise_add resq 1
    f_gelu resq 1
    f_ce resq 1
    f_mba resq 1
    f_mbb resq 1
    f_rbg resq 1
    f_gelu_bwd resq 1
    f_sgd resq 1
    kernel_args resq 8
    d_ptrs resq 24
    fd resq 1
    h_out resb 4096

section .text
global _start

; Device pointer slots:
; 0 x, 1 w1, 2 b1, 3 w2, 4 b2, 5 targets
; 6 z1, 7 a1, 8 logits, 9 dlogits
; 10 da1, 11 dz1, 12 dW2, 13 db2, 14 dW1, 15 db1

%macro GET_FUNC 2
    lea rdi, [%1]
    mov rsi, [cu_module]
    lea rdx, [%2]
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

%macro LAUNCH 7
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, 1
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
    add rsp, %5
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

    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_rowwise_add, rowwise_add_name
    GET_FUNC f_gelu, gelu_name
    GET_FUNC f_ce, ce_name
    GET_FUNC f_mba, mba_name
    GET_FUNC f_mbb, mbb_name
    GET_FUNC f_rbg, rbg_name
    GET_FUNC f_gelu_bwd, gelu_bwd_name
    GET_FUNC f_sgd, sgd_name

    ALLOC_COPY 0, x_in, 48
    ALLOC_COPY 8, w1_in, 80
    ALLOC_COPY 16, b1_in, 20
    ALLOC_COPY 24, w2_in, 120
    ALLOC_COPY 32, b2_in, 24
    ALLOC_COPY 40, targets_in, 12

    ALLOC_EMPTY 48, 60
    ALLOC_EMPTY 56, 60
    ALLOC_EMPTY 64, 72
    ALLOC_EMPTY 72, 72
    ALLOC_EMPTY 80, 60
    ALLOC_EMPTY 88, 60
    ALLOC_EMPTY 96, 120
    ALLOC_EMPTY 104, 24
    ALLOC_EMPTY 112, 80
    ALLOC_EMPTY 120, 20

    ; z1 = x @ w1
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 48
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 5, 3, 1, 24, 0, 0

    ; z1 += b1
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 48
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 256, 16, 0, 0

    ; a1 = gelu(z1)
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 56
    PUSH_ARG 16, 15
    LAUNCH f_gelu, 1, 1, 32, 8, 0, 0

    ; logits = a1 @ w2
    SET_PTR_ARG 0, 56
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 64
    PUSH_ARG 40, 6
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 6, 3, 1, 24, 0, 0

    ; logits += b2
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 32
    SET_PTR_ARG 16, 64
    PUSH_ARG 32, 6
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 256, 16, 0, 0

    ; dlogits = softmax_cross_entropy_grad(logits, targets)
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 40
    SET_PTR_ARG 16, 72
    PUSH_ARG 32, 6
    PUSH_ARG 24, 3
    LAUNCH f_ce, 3, 1, 1, 16, 0, 0

    ; da1 = dlogits @ w2^T
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 80
    PUSH_ARG 40, 6
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_mba, 5, 3, 1, 24, 0, 0

    ; dW2 = a1^T @ dlogits
    SET_PTR_ARG 0, 56
    SET_PTR_ARG 8, 72
    SET_PTR_ARG 16, 96
    PUSH_ARG 40, 6
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 6, 5, 1, 24, 0, 0

    ; db2 = sum_rows(dlogits)
    SET_PTR_ARG 0, 72
    SET_PTR_ARG 8, 104
    PUSH_ARG 24, 6
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 6, 1, 1, 16, 0, 0

    ; dz1 = gelu_backward(z1, da1)
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 88
    PUSH_ARG 24, 15
    LAUNCH f_gelu_bwd, 1, 1, 32, 8, 0, 0

    ; dW1 = x^T @ dz1
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, 112
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 5, 4, 1, 24, 0, 0

    ; db1 = sum_rows(dz1)
    SET_PTR_ARG 0, 88
    SET_PTR_ARG 8, 120
    PUSH_ARG 24, 5
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 5, 1, 1, 16, 0, 0

    ; w1 -= lr * dW1
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 112
    mov eax, 0x3d4ccccd
    PUSH_ARG 24, rax
    PUSH_ARG 16, 20
    LAUNCH f_sgd, 1, 1, 32, 16, 0, 0

    ; b1 -= lr * db1
    SET_PTR_ARG 0, 16
    SET_PTR_ARG 8, 120
    mov eax, 0x3d4ccccd
    PUSH_ARG 24, rax
    PUSH_ARG 16, 5
    LAUNCH f_sgd, 1, 1, 32, 16, 0, 0

    ; w2 -= lr * dW2
    SET_PTR_ARG 0, 24
    SET_PTR_ARG 8, 96
    mov eax, 0x3d4ccccd
    PUSH_ARG 24, rax
    PUSH_ARG 16, 30
    LAUNCH f_sgd, 1, 1, 32, 16, 0, 0

    ; b2 -= lr * db2
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 104
    mov eax, 0x3d4ccccd
    PUSH_ARG 24, rax
    PUSH_ARG 16, 6
    LAUNCH f_sgd, 1, 1, 32, 16, 0, 0

    DUMP_DEV w1_out_file, 8, 80
    DUMP_DEV b1_out_file, 16, 20
    DUMP_DEV w2_out_file, 24, 120
    DUMP_DEV b2_out_file, 32, 24

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit
