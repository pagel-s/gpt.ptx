%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

section .data
    msg_ok db "Training primitive test wrote outputs", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    ce_name db "softmax_cross_entropy_grad", 0
    sgd_name db "sgd_update", 0
    adamw_name db "adamw_update", 0
    emb_bwd_name db "embedding_backward", 0
    mba_name db "matmul_backward_a", 0
    mbb_name db "matmul_backward_b", 0
    mtba_name db "matmul_transb_backward_a", 0
    mtbb_name db "matmul_transb_backward_b", 0
    rbg_name db "rowwise_bias_grad", 0
    gelu_bwd_name db "gelu_backward", 0
    lnbx_name db "layernorm_backward_x", 0
    lnwg_name db "layernorm_weight_grad", 0

    ce_logits incbin "tests/training/ce_logits.bin"
    ce_targets incbin "tests/training/ce_targets.bin"
    ce_grad_out_file db "tests/training/ce_grad_gpu.bin", 0

    sgd_params incbin "tests/training/sgd_params.bin"
    sgd_grads incbin "tests/training/sgd_grads.bin"
    sgd_out_file db "tests/training/sgd_updated_gpu.bin", 0

    adamw_params incbin "tests/training/adamw_params.bin"
    adamw_grads incbin "tests/training/adamw_grads.bin"
    adamw_grads_step2 incbin "tests/training/adamw_grads_step2.bin"
    adamw_grads_step3 incbin "tests/training/adamw_grads_step3.bin"
    adamw_m incbin "tests/training/adamw_m.bin"
    adamw_v incbin "tests/training/adamw_v.bin"
    adamw_params_out_file db "tests/training/adamw_params_gpu.bin", 0
    adamw_m_out_file db "tests/training/adamw_m_gpu.bin", 0
    adamw_v_out_file db "tests/training/adamw_v_gpu.bin", 0
    adamw_params_step2_out_file db "tests/training/adamw_params_step2_gpu.bin", 0
    adamw_m_step2_out_file db "tests/training/adamw_m_step2_gpu.bin", 0
    adamw_v_step2_out_file db "tests/training/adamw_v_step2_gpu.bin", 0
    adamw_params_step3_out_file db "tests/training/adamw_params_step3_gpu.bin", 0
    adamw_m_step3_out_file db "tests/training/adamw_m_step3_gpu.bin", 0
    adamw_v_step3_out_file db "tests/training/adamw_v_step3_gpu.bin", 0

    emb_tokens incbin "tests/training/emb_tokens.bin"
    emb_dout incbin "tests/training/emb_dout.bin"
    emb_dw_tok_init incbin "tests/training/emb_dw_tok_init.bin"
    emb_dw_pos_init incbin "tests/training/emb_dw_pos_init.bin"
    emb_dw_tok_out_file db "tests/training/emb_dw_tok_gpu.bin", 0
    emb_dw_pos_out_file db "tests/training/emb_dw_pos_gpu.bin", 0

    matmul_A incbin "tests/training/matmul_A.bin"
    matmul_B incbin "tests/training/matmul_B.bin"
    matmul_dC incbin "tests/training/matmul_dC.bin"
    matmul_transb_B incbin "tests/training/matmul_transb_B.bin"
    matmul_dA_out_file db "tests/training/matmul_dA_gpu.bin", 0
    matmul_dB_out_file db "tests/training/matmul_dB_gpu.bin", 0
    matmul_transb_dA_out_file db "tests/training/matmul_transb_dA_gpu.bin", 0
    matmul_transb_dB_out_file db "tests/training/matmul_transb_dB_gpu.bin", 0
    rowwise_bias_grad_out_file db "tests/training/rowwise_bias_grad_gpu.bin", 0

    gelu_x incbin "tests/training/gelu_x.bin"
    gelu_dy incbin "tests/training/gelu_dy.bin"
    gelu_dx_out_file db "tests/training/gelu_dx_gpu.bin", 0

    ln_x incbin "tests/training/ln_x.bin"
    ln_w incbin "tests/training/ln_w.bin"
    ln_dy incbin "tests/training/ln_dy.bin"
    ln_dx_out_file db "tests/training/ln_dx_gpu.bin", 0
    ln_dw_out_file db "tests/training/ln_dw_gpu.bin", 0
    ln_db_out_file db "tests/training/ln_db_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    d_ptrs resq 8
    fd resq 1
    h_out resb 4096

section .text
global _start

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

    ; softmax_cross_entropy_grad
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [ce_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [ce_logits]
    mov rdx, 128
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 16
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [ce_targets]
    mov rdx, 16
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 128
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 8
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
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

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 128
    call cuda_memcpy_dtoh
    WRITE_OUTPUT ce_grad_out_file, h_out, 128

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; sgd_update
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [sgd_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [sgd_params]
    mov rdx, 128
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [sgd_grads]
    mov rdx, 128
    call cuda_memcpy_htod

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    mov eax, 0x3dcccccd
    push rax
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 16], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 32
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

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, 128
    call cuda_memcpy_dtoh
    WRITE_OUTPUT sgd_out_file, h_out, 128

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ; adamw_update
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [adamw_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [adamw_params]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [adamw_grads]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 16]
    lea rsi, [adamw_m]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 24]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 24]
    lea rsi, [adamw_v]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    mov eax, 0x3a83126f
    push rax
    mov rax, rsp
    mov [kernel_args + 88], rax
    mov eax, 0x3dcccccd
    push rax
    mov rax, rsp
    mov [kernel_args + 80], rax
    mov eax, 0x3c23d70a
    push rax
    mov rax, rsp
    mov [kernel_args + 72], rax
    mov eax, 0x322bcc77
    push rax
    mov rax, rsp
    mov [kernel_args + 64], rax
    mov eax, 0x3f7fbe77
    push rax
    mov rax, rsp
    mov [kernel_args + 56], rax
    mov eax, 0x3f666666
    push rax
    mov rax, rsp
    mov [kernel_args + 48], rax
    mov eax, 0x3a83126f
    push rax
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 16
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 64
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_params_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_m_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_v_out_file, h_out, 64

    lea rdi, [d_ptrs + 32]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 32]
    lea rsi, [adamw_grads_step2]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 32]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    mov eax, 0x3b0301a8
    push rax
    mov rax, rsp
    mov [kernel_args + 88], rax
    mov eax, 0x3e428f5c
    push rax
    mov rax, rsp
    mov [kernel_args + 80], rax
    mov eax, 0x3c23d70a
    push rax
    mov rax, rsp
    mov [kernel_args + 72], rax
    mov eax, 0x322bcc77
    push rax
    mov rax, rsp
    mov [kernel_args + 64], rax
    mov eax, 0x3f7fbe77
    push rax
    mov rax, rsp
    mov [kernel_args + 56], rax
    mov eax, 0x3f666666
    push rax
    mov rax, rsp
    mov [kernel_args + 48], rax
    mov eax, 0x3a83126f
    push rax
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 16
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 64
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_params_step2_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_m_step2_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_v_step2_out_file, h_out, 64

    lea rdi, [d_ptrs + 40]
    mov rsi, 64
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 40]
    lea rsi, [adamw_grads_step3]
    mov rdx, 64
    call cuda_memcpy_htod

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 40]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    mov eax, 0x3b446955
    push rax
    mov rax, rsp
    mov [kernel_args + 88], rax
    mov eax, 0x3e8ac083
    push rax
    mov rax, rsp
    mov [kernel_args + 80], rax
    mov eax, 0x3c23d70a
    push rax
    mov rax, rsp
    mov [kernel_args + 72], rax
    mov eax, 0x322bcc77
    push rax
    mov rax, rsp
    mov [kernel_args + 64], rax
    mov eax, 0x3f7fbe77
    push rax
    mov rax, rsp
    mov [kernel_args + 56], rax
    mov eax, 0x3f666666
    push rax
    mov rax, rsp
    mov [kernel_args + 48], rax
    mov eax, 0x3a83126f
    push rax
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 16
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 64
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_params_step3_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_m_step3_out_file, h_out, 64

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 64
    call cuda_memcpy_dtoh
    WRITE_OUTPUT adamw_v_step3_out_file, h_out, 64

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free
    mov rdi, [d_ptrs + 32]
    call cuda_mem_free
    mov rdi, [d_ptrs + 40]
    call cuda_mem_free

    ; embedding_backward
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [emb_bwd_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 96
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [emb_dout]
    mov rdx, 96
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 24
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [emb_tokens]
    mov rdx, 24
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 80
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 16]
    lea rsi, [emb_dw_tok_init]
    mov rdx, 80
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 24]
    mov rsi, 96
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 24]
    lea rsi, [emb_dw_pos_init]
    mov rdx, 96
    call cuda_memcpy_htod

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 6
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [cu_func]
    mov rsi, 6
    mov rdx, 1
    mov rcx, 1
    mov r8, 4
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

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 80
    call cuda_memcpy_dtoh
    WRITE_OUTPUT emb_dw_tok_out_file, h_out, 80

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 96
    call cuda_memcpy_dtoh
    WRITE_OUTPUT emb_dw_pos_out_file, h_out, 96

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free

    ; matmul_backward_a
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [mba_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 60
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [matmul_dC]
    mov rdx, 60
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 80
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [matmul_B]
    mov rdx, 80
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 48
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 5
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 3
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 48
    call cuda_memcpy_dtoh
    WRITE_OUTPUT matmul_dA_out_file, h_out, 48

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; matmul_backward_b
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [mbb_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 48
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [matmul_A]
    mov rdx, 48
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 60
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [matmul_dC]
    mov rdx, 60
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 80
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 5
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 5
    mov rdx, 4
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 80
    call cuda_memcpy_dtoh
    WRITE_OUTPUT matmul_dB_out_file, h_out, 80

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; matmul_transb_backward_a
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [mtba_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 60
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [matmul_dC]
    mov rdx, 60
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 80
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [matmul_transb_B]
    mov rdx, 80
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 48
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 5
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 3
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 48
    call cuda_memcpy_dtoh
    WRITE_OUTPUT matmul_transb_dA_out_file, h_out, 48

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; matmul_transb_backward_b
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [mtbb_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 48
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [matmul_A]
    mov rdx, 48
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 60
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [matmul_dC]
    mov rdx, 60
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 80
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 5
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 5
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 80
    call cuda_memcpy_dtoh
    WRITE_OUTPUT matmul_transb_dB_out_file, h_out, 80

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; rowwise_bias_grad
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [rbg_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 60
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [matmul_dC]
    mov rdx, 60
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 20
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 5
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 16], rax

    mov rdi, [cu_func]
    mov rsi, 5
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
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

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 20
    call cuda_memcpy_dtoh
    WRITE_OUTPUT rowwise_bias_grad_out_file, h_out, 20

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ; gelu_backward
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [gelu_bwd_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [gelu_x]
    mov rdx, 128
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [gelu_dy]
    mov rdx, 128
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 128
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 32
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 128
    call cuda_memcpy_dtoh
    WRITE_OUTPUT gelu_dx_out_file, h_out, 128

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; layernorm_backward_x
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [lnbx_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 72
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [ln_x]
    mov rdx, 72
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 24
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [ln_w]
    mov rdx, 24
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 72
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 16]
    lea rsi, [ln_dy]
    mov rdx, 72
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 24]
    mov rsi, 72
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    mov eax, 0x3727c5ac
    push rax
    mov rax, rsp
    mov [kernel_args + 48], rax
    push 6
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 32], rax

    mov rdi, [cu_func]
    mov rsi, 3
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 72
    call cuda_memcpy_dtoh
    WRITE_OUTPUT ln_dx_out_file, h_out, 72

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free

    ; layernorm_weight_grad
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [lnwg_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 72
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [ln_x]
    mov rdx, 72
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 72
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [ln_dy]
    mov rdx, 72
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 16]
    mov rsi, 24
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    mov eax, 0x3727c5ac
    push rax
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 6
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 24], rax

    mov rdi, [cu_func]
    mov rsi, 6
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 24
    call cuda_ctx_synchronize

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 24
    call cuda_memcpy_dtoh
    WRITE_OUTPUT ln_dw_out_file, h_out, 24

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ; layernorm bias gradient uses rowwise_bias_grad(dY)
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [rbg_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 72
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [ln_dy]
    mov rdx, 72
    call cuda_memcpy_htod

    lea rdi, [d_ptrs + 8]
    mov rsi, 24
    call cuda_mem_alloc

    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 6
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 3
    mov rax, rsp
    mov [kernel_args + 16], rax

    mov rdi, [cu_func]
    mov rsi, 6
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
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

    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 24
    call cuda_memcpy_dtoh
    WRITE_OUTPUT ln_db_out_file, h_out, 24

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit
