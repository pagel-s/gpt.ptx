; Maintained assembly harness; NumPy generates only the independent fixtures.
%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_write
extern sys_close
extern print_uint

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    scalar_mul_name db "scalar_mul", 0
    scalar_mul_in_0 incbin "tests/golden/scalar_mul_in.bin"
    scalar_mul_out_0_file db "tests/golden/scalar_mul_gpu.bin", 0
    rowwise_add_name db "rowwise_add", 0
    rowwise_add_in_0 incbin "tests/golden/rowwise_add_A.bin"
    rowwise_add_in_1 incbin "tests/golden/rowwise_add_B.bin"
    rowwise_add_out_0_file db "tests/golden/rowwise_add_gpu.bin", 0
    reduce_sum_name db "reduce_sum", 0
    reduce_sum_in_0 incbin "tests/golden/reduce_sum_in.bin"
    reduce_sum_out_0_file db "tests/golden/reduce_sum_gpu.bin", 0
    naive_matmul_name db "naive_matmul", 0
    naive_matmul_in_0 incbin "tests/golden/matmul_A.bin"
    naive_matmul_in_1 incbin "tests/golden/matmul_B.bin"
    naive_matmul_out_0_file db "tests/golden/matmul_gpu.bin", 0
    tiled_matmul_name db "tiled_matmul_f32", 0
    tiled_matmul_in_0 incbin "tests/golden/tiled_matmul_A.bin"
    tiled_matmul_in_1 incbin "tests/golden/tiled_matmul_B.bin"
    tiled_matmul_out_0_file db "tests/golden/tiled_matmul_gpu.bin", 0
    muon_gram_tall_name db "muon_gram_tiled_f32", 0
    muon_gram_tall_in_0 incbin "tests/golden/muon_gram_tall_X.bin"
    muon_gram_tall_out_0_file db "tests/golden/muon_gram_tall_gpu.bin", 0
    muon_gram_wide_name db "muon_gram_tiled_f32", 0
    muon_gram_wide_in_0 incbin "tests/golden/muon_gram_wide_X.bin"
    muon_gram_wide_out_0_file db "tests/golden/muon_gram_wide_gpu.bin", 0
    layernorm_name db "layernorm", 0
    layernorm_in_0 incbin "tests/golden/layernorm_in.bin"
    layernorm_in_1 incbin "tests/golden/layernorm_w.bin"
    layernorm_in_2 incbin "tests/golden/layernorm_b.bin"
    layernorm_out_0_file db "tests/golden/layernorm_gpu.bin", 0
    softmax_name db "softmax", 0
    softmax_in_0 incbin "tests/golden/softmax_in.bin"
    softmax_out_0_file db "tests/golden/softmax_gpu.bin", 0
    gelu_name db "gelu", 0
    gelu_in_0 incbin "tests/golden/gelu_in.bin"
    gelu_out_0_file db "tests/golden/gelu_gpu.bin", 0
    residual_add_name db "residual_add", 0
    residual_add_in_0 incbin "tests/golden/residual_add_A.bin"
    residual_add_in_1 incbin "tests/golden/residual_add_B.bin"
    residual_add_out_0_file db "tests/golden/residual_add_gpu.bin", 0
    embedding_name db "embedding", 0
    embedding_in_0 incbin "tests/golden/emb_w_tok.bin"
    embedding_in_1 incbin "tests/golden/emb_w_pos.bin"
    embedding_in_2 incbin "tests/golden/emb_tokens.bin"
    embedding_out_0_file db "tests/golden/emb_gpu.bin", 0
    qkv_split_name db "qkv_split", 0
    qkv_split_in_0 incbin "tests/golden/qkv.bin"
    qkv_split_out_0_file db "tests/golden/qkv_split_out_0.bin", 0
    qkv_split_out_1_file db "tests/golden/qkv_split_out_1.bin", 0
    qkv_split_out_2_file db "tests/golden/qkv_split_out_2.bin", 0
    bmm_qk_trans_name db "bmm_qk_trans", 0
    bmm_qk_trans_in_0 incbin "tests/golden/Q_out.bin"
    bmm_qk_trans_in_1 incbin "tests/golden/K_out.bin"
    bmm_qk_trans_out_0_file db "tests/golden/bmm_qk_trans_gpu.bin", 0
    causal_mask_scale_name db "causal_mask_scale", 0
    causal_mask_scale_in_0 incbin "tests/golden/scores_out.bin"
    causal_mask_scale_out_0_file db "tests/golden/causal_mask_scale_gpu.bin", 0
    bmm_sv_name db "bmm_sv", 0
    bmm_sv_in_0 incbin "tests/golden/attn_probs.bin"
    bmm_sv_in_1 incbin "tests/golden/V_out.bin"
    bmm_sv_out_0_file db "tests/golden/bmm_sv_gpu.bin", 0
    transpose_out_name db "transpose_out", 0
    transpose_out_in_0 incbin "tests/golden/attn_out.bin"
    transpose_out_out_0_file db "tests/golden/transpose_out_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    fd resq 1
    d_ptrs resq 16
    h_out resb 1000000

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

    ;;;;;;;;;;;;;;;;;;;; scalar_mul ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [scalar_mul_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 4096
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [scalar_mul_in_0]
    mov rdx, 4096
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 4096
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    mov eax, 0x40200000
    push rax
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 1024
    mov rax, rsp
    mov [kernel_args + 24], rax
    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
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
    mov rdx, 4096
    call cuda_memcpy_dtoh
    mov rdi, scalar_mul_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 4096
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; rowwise_add ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [rowwise_add_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [rowwise_add_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 256
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [rowwise_add_in_1]
    mov rdx, 256
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 8192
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
    push 64
    mov rax, rsp
    mov [kernel_args + 32], rax
    mov rdi, [cu_func]
    mov rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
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
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, rowwise_add_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; reduce_sum ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [reduce_sum_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [reduce_sum_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 128
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 64
    mov rax, rsp
    mov [kernel_args + 24], rax
    mov rdi, [cu_func]
    mov rsi, 32
    mov rdx, 1
    mov rcx, 1
    mov r8, 64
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
    mov rdx, 128
    call cuda_memcpy_dtoh
    mov rdi, reduce_sum_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 128
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; naive_matmul ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [naive_matmul_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 2048
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [naive_matmul_in_0]
    mov rdx, 2048
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 2048
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [naive_matmul_in_1]
    mov rdx, 2048
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 1024
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 1024
    call cuda_memcpy_dtoh
    mov rdi, naive_matmul_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 1024
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; tiled_matmul ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [tiled_matmul_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 2356
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [tiled_matmul_in_0]
    mov rdx, 2356
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 2052
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [tiled_matmul_in_1]
    mov rdx, 2052
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 3348
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 31
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 19
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 27
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov rdi, [cu_func]
    mov rsi, 2
    mov rdx, 2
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 3348
    call cuda_memcpy_dtoh
    mov rdi, tiled_matmul_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 3348
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; muon_gram_tall ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [muon_gram_tall_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 2356
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [muon_gram_tall_in_0]
    mov rdx, 2356
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 1444
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 31
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 19
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 1
    mov rax, rsp
    mov [kernel_args + 32], rax
    mov rdi, [cu_func]
    mov rsi, 2
    mov rdx, 2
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 1444
    call cuda_memcpy_dtoh
    mov rdi, muon_gram_tall_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 1444
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; muon_gram_wide ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [muon_gram_wide_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 2356
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [muon_gram_wide_in_0]
    mov rdx, 2356
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 1444
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 19
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 31
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 0
    mov rax, rsp
    mov [kernel_args + 32], rax
    mov rdi, [cu_func]
    mov rsi, 2
    mov rdx, 2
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 1444
    call cuda_memcpy_dtoh
    mov rdi, muon_gram_wide_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 1444
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; layernorm ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [layernorm_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [layernorm_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 256
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [layernorm_in_1]
    mov rdx, 256
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 256
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 16]
    lea rsi, [layernorm_in_2]
    mov rdx, 256
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 24]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 64
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov eax, 0x3727c5ac
    push rax
    mov rax, rsp
    mov [kernel_args + 48], rax
    mov rdi, [cu_func]
    mov rsi, 32
    mov rdx, 1
    mov rcx, 1
    mov r8, 64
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
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, layernorm_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; softmax ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [softmax_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [softmax_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 64
    mov rax, rsp
    mov [kernel_args + 24], rax
    mov rdi, [cu_func]
    mov rsi, 32
    mov rdx, 1
    mov rcx, 1
    mov r8, 64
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
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, softmax_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; gelu ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [gelu_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [gelu_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 2048
    mov rax, rsp
    mov [kernel_args + 16], rax
    mov rdi, [cu_func]
    mov rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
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
    mov rsi, [d_ptrs + 8]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, gelu_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; residual_add ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [residual_add_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [residual_add_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [residual_add_in_1]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    push 2048
    mov rax, rsp
    mov [kernel_args + 24], rax
    mov rdi, [cu_func]
    mov rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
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
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, residual_add_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; embedding ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [embedding_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 12865792
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [embedding_in_0]
    mov rdx, 12865792
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 262144
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [embedding_in_1]
    mov rdx, 262144
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 128
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 16]
    lea rsi, [embedding_in_2]
    mov rdx, 128
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 24]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 64
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov rdi, [cu_func]
    mov rsi, 32
    mov rdx, 1
    mov rcx, 1
    mov r8, 64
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
    mov rsi, [d_ptrs + 24]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, embedding_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; qkv_split ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [qkv_split_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 24576
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [qkv_split_in_0]
    mov rdx, 24576
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rdi, [d_ptrs + 16]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rdi, [d_ptrs + 24]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    lea rax, [d_ptrs + 16]
    mov [kernel_args + 16], rax
    lea rax, [d_ptrs + 24]
    mov [kernel_args + 24], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 40], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 48], rax
    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 32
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, qkv_split_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, qkv_split_out_1_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, qkv_split_out_2_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; bmm_qk_trans ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bmm_qk_trans_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [bmm_qk_trans_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [bmm_qk_trans_in_1]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 16384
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
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 32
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 16384
    call cuda_memcpy_dtoh
    mov rdi, bmm_qk_trans_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 16384
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; causal_mask_scale ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [causal_mask_scale_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 16384
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [causal_mask_scale_in_0]
    mov rdx, 16384
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 16384
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 24], rax
    mov eax, 0x3e800000
    push rax
    mov rax, rsp
    mov [kernel_args + 32], rax
    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 32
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 16384
    call cuda_memcpy_dtoh
    mov rdi, causal_mask_scale_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 16384
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; bmm_sv ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bmm_sv_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 16384
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [bmm_sv_in_0]
    mov rdx, 16384
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 8]
    lea rsi, [bmm_sv_in_1]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 16]
    mov rsi, 8192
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
    push 4
    mov rax, rsp
    mov [kernel_args + 32], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 40], rax
    mov rdi, [cu_func]
    mov rsi, 4
    mov rdx, 32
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, bmm_sv_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free

    ;;;;;;;;;;;;;;;;;;;; transpose_out ;;;;;;;;;;;;;;;;;;;;
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [transpose_out_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, 8192
    call cuda_mem_alloc
    mov rdi, [d_ptrs + 0]
    lea rsi, [transpose_out_in_0]
    mov rdx, 8192
    call cuda_memcpy_htod
    lea rdi, [d_ptrs + 8]
    mov rsi, 8192
    call cuda_mem_alloc
    lea rax, [d_ptrs + 0]
    mov [kernel_args + 0], rax
    lea rax, [d_ptrs + 8]
    mov [kernel_args + 8], rax
    push 32
    mov rax, rsp
    mov [kernel_args + 16], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 24], rax
    push 16
    mov rax, rsp
    mov [kernel_args + 32], rax
    mov rdi, [cu_func]
    mov rsi, 32
    mov rdx, 4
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
    add rsp, 24
    call cuda_ctx_synchronize
    lea rdi, [h_out]
    mov rsi, [d_ptrs + 8]
    mov rdx, 8192
    call cuda_memcpy_dtoh
    mov rdi, transpose_out_out_0_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, 8192
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free

    mov rdi, 0
    call sys_exit
