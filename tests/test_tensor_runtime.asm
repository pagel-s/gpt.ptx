%include "sys.inc"
%include "cuda.inc"
%include "tensor.inc"

extern sys_exit
extern sys_print
extern tensor_alloc_host
extern tensor_alloc_device
extern tensor_free_host
extern tensor_free_device
extern tensor_copy_htod
extern tensor_copy_dtoh
extern tensor_launch_kernel

section .data
    msg_ok db "Tensor runtime test passed", 10
    msg_ok_len equ $ - msg_ok
    kernel_name db "vec_copy", 0
    ptx_src incbin "ptx/kernels.ptx"
    db 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1

    t_A resb TENSOR_SIZE
    t_B resb TENSOR_SIZE
    t_dA resb TENSOR_SIZE
    t_dB resb TENSOR_SIZE

    k_desc resb KERNEL_DESC_SIZE
    k_args resq 3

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
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [kernel_name]
    call cuda_module_get_function

    ; setup host tensor A
    mov dword [t_A + T_RANK], 1
    mov dword [t_A + T_SHAPE], 1024
    lea rdi, [t_A]
    call tensor_alloc_host

    ; initialize A data
    mov rdi, [t_A + T_PTR]
    mov dword [rdi], 0x40800000 ; 4.0f
    mov dword [rdi+4], 0x40000000 ; 2.0f

    ; setup host tensor B
    mov dword [t_B + T_RANK], 1
    mov dword [t_B + T_SHAPE], 1024
    lea rdi, [t_B]
    call tensor_alloc_host

    ; setup device tensors
    mov dword [t_dA + T_RANK], 1
    mov dword [t_dA + T_SHAPE], 1024
    lea rdi, [t_dA]
    call tensor_alloc_device

    mov dword [t_dB + T_RANK], 1
    mov dword [t_dB + T_SHAPE], 1024
    lea rdi, [t_dB]
    call tensor_alloc_device

    ; copy H to D
    lea rdi, [t_dA]
    lea rsi, [t_A]
    call tensor_copy_htod

    ; setup kernel descriptor
    mov rax, [cu_func]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 4
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_GRID_Z], 1
    mov dword [k_desc + K_BLOCK_X], 256
    mov dword [k_desc + K_BLOCK_Y], 1
    mov dword [k_desc + K_BLOCK_Z], 1
    mov dword [k_desc + K_SHARED], 0

    ; setup args: A, B, N
    lea rax, [t_dA + T_PTR]
    mov [k_args + 0], rax
    lea rax, [t_dB + T_PTR]
    mov [k_args + 8], rax
    
    push 1024
    mov rax, rsp
    mov [k_args + 16], rax

    ; launch kernel
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 8

    call cuda_ctx_synchronize

    ; copy D to H
    lea rdi, [t_B]
    lea rsi, [t_dB]
    call tensor_copy_dtoh

    ; verify
    mov rdi, [t_B + T_PTR]
    mov eax, [rdi]
    cmp eax, 0x40800000
    jne .fail
    mov eax, [rdi+4]
    cmp eax, 0x40000000
    jne .fail

    ; success
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    lea rdi, [t_A]
    call tensor_free_host
    lea rdi, [t_B]
    call tensor_free_host
    lea rdi, [t_dA]
    call tensor_free_device
    lea rdi, [t_dB]
    call tensor_free_device

    mov rdi, 0
    call sys_exit

.fail:
    mov rdi, 1
    call sys_exit
