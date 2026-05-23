%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_write
extern sys_close
extern print_uint

section .data
    kernel_name db "vec_copy", 0
    ptx_src incbin "ptx/kernels.ptx"
    db 0

    in_A incbin "tests/golden/vec_copy_in.bin"

    out_file db "tests/golden/vec_copy_gpu.bin", 0

    N equ 1024
    N_BYTES equ N * 4

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    d_A resq 1
    d_B resq 1

    h_B resb N_BYTES

    kernel_args resq 3
    fd resq 1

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

    lea rdi, [d_A]
    mov rsi, N_BYTES
    call cuda_mem_alloc

    lea rdi, [d_B]
    mov rsi, N_BYTES
    call cuda_mem_alloc

    mov rdi, [d_A]
    lea rsi, [in_A]
    mov rdx, N_BYTES
    call cuda_memcpy_htod

    ; setup args
    lea rax, [d_A]
    mov [kernel_args + 0], rax
    lea rax, [d_B]
    mov [kernel_args + 8], rax
    push N
    mov rax, rsp
    mov [kernel_args + 16], rax

    ; launch: N threads, e.g. 4 blocks of 256
    mov rdi, [cu_func]
    mov rsi, 4      ; gridDimX
    mov rdx, 1      ; gridDimY
    mov rcx, 1      ; gridDimZ
    mov r8, 256     ; blockDimX
    mov r9, 1       ; blockDimY
    
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 48

    call cuda_ctx_synchronize

    lea rdi, [h_B]
    mov rsi, [d_B]
    mov rdx, N_BYTES
    call cuda_memcpy_dtoh

    ; write h_B to out_file
    mov rdi, out_file
    mov rsi, O_RDONLY | 64 | 512 ; O_CREAT | O_TRUNC | O_WRONLY
    ; actually let's use octal for O_WRONLY|O_CREAT|O_TRUNC -> 1 | 64 | 512 = 577. Wait, O_WRONLY is 1, O_CREAT is 64, O_TRUNC is 512
    mov rsi, 577
    mov rdx, 420 ; 0644 octal
    call sys_open
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [h_B]
    mov rdx, N_BYTES
    mov rax, 1 ; SYS_WRITE
    syscall

    mov rdi, [fd]
    call sys_close

    mov rdi, 0
    call sys_exit
