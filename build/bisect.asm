%include "sys.inc"
%include "cuda.inc"
extern sys_exit
section .data
    ptx_src incbin "ptx/test_bisect.ptx"
    db 0
section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
section .text
global _start
_start:
    push rbp
    mov rbp, rsp
    and rsp, -16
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
    mov rax, 231
    mov rdi, 0
    syscall
