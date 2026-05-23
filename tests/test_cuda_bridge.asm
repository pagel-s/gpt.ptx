%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern print_uint

section .data
    msg_ok db "CUDA bridge test passed", 10
    msg_ok_len equ $ - msg_ok
    kernel_name db "vector_add", 0

    ptx_src incbin "ptx/vector_add.ptx"
    db 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    d_A resq 1
    d_B resq 1
    d_C resq 1

    h_A resd 4
    h_B resd 4
    h_C resd 4

    kernel_args resq 4

section .text
global _start

_start:
    ; Initialize CUDA
    xor rdi, rdi
    call cuda_init

    ; Get Device 0
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get

    ; Create Context
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create

    ; Load Module
    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data

    ; Get Function
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [kernel_name]
    call cuda_module_get_function

    ; Initialize Host Data (N=4)
    ; h_A = {1.0f, 2.0f, 3.0f, 4.0f}
    ; h_B = {10.0f, 20.0f, 30.0f, 40.0f}
    mov dword [h_A + 0], 0x3f800000
    mov dword [h_A + 4], 0x40000000
    mov dword [h_A + 8], 0x40400000
    mov dword [h_A + 12], 0x40800000

    mov dword [h_B + 0], 0x41200000
    mov dword [h_B + 4], 0x41a00000
    mov dword [h_B + 8], 0x41f00000
    mov dword [h_B + 12], 0x42200000

    ; Allocate Device Memory (16 bytes each)
    lea rdi, [d_A]
    mov rsi, 16
    call cuda_mem_alloc

    lea rdi, [d_B]
    mov rsi, 16
    call cuda_mem_alloc

    lea rdi, [d_C]
    mov rsi, 16
    call cuda_mem_alloc

    ; Memcpy HtoD
    mov rdi, [d_A]
    lea rsi, [h_A]
    mov rdx, 16
    call cuda_memcpy_htod

    mov rdi, [d_B]
    lea rsi, [h_B]
    mov rdx, 16
    call cuda_memcpy_htod

    ; Setup Kernel Args
    lea rax, [d_A]
    mov [kernel_args + 0], rax
    lea rax, [d_B]
    mov [kernel_args + 8], rax
    lea rax, [d_C]
    mov [kernel_args + 16], rax
    
    ; N = 4
    push 4
    mov rax, rsp
    mov [kernel_args + 24], rax

    ; Launch Kernel
    mov rdi, [cu_func]
    mov rsi, 1      ; gridDimX
    mov rdx, 1      ; gridDimY
    mov rcx, 1      ; gridDimZ
    mov r8, 4       ; blockDimX
    mov r9, 1       ; blockDimY
    
    ; Stack args for cuda_launch_kernel wrapper:
    ; [rsp+32] = extra (null)
    ; [rsp+24] = kernelParams
    ; [rsp+16] = hStream (null)
    ; [rsp+8]  = sharedMemBytes (0)
    ; [rsp+0]  = blockDimZ (1)
    
    push 0          ; extra
    lea rax, [kernel_args]
    push rax        ; kernelParams
    push 0          ; hStream
    push 0          ; sharedMemBytes
    push 1          ; blockDimZ
    
    call cuda_launch_kernel
    add rsp, 40     ; clean up 5 * 8 = 40 bytes
    add rsp, 8      ; clean up 'push 4'

    ; Synchronize
    call cuda_ctx_synchronize

    ; Memcpy DtoH
    lea rdi, [h_C]
    mov rsi, [d_C]
    mov rdx, 16
    call cuda_memcpy_dtoh

    ; Verify Results
    mov eax, [h_C + 0]
    cmp eax, 0x41300000
    jne .fail

    mov eax, [h_C + 4]
    cmp eax, 0x41b00000
    jne .fail

    mov eax, [h_C + 8]
    cmp eax, 0x42040000
    jne .fail

    mov eax, [h_C + 12]
    cmp eax, 0x42300000
    jne .fail

    ; Success
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    ; Cleanup
    mov rdi, [d_A]
    call cuda_mem_free
    mov rdi, [d_B]
    call cuda_mem_free
    mov rdi, [d_C]
    call cuda_mem_free

    mov rdi, [cu_module]
    call cuda_module_unload

    mov rdi, [cu_ctx]
    call cuda_ctx_destroy

    mov rdi, 0
    call sys_exit

.fail:
    mov rdi, 1
    call sys_exit
