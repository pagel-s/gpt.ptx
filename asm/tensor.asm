%include "sys.inc"
%include "cuda.inc"
%include "tensor.inc"

extern sys_mmap
extern sys_munmap

section .text
global tensor_alloc_host
global tensor_alloc_device
global tensor_free_host
global tensor_free_device
global tensor_copy_htod
global tensor_copy_dtoh
global tensor_calc_strides

; void tensor_calc_strides(tensor* t)
; Assumes t->rank and t->shape are populated. Calculates t->strides and t->len
; rdi = t
tensor_calc_strides:
    mov ecx, [rdi + T_RANK]
    cmp ecx, 0
    je .done

    mov r8d, 1 ; multiplier
    mov rax, 0 ; total elements

    ; loop backwards from rank-1 down to 0
    mov r9, rcx
    dec r9
.loop:
    cmp r9, 0
    jl .calc_len

    ; strides[r9] = multiplier
    mov [rdi + T_STRIDES + r9*4], r8d

    ; multiplier *= shape[r9]
    mov eax, [rdi + T_SHAPE + r9*4]
    mul r8d
    mov r8d, eax

    dec r9
    jmp .loop

.calc_len:
    ; total bytes = multiplier * 4 (assume FP32)
    mov eax, r8d
    mov r8d, 4
    mul r8d
    mov [rdi + T_LEN], rax

.done:
    ret

; void tensor_alloc_host(tensor* t)
; Allocates mmap memory and sets ptr.
; rdi = t
tensor_alloc_host:
    push rbp
    mov rbp, rsp
    push rbx
    mov rbx, rdi

    call tensor_calc_strides

    mov rdi, 0
    mov rsi, [rbx + T_LEN]
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    
    mov [rbx + T_PTR], rax
    mov byte [rbx + T_LOC], LOC_HOST

    pop rbx
    mov rsp, rbp
    pop rbp
    ret

; void tensor_alloc_device(tensor* t)
; Allocates device memory using cuda_mem_alloc
; rdi = t
tensor_alloc_device:
    push rbp
    mov rbp, rsp
    push rbx
    mov rbx, rdi

    call tensor_calc_strides

    lea rdi, [rbx + T_PTR]
    mov rsi, [rbx + T_LEN]
    call cuda_mem_alloc

    mov byte [rbx + T_LOC], LOC_DEVICE

    pop rbx
    mov rsp, rbp
    pop rbp
    ret

; void tensor_free_host(tensor* t)
; rdi = t
tensor_free_host:
    push rbp
    mov rbp, rsp
    
    mov rsi, [rdi + T_LEN]
    mov rdi, [rdi + T_PTR]
    cmp rdi, 0
    je .skip
    call sys_munmap
.skip:
    mov rsp, rbp
    pop rbp
    ret

; void tensor_free_device(tensor* t)
; rdi = t
tensor_free_device:
    push rbp
    mov rbp, rsp
    
    mov rdi, [rdi + T_PTR]
    cmp rdi, 0
    je .skip
    call cuda_mem_free
.skip:
    mov rsp, rbp
    pop rbp
    ret

; void tensor_copy_htod(tensor* dst, tensor* src)
; rdi = dst, rsi = src
tensor_copy_htod:
    push rbp
    mov rbp, rsp
    
    mov rdx, [rsi + T_LEN]
    mov rdi, [rdi + T_PTR]
    mov rsi, [rsi + T_PTR]
    call cuda_memcpy_htod
    
    mov rsp, rbp
    pop rbp
    ret

; void tensor_copy_dtoh(tensor* dst, tensor* src)
; rdi = dst, rsi = src
tensor_copy_dtoh:
    push rbp
    mov rbp, rsp
    
    mov rdx, [rsi + T_LEN]
    mov rdi, [rdi + T_PTR]
    mov rsi, [rsi + T_PTR]
    call cuda_memcpy_dtoh
    
    mov rsp, rbp
    pop rbp
    ret

global tensor_launch_kernel

; void tensor_launch_kernel(kernel_desc* desc, void** args)
; rdi = desc, rsi = args
tensor_launch_kernel:
    push rbp
    mov rbp, rsp

    ; prepare registers for cuda_launch_kernel
    mov r10, rdi ; save desc
    mov r11, rsi ; save args

    mov rdi, [r10 + K_FUNC]
    mov esi, [r10 + K_GRID_X]
    mov edx, [r10 + K_GRID_Y]
    mov ecx, [r10 + K_GRID_Z]
    mov r8d, [r10 + K_BLOCK_X]
    mov r9d, [r10 + K_BLOCK_Y]

    ; push stack args for cuda_launch_kernel (right to left!)
    ; extra
    push 0
    ; kernelParams
    push r11
    ; hStream
    push 0
    ; sharedMemBytes
    mov eax, [r10 + K_SHARED]
    push rax
    ; blockZ
    mov eax, [r10 + K_BLOCK_Z]
    push rax

    call cuda_launch_kernel

    add rsp, 40

    mov rsp, rbp
    pop rbp
    ret
