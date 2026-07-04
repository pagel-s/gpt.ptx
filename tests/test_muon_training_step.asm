%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

section .data
    msg_ok db "Muon tall/wide/square training step completed", 10
    msg_ok_len equ $ - msg_ok
    msg_loaded db "Muon PTX loaded", 10
    msg_loaded_len equ $ - msg_loaded
    msg_tall db "Muon tall complete", 10
    msg_tall_len equ $ - msg_tall
    ptx_src incbin "ptx/kernels.ptx"
    db 0

    momentum_name db "muon_momentum_nesterov_f32", 0
    row_square_name db "muon_row_square_sum_f32", 0
    reduce_name db "reduce_sum", 0
    normalize_name db "muon_normalize_f32", 0
    gram_name db "muon_gram_f32", 0
    matmul_name db "naive_matmul", 0
    combine_name db "muon_polar_combine_f32", 0
    polar_update_name db "muon_polar_update_f32", 0
    variance_name db "muon_factored_variance_f32", 0
    variance_update_name db "muon_variance_update_f32", 0
    apply_variance_name db "muon_apply_variance_f32", 0
    cautious_name db "muon_cautious_update_f32", 0

    tall_param_in incbin "tests/muon_training_step/tall_param_f32.bin"
    tall_grad_in incbin "tests/muon_training_step/tall_grad_f32.bin"
    tall_momentum_in incbin "tests/muon_training_step/tall_momentum_f32.bin"
    tall_second_in incbin "tests/muon_training_step/tall_second_f32.bin"
    wide_param_in incbin "tests/muon_training_step/wide_param_f32.bin"
    wide_grad_in incbin "tests/muon_training_step/wide_grad_f32.bin"
    wide_momentum_in incbin "tests/muon_training_step/wide_momentum_f32.bin"
    wide_second_in incbin "tests/muon_training_step/wide_second_f32.bin"
    square_param_in incbin "tests/muon_training_step/square_param_f32.bin"
    square_grad_in incbin "tests/muon_training_step/square_grad_f32.bin"
    square_momentum_in incbin "tests/muon_training_step/square_momentum_f32.bin"
    square_second_in incbin "tests/muon_training_step/square_second_f32.bin"

    tall_param_out db "tests/muon_training_step/tall_param_gpu_f32.bin", 0
    tall_momentum_out db "tests/muon_training_step/tall_momentum_gpu_f32.bin", 0
    tall_second_out db "tests/muon_training_step/tall_second_gpu_f32.bin", 0
    tall_update_out db "tests/muon_training_step/tall_update_gpu_f32.bin", 0
    wide_param_out db "tests/muon_training_step/wide_param_gpu_f32.bin", 0
    wide_momentum_out db "tests/muon_training_step/wide_momentum_gpu_f32.bin", 0
    wide_second_out db "tests/muon_training_step/wide_second_gpu_f32.bin", 0
    wide_update_out db "tests/muon_training_step/wide_update_gpu_f32.bin", 0
    square_param_out db "tests/muon_training_step/square_param_gpu_f32.bin", 0
    square_momentum_out db "tests/muon_training_step/square_momentum_gpu_f32.bin", 0
    square_second_out db "tests/muon_training_step/square_second_gpu_f32.bin", 0
    square_update_out db "tests/muon_training_step/square_update_gpu_f32.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_momentum resq 1
    f_row_square resq 1
    f_reduce resq 1
    f_normalize resq 1
    f_gram resq 1
    f_matmul resq 1
    f_combine resq 1
    f_polar_update resq 1
    f_variance resq 1
    f_variance_update resq 1
    f_apply_variance resq 1
    f_cautious resq 1
    kernel_args resq 16
    d_ptrs resq 16
    h_out resb 64
    fd resq 1

section .text
global _start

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

%macro LAUNCH 6
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, 1
    mov r8, %4
    mov r9, %5
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %6
    call cuda_ctx_synchronize
%endmacro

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
    mov rsi, [d_ptrs + %2]
    mov rdx, %3
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, h_out, %3
%endmacro

; current, next, a_bits, b_bits, c_bits, M, N, tall
%macro POLAR_ITER 8
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 64
    PUSH_ARG 32, %8
    PUSH_ARG 24, %7
    PUSH_ARG 16, %6
    LAUNCH f_gram, (%8 * %7 + (1 - %8) * %6), (%8 * %7 + (1 - %8) * %6), 1, 1, 24

    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 64
    SET_PTR_ARG 16, 72
    PUSH_ARG 40, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 32, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 24, (%8 * %7 + (1 - %8) * %6)
    LAUNCH f_matmul, (%8 * %7 + (1 - %8) * %6), (%8 * %7 + (1 - %8) * %6), 1, 1, 24

    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 72
    SET_PTR_ARG 16, 80
    mov eax, %5
    PUSH_ARG 40, rax
    mov eax, %4
    PUSH_ARG 32, rax
    PUSH_ARG 24, ((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6))
    LAUNCH f_combine, (((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6) + 63) / 64), 1, 64, 1, 24

%if %8 = 1
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 88
    PUSH_ARG 40, %7
    PUSH_ARG 32, %7
    PUSH_ARG 24, %6
    LAUNCH f_matmul, %7, %6, 1, 1, 24
%else
    SET_PTR_ARG 0, 80
    SET_PTR_ARG 8, %1
    SET_PTR_ARG 16, 88
    PUSH_ARG 40, %7
    PUSH_ARG 32, %6
    PUSH_ARG 24, %6
    LAUNCH f_matmul, %7, %6, 1, 1, 24
%endif

    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, %2
    mov eax, %3
    PUSH_ARG 32, rax
    PUSH_ARG 24, (%6 * %7)
    LAUNCH f_polar_update, ((%6 * %7 + 63) / 64), 1, 64, 1, 16
%endmacro

; M, N, polar_tall, variance_tall, param, grad, momentum, second, outputs...
%macro RUN_CASE 12
    ALLOC_COPY 0, %5, (%1 * %2 * 4)
    ALLOC_COPY 8, %6, (%1 * %2 * 4)
    ALLOC_COPY 16, %7, (%1 * %2 * 4)
    ALLOC_COPY 24, %8, ((%4 * %1 + (1 - %4) * %2) * 4)
    ALLOC_EMPTY 32, (%1 * %2 * 4)
    ALLOC_EMPTY 40, (%1 * %2 * 4)
    ALLOC_EMPTY 48, (%1 * 4)
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, ((%3 * %2 + (1 - %3) * %1) * (%3 * %2 + (1 - %3) * %1) * 4)
    ALLOC_EMPTY 72, ((%3 * %2 + (1 - %3) * %1) * (%3 * %2 + (1 - %3) * %1) * 4)
    ALLOC_EMPTY 80, ((%3 * %2 + (1 - %3) * %1) * (%3 * %2 + (1 - %3) * %1) * 4)
    ALLOC_EMPTY 88, (%1 * %2 * 4)
    ALLOC_EMPTY 96, ((%4 * %1 + (1 - %4) * %2) * 4)
    ALLOC_EMPTY 104, ((%4 * %1 + (1 - %4) * %2) * 4)
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4

    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 32
    mov eax, 0x3f59999a
    PUSH_ARG 32, rax
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_momentum, ((%1 * %2 + 63) / 64), 1, 64, 1, 16

    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 48
    PUSH_ARG 24, %2
    PUSH_ARG 16, %1
    LAUNCH f_row_square, %1, 1, 1, 1, 16
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 56
    PUSH_ARG 24, %1
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 1, 1, 16
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 56
    SET_PTR_ARG 16, 32
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_normalize, ((%1 * %2 + 63) / 64), 1, 64, 1, 8

    POLAR_ITER 32, 40, 0x4102813f, 0xc1b3ddc9, 0x417e0f71, %1, %2, %3
    POLAR_ITER 40, 32, 0x40815faf, 0xc033c54e, 0x3f00012b, %1, %2, %3
    POLAR_ITER 32, 40, 0x40791116, 0xc0317061, 0x3f018d77, %1, %2, %3
    POLAR_ITER 40, 32, 0x405249ca, 0xc0178f6f, 0x3eedd1aa, %1, %2, %3
    POLAR_ITER 32, 40, 0x40162dbc, 0xbfdada2a, 0x3ed8b253, %1, %2, %3

    SET_PTR_ARG 0, 40
    SET_PTR_ARG 8, 96
    PUSH_ARG 32, %4
    PUSH_ARG 24, %2
    PUSH_ARG 16, %1
    LAUNCH f_variance, (%4 * %1 + (1 - %4) * %2), 1, 1, 1, 24
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 112
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 1, 1, 16
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 104
    mov eax, 0x3f666666
    PUSH_ARG 40, rax
    PUSH_ARG 32, (%4 * %2 + (1 - %4) * %1)
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    LAUNCH f_variance_update, (((%4 * %1 + (1 - %4) * %2) + 63) / 64), 1, 64, 1, 24
    SET_PTR_ARG 0, 104
    SET_PTR_ARG 8, 120
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 1, 1, 16
    SET_PTR_ARG 0, 40
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 112
    SET_PTR_ARG 24, 120
    PUSH_ARG 56, (%4 * %2 + (1 - %4) * %1)
    PUSH_ARG 48, %4
    PUSH_ARG 40, %2
    PUSH_ARG 32, %1
    LAUNCH f_apply_variance, ((%1 * %2 + 63) / 64), 1, 64, 1, 32
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 40
    mov eax, 0x3d23d70a
    PUSH_ARG 32, rax
    mov eax, 0x3ca3d70a
    PUSH_ARG 24, rax
    PUSH_ARG 16, (%1 * %2)
    LAUNCH f_cautious, ((%1 * %2 + 63) / 64), 1, 64, 1, 24

    DUMP_DEV %9, 0, (%1 * %2 * 4)
    DUMP_DEV %10, 16, (%1 * %2 * 4)
    DUMP_DEV %11, 24, ((%4 * %1 + (1 - %4) * %2) * 4)
    DUMP_DEV %12, 40, (%1 * %2 * 4)

    xor r12, r12
%%free_loop:
    cmp r12, 16
    jge %%free_done
    mov rdi, [d_ptrs + r12 * 8]
    call cuda_mem_free
    inc r12
    jmp %%free_loop
%%free_done:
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

    GET_FUNC f_momentum, momentum_name
    GET_FUNC f_row_square, row_square_name
    GET_FUNC f_reduce, reduce_name
    GET_FUNC f_normalize, normalize_name
    GET_FUNC f_gram, gram_name
    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_combine, combine_name
    GET_FUNC f_polar_update, polar_update_name
    GET_FUNC f_variance, variance_name
    GET_FUNC f_variance_update, variance_update_name
    GET_FUNC f_apply_variance, apply_variance_name
    GET_FUNC f_cautious, cautious_name

    mov rdi, msg_loaded
    mov rsi, msg_loaded_len
    call sys_print

    RUN_CASE 5, 3, 1, 1, tall_param_in, tall_grad_in, tall_momentum_in, tall_second_in, tall_param_out, tall_momentum_out, tall_second_out, tall_update_out
    mov rdi, msg_tall
    mov rsi, msg_tall_len
    call sys_print
    RUN_CASE 3, 5, 0, 0, wide_param_in, wide_grad_in, wide_momentum_in, wide_second_in, wide_param_out, wide_momentum_out, wide_second_out, wide_update_out
    RUN_CASE 4, 4, 0, 1, square_param_in, square_grad_in, square_momentum_in, square_second_in, square_param_out, square_momentum_out, square_second_out, square_update_out

    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit
