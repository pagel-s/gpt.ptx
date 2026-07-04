%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_pread
extern sys_pwrite
extern sys_close
extern sys_print

%ifndef PLAN_ROWS
%define PLAN_ROWS 156
%endif
%define PLAN_FIELDS 11
%define PLAN_ROW_BYTES (PLAN_FIELDS * 8)
%define CONTRIBUTION_FIELDS 8
%define CONTRIBUTION_ROW_BYTES (CONTRIBUTION_FIELDS * 8)
%ifndef CONTRIBUTIONS
%define CONTRIBUTIONS 32
%endif
%ifndef GRAD_ACCUM
%define GRAD_ACCUM 4
%endif
%ifndef WORLD_SIZE
%define WORLD_SIZE 8
%endif
%define MAX_VALUES (6144 * 1536)
%define MAX_BYTES (MAX_VALUES * 4)

%define PLAN_ORDINAL 0
%define PLAN_STREAM_ORDINAL 1
%define PLAN_OFFSET 4
%define PLAN_VALUE_COUNT 5
%define PLAN_BYTE_COUNT 6
%define PLAN_GRAD_ACCUM 7
%define PLAN_WORLD_SIZE 8
%define PLAN_CONTRIBUTIONS 9
%define PLAN_DIVISOR 10

%define CONTRIBUTION_ORDINAL 0
%define CONTRIBUTION_MICROSTEP 1
%define CONTRIBUTION_RANK 2
%define CONTRIBUTION_SOURCE_KIND 3
%define CONTRIBUTION_SOURCE_ORDINAL 4
%define CONTRIBUTION_SOURCE_BYTE_OFFSET 5
%define CONTRIBUTION_SCALE_BITS 6
%define CONTRIBUTION_DIVISOR 7
%define SOURCE_KIND_FIXTURE_BASE_BACKWARD 0
%define SOURCE_KIND_REAL_MICROSTEP_BACKWARD 1

%ifndef REDUCTION_PLAN_BIN
%define REDUCTION_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_gradient_reduction_plan_i64.bin"
%endif
%ifndef CONTRIBUTION_PLAN_BIN
%define CONTRIBUTION_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_gradient_contribution_plan_i64.bin"
%endif
%ifndef GRADIENT_IN_PATH
%define GRADIENT_IN_PATH "tests/benchmark_schedule/d24_frontier_backward_contribution_sources_f32.bin"
%endif
%ifndef GRADIENT_OUT_PATH
%define GRADIENT_OUT_PATH "tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_f32.bin"
%endif

section .data
    msg_ok db "D24 gradient reduction completed", 10
    msg_ok_len equ $ - msg_ok
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    scalar_mul_name db "scalar_mul", 0
    accum_name db "accum_add_div_f32", 0
    reduction_plan_in incbin REDUCTION_PLAN_BIN
    contribution_plan_in incbin CONTRIBUTION_PLAN_BIN
    gradient_in_file db GRADIENT_IN_PATH, 0
    gradient_out_file db GRADIENT_OUT_PATH, 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_scalar_mul resq 1
    f_accum resq 1
    kernel_args resq 8
    d_ptrs resq 3
    input_fd resq 1
    output_fd resq 1
    current_row resq 1
    current_bytes resq 1
    current_values resq 1
    contribution_idx resq 1
    h_input resb MAX_BYTES
    h_zero resb MAX_BYTES
    h_output resb MAX_BYTES

section .text
global _start

%macro SET_PTR_ARG 2
    lea rax, [d_ptrs + %2]
    mov [kernel_args + %1], rax
%endmacro

%macro PUSH_ARG 2
    push %2
    mov rax, rsp
    mov [kernel_args + %1], rax
%endmacro

%macro LAUNCH_1D 2
    mov rdi, [%1]
    mov rsi, [current_values]
    add rsi, 255
    shr rsi, 8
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
    add rsp, %2
    call cuda_ctx_synchronize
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

    lea rdi, [f_scalar_mul]
    mov rsi, [cu_module]
    lea rdx, [scalar_mul_name]
    call cuda_module_get_function
    lea rdi, [f_accum]
    mov rsi, [cu_module]
    lea rdx, [accum_name]
    call cuda_module_get_function

    lea rdi, [d_ptrs + 0]
    mov rsi, MAX_BYTES
    call cuda_mem_alloc
    lea rdi, [d_ptrs + 8]
    mov rsi, MAX_BYTES
    call cuda_mem_alloc
    lea rdi, [d_ptrs + 16]
    mov rsi, MAX_BYTES
    call cuda_mem_alloc

    mov rdi, gradient_in_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [input_fd], rax
    mov rdi, gradient_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [output_fd], rax

    mov qword [current_row], 0
.row_loop:
    mov r15, [current_row]
    cmp r15, PLAN_ROWS
    jge .rows_done
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [reduction_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail
    cmp [reduction_plan_in + r14 + PLAN_STREAM_ORDINAL * 8], r15
    jne fail
    cmp qword [reduction_plan_in + r14 + PLAN_GRAD_ACCUM * 8], GRAD_ACCUM
    jne fail
    cmp qword [reduction_plan_in + r14 + PLAN_WORLD_SIZE * 8], WORLD_SIZE
    jne fail
    cmp qword [reduction_plan_in + r14 + PLAN_CONTRIBUTIONS * 8], CONTRIBUTIONS
    jne fail
    cmp qword [reduction_plan_in + r14 + PLAN_DIVISOR * 8], CONTRIBUTIONS
    jne fail
    mov rax, [reduction_plan_in + r14 + PLAN_VALUE_COUNT * 8]
    mov [current_values], rax
    shl rax, 2
    cmp rax, [reduction_plan_in + r14 + PLAN_BYTE_COUNT * 8]
    jne fail
    cmp rax, MAX_BYTES
    ja fail
    mov [current_bytes], rax

    mov rdi, [d_ptrs + 16]
    lea rsi, [h_zero]
    mov rdx, [current_bytes]
    call cuda_memcpy_htod

    mov qword [contribution_idx], 0
.contribution_loop:
    mov r13, [contribution_idx]
    cmp r13, CONTRIBUTIONS
    jge .contributions_done
    mov r12, r13
    imul r12, CONTRIBUTION_ROW_BYTES
    cmp [contribution_plan_in + r12 + CONTRIBUTION_ORDINAL * 8], r13
    jne fail
    mov rax, r13
    xor rdx, rdx
    mov rbx, WORLD_SIZE
    div rbx
    cmp [contribution_plan_in + r12 + CONTRIBUTION_MICROSTEP * 8], rax
    jne fail
    cmp [contribution_plan_in + r12 + CONTRIBUTION_RANK * 8], rdx
    jne fail
    mov rax, [contribution_plan_in + r12 + CONTRIBUTION_SOURCE_KIND * 8]
    cmp rax, SOURCE_KIND_FIXTURE_BASE_BACKWARD
    je .source_kind_supported
    cmp rax, SOURCE_KIND_REAL_MICROSTEP_BACKWARD
    je .source_kind_supported
    jmp fail
.source_kind_supported:
    cmp [contribution_plan_in + r12 + CONTRIBUTION_SOURCE_ORDINAL * 8], r13
    jne fail
    mov rax, [reduction_plan_in + r14 + PLAN_DIVISOR * 8]
    cmp [contribution_plan_in + r12 + CONTRIBUTION_DIVISOR * 8], rax
    jne fail
    mov rcx, [reduction_plan_in + r14 + PLAN_OFFSET * 8]
    add rcx, [contribution_plan_in + r12 + CONTRIBUTION_SOURCE_BYTE_OFFSET * 8]
    mov rdi, [input_fd]
    lea rsi, [h_input]
    mov rdx, [current_bytes]
    call sys_pread
    cmp rax, [current_bytes]
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_input]
    mov rdx, [current_bytes]
    call cuda_memcpy_htod
    mov r12, [contribution_idx]
    imul r12, CONTRIBUTION_ROW_BYTES
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 8
    mov eax, [contribution_plan_in + r12 + CONTRIBUTION_SCALE_BITS * 8]
    PUSH_ARG 16, rax
    mov rax, [current_values]
    PUSH_ARG 24, rax
    LAUNCH_1D f_scalar_mul, 16

    SET_PTR_ARG 0, 16
    SET_PTR_ARG 8, 8
    mov rax, [contribution_plan_in + r12 + CONTRIBUTION_DIVISOR * 8]
    PUSH_ARG 16, rax
    mov rax, [current_values]
    PUSH_ARG 24, rax
    LAUNCH_1D f_accum, 16
    inc qword [contribution_idx]
    jmp .contribution_loop
.contributions_done:

    lea rdi, [h_output]
    mov rsi, [d_ptrs + 16]
    mov rdx, [current_bytes]
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [output_fd]
    lea rsi, [h_output]
    mov rdx, [current_bytes]
    mov rcx, [reduction_plan_in + r14 + PLAN_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_bytes]
    jne fail
    inc qword [current_row]
    jmp .row_loop

.rows_done:
    mov rdi, [input_fd]
    call sys_close
    mov rdi, [output_fd]
    call sys_close
    xor r12, r12
.free_loop:
    cmp r12, 3
    jge .free_done
    mov rdi, [d_ptrs + r12 * 8]
    call cuda_mem_free
    inc r12
    jmp .free_loop
.free_done:
    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit

fail:
    mov rdi, 1
    call sys_exit
