%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_pread
extern sys_pwrite
extern sys_write
extern sys_close
extern sys_print

%ifndef PLAN_ROWS
%define PLAN_ROWS 12
%endif
%define PLAN_FIELDS 15
%define PLAN_ROW_BYTES (PLAN_FIELDS * 8)
%ifndef GATE_DIM0
%define GATE_DIM0 12
%endif
%ifndef GATE_DIM1
%define GATE_DIM1 12
%endif
%ifndef GATE_VALUES
%define GATE_VALUES 144
%endif
%define GATE_BYTES (GATE_VALUES * 4)
%ifndef FACTOR_VALUES
%define FACTOR_VALUES 12
%endif
%define FACTOR_BYTES (FACTOR_VALUES * 4)
%ifndef GATE_POLAR_TALL
%define GATE_POLAR_TALL 0
%endif
%ifndef GATE_VARIANCE_TALL
%define GATE_VARIANCE_TALL 1
%endif
%ifndef LARGE_DIM
%define LARGE_DIM 1536
%endif
%define LARGE_VALUES (LARGE_DIM * LARGE_DIM)
%define LARGE_BYTES (LARGE_VALUES * 4)
%define LARGE_FACTOR_BYTES (LARGE_DIM * 4)
%ifndef MAX_DIM
%define MAX_DIM 6144
%endif
%define MAX_VALUES (MAX_DIM * LARGE_DIM)
%define MAX_BYTES (MAX_VALUES * 4)
%define MAX_FACTOR_BYTES (MAX_DIM * 4)
%ifndef MATRIX_PLAN_ROWS
%define MATRIX_PLAN_ROWS 156
%endif
%define SCHEDULE_FIELDS 7
%define SCHEDULE_GROUPS 10
%define SCHEDULE_GROUP_BYTES (SCHEDULE_FIELDS * 4)
%define SCHEDULE_STEP_BYTES (SCHEDULE_GROUPS * SCHEDULE_GROUP_BYTES)
%ifndef GROUP_ID
%define GROUP_ID 6
%endif

%ifndef MUON_GATE_PLAN_BIN
%define MUON_GATE_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_muon_gate_plan_i64.bin"
%endif
%ifndef MUON_MATRIX_PLAN_BIN
%define MUON_MATRIX_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_muon_matrix_plan_i64.bin"
%endif
%ifndef OPTIMIZER_SCHEDULE_BIN
%define OPTIMIZER_SCHEDULE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_schedule_f32.bin"
%endif
%ifndef PARAMETER_SOURCE_BIN
%define PARAMETER_SOURCE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_frontier_parameter_source_f32.bin"
%endif

%define PLAN_ORDINAL 0
%define PLAN_LAYER 1
%define PLAN_SOURCE_OFFSET 4
%define PLAN_GRADIENT_OFFSET 5
%define PLAN_MOMENTUM_OFFSET 6
%define PLAN_SECOND_OFFSET 7
%define PLAN_PARAMETER_COUNT 8
%define PLAN_FACTOR_COUNT 9
%define PLAN_DIM0 10
%define PLAN_DIM1 11
%define PLAN_GROUP 12
%define PLAN_POLAR_TALL 13
%define PLAN_VARIANCE_TALL 14

section .data
    msg_ok db "D24 Muon gate optimizer pass completed", 10
    msg_ok_len equ $ - msg_ok
    ptx_src incbin "ptx/kernels.ptx"
    db 0

    momentum_name db "muon_momentum_nesterov_f32", 0
    row_square_name db "muon_row_square_sum_f32", 0
    reduce_name db "reduce_sum", 0
    normalize_name db "muon_normalize_f32", 0
    gram_name db "muon_gram_tiled_f32", 0
    matmul_name db "tiled_matmul_f32", 0
    combine_name db "muon_polar_combine_f32", 0
    polar_update_name db "muon_polar_update_f32", 0
    variance_name db "muon_factored_variance_f32", 0
    variance_update_name db "muon_variance_update_f32", 0
    apply_variance_name db "muon_apply_variance_f32", 0
    cautious_name db "muon_cautious_update_f32", 0

    gate_plan_in incbin MUON_GATE_PLAN_BIN
    matrix_plan_in incbin MUON_MATRIX_PLAN_BIN
    optimizer_schedule_in incbin OPTIMIZER_SCHEDULE_BIN
    parameter_source_file db PARAMETER_SOURCE_BIN, 0
    gradient_file db "tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_f32.bin", 0
    param_out_file db "tests/benchmark_schedule/d24_muon_gate_param_gpu_f32.bin", 0
    momentum_out_file db "tests/benchmark_schedule/d24_muon_gate_momentum_gpu_f32.bin", 0
    second_out_file db "tests/benchmark_schedule/d24_muon_gate_second_gpu_f32.bin", 0
    update_out_file db "tests/benchmark_schedule/d24_muon_gate_update_gpu_f32.bin", 0
    large_param_out_file db "tests/benchmark_schedule/d24_muon_large_param_gpu_f32.bin", 0
    large_momentum_out_file db "tests/benchmark_schedule/d24_muon_large_momentum_gpu_f32.bin", 0
    large_second_out_file db "tests/benchmark_schedule/d24_muon_large_second_gpu_f32.bin", 0
    large_update_out_file db "tests/benchmark_schedule/d24_muon_large_update_gpu_f32.bin", 0
    muon_step_file db "tests/benchmark_schedule/d24_muon_step_i64.bin", 0
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; multi-step carry: read prior param+momentum+second from this checkpoint
    ; instead of the frontier source / zeros, so momentum accumulates across
    ; steps (the base path zeros momentum every step -> single-step-from-zero).
    carried_checkpoint_in_file db MUON_CARRIED_CHECKPOINT_BIN, 0
%endif
%ifdef MUON_CHECKPOINT_OUT_BIN
    checkpoint_out_file db MUON_CHECKPOINT_OUT_BIN, 0
%else
    checkpoint_out_file db "tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin", 0
%endif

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
    source_fd resq 1
    gradient_fd resq 1
    output_fd resq 1
    checkpoint_fd resq 1
    muon_step_value resq 1
    schedule_step_base resq 1
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    checkpoint_in_fd resq 1
    h_moment resb GATE_BYTES
    h_second_carry resb FACTOR_BYTES
    h_large_moment resb MAX_BYTES
    h_large_second_carry resb MAX_FACTOR_BYTES
%endif
    current_row resq 1
    current_value_bytes resq 1
    current_factor_bytes resq 1
    muon_lr_bits resq 1
    muon_momentum_bits resq 1
    muon_beta2_bits resq 1
    muon_weight_decay_bits resq 1
    h_param resb GATE_BYTES
    h_grad resb GATE_BYTES
    h_zero resb GATE_BYTES
    h_param_out resb (PLAN_ROWS * GATE_BYTES)
    h_momentum_out resb (PLAN_ROWS * GATE_BYTES)
    h_second_out resb (PLAN_ROWS * FACTOR_BYTES)
    h_update_out resb (PLAN_ROWS * GATE_BYTES)
    h_large_param resb MAX_BYTES
    h_large_grad resb MAX_BYTES
    h_large_zero resb MAX_BYTES
    h_large_param_out resb LARGE_BYTES
    h_large_momentum_out resb LARGE_BYTES
    h_large_second_out resb LARGE_FACTOR_BYTES
    h_large_update_out resb LARGE_BYTES
    h_current_factor resb MAX_FACTOR_BYTES

section .text
global _start

%macro GET_FUNC 2
    lea rdi, [%1]
    mov rsi, [cu_module]
    lea rdx, [%2]
    call cuda_module_get_function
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
    cmp rax, 0
    jl fail
    mov [output_fd], rax
    mov rdi, rax
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [output_fd]
    call sys_close
%endmacro

%include "muon.inc"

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

    ALLOC_EMPTY 0, GATE_BYTES
    ALLOC_EMPTY 8, GATE_BYTES
    ALLOC_EMPTY 16, GATE_BYTES
    ALLOC_EMPTY 24, FACTOR_BYTES
    ALLOC_EMPTY 32, GATE_BYTES
    ALLOC_EMPTY 40, GATE_BYTES
    ALLOC_EMPTY 48, FACTOR_BYTES
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, GATE_BYTES
    ALLOC_EMPTY 72, GATE_BYTES
    ALLOC_EMPTY 80, GATE_BYTES
    ALLOC_EMPTY 88, GATE_BYTES
    ALLOC_EMPTY 96, FACTOR_BYTES
    ALLOC_EMPTY 104, FACTOR_BYTES
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4

    mov rdi, parameter_source_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [source_fd], rax
    mov rdi, gradient_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [gradient_fd], rax
    mov rdi, checkpoint_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_fd], rax

    ; select the optimizer schedule step (missing step file => step 1 => base 0,
    ; byte-identical to the original single-step behaviour)
    mov rdi, muon_step_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .muon_step_default
    mov r15, rax
    mov rdi, rax
    lea rsi, [muon_step_value]
    mov rdx, 8
    xor rcx, rcx
    call sys_pread
    cmp rax, 8
    jne fail
    mov rdi, r15
    call sys_close
    cmp qword [muon_step_value], 1
    jl fail
    jmp .muon_step_ready
.muon_step_default:
    mov qword [muon_step_value], 1
.muon_step_ready:
    mov rax, [muon_step_value]
    dec rax
    imul rax, SCHEDULE_STEP_BYTES
    mov [schedule_step_base], rax
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, carried_checkpoint_in_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_in_fd], rax
%endif

    mov rbx, [schedule_step_base]
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 0]
    mov [muon_lr_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 4]
    mov [muon_momentum_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 8]
    mov [muon_beta2_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 16]
    mov [muon_weight_decay_bits], rax

    mov qword [current_row], 0
.row_loop:
    mov r15, [current_row]
    cmp r15, PLAN_ROWS
    jge .row_done
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [gate_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_PARAMETER_COUNT * 8], GATE_VALUES
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_FACTOR_COUNT * 8], FACTOR_VALUES
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_DIM0 * 8], GATE_DIM0
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_DIM1 * 8], GATE_DIM1
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_GROUP * 8], GROUP_ID
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_POLAR_TALL * 8], GATE_POLAR_TALL
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_VARIANCE_TALL * 8], GATE_VARIANCE_TALL
    jne fail

%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; carry: param comes from the prior checkpoint (stored at GRADIENT_OFFSET)
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [gradient_fd]
    lea rsi, [h_grad]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, GATE_BYTES
    jne fail

    mov rdi, [d_ptrs + 0]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_grad]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; carry: momentum + factored second from the prior checkpoint
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_moment]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, GATE_BYTES
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_second_carry]
    mov rdx, FACTOR_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, FACTOR_BYTES
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_moment]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_second_carry]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_zero]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_zero]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_htod
%endif

    MUON_RUN_STEP GATE_DIM0, GATE_DIM1, GATE_POLAR_TALL, GATE_VARIANCE_TALL

    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_param_out + rax]
    mov rsi, [d_ptrs + 0]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_momentum_out + rax]
    mov rsi, [d_ptrs + 16]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, FACTOR_BYTES
    lea rdi, [h_second_out + rax]
    mov rsi, [d_ptrs + 24]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_update_out + rax]
    mov rsi, [d_ptrs + 40]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, GATE_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_param_out + rax]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, GATE_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_momentum_out + rax]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, FACTOR_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_second_out + rax]
    mov rdx, FACTOR_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, FACTOR_BYTES
    jne fail

    inc qword [current_row]
    jmp .row_loop
.row_done:
    xor r12, r12
.free_gate_loop:
    cmp r12, 16
    jge .free_gate_done
    mov rdi, [d_ptrs + r12 * 8]
    call cuda_mem_free
    inc r12
    jmp .free_gate_loop
.free_gate_done:
    ALLOC_EMPTY 0, MAX_BYTES
    ALLOC_EMPTY 8, MAX_BYTES
    ALLOC_EMPTY 16, MAX_BYTES
    ALLOC_EMPTY 24, MAX_FACTOR_BYTES
    ALLOC_EMPTY 32, MAX_BYTES
    ALLOC_EMPTY 40, MAX_BYTES
    ALLOC_EMPTY 48, MAX_FACTOR_BYTES
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, LARGE_BYTES
    ALLOC_EMPTY 72, LARGE_BYTES
    ALLOC_EMPTY 80, LARGE_BYTES
    ALLOC_EMPTY 88, MAX_BYTES
    ALLOC_EMPTY 96, MAX_FACTOR_BYTES
    ALLOC_EMPTY 104, MAX_FACTOR_BYTES
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4

    cmp qword [matrix_plan_in + PLAN_PARAMETER_COUNT * 8], LARGE_VALUES
    jne fail
    cmp qword [matrix_plan_in + PLAN_FACTOR_COUNT * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_DIM0 * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_DIM1 * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + PLAN_VARIANCE_TALL * 8], 1
    jne fail
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [gradient_fd]
    lea rsi, [h_large_grad]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_large_grad]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_moment]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_second_carry]
    mov rdx, LARGE_FACTOR_BYTES
    mov rcx, [matrix_plan_in + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_FACTOR_BYTES
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_moment]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_second_carry]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_zero]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_zero]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_htod
%endif

    MUON_RUN_STEP LARGE_DIM, LARGE_DIM, 0, 1

    lea rdi, [h_large_param_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_momentum_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_second_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_update_out]
    mov rsi, [d_ptrs + 40]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh

    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_param_out]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_momentum_out]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_second_out]
    mov rdx, LARGE_FACTOR_BYTES
    mov rcx, [matrix_plan_in + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_FACTOR_BYTES
    jne fail

    mov qword [current_row], 1
.matrix_row_loop:
    mov r15, [current_row]
    cmp r15, MATRIX_PLAN_ROWS
    jge .matrix_rows_done
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [matrix_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail

    mov rax, [matrix_plan_in + r14 + PLAN_PARAMETER_COUNT * 8]
    shl rax, 2
    mov [current_value_bytes], rax
    cmp rax, MAX_BYTES
    ja fail
    mov rax, [matrix_plan_in + r14 + PLAN_FACTOR_COUNT * 8]
    shl rax, 2
    mov [current_factor_bytes], rax
    cmp rax, MAX_FACTOR_BYTES
    ja fail

    mov rax, [matrix_plan_in + r14 + PLAN_GROUP * 8]
    cmp rax, SCHEDULE_GROUPS
    jae fail
    imul rax, SCHEDULE_GROUP_BYTES
    add rax, [schedule_step_base]
    mov edx, [optimizer_schedule_in + rax + 0]
    mov [muon_lr_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 4]
    mov [muon_momentum_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 8]
    mov [muon_beta2_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 16]
    mov [muon_weight_decay_bits], rdx

%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [gradient_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail

    mov rdi, [d_ptrs + 0]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_moment]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_second_carry]
    mov rdx, [current_factor_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, [current_factor_bytes]
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_moment]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_second_carry]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_zero]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_zero]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
%endif

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, [matrix_plan_in + r14 + PLAN_DIM0 * 8]
    mov rcx, [matrix_plan_in + r14 + PLAN_DIM1 * 8]
    cmp rax, GATE_DIM0
    jne .matrix_not_gate
    cmp rcx, GATE_DIM1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], GATE_POLAR_TALL
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], GATE_VARIANCE_TALL
    jne fail
    MUON_RUN_STEP GATE_DIM0, GATE_DIM1, GATE_POLAR_TALL, GATE_VARIANCE_TALL
    jmp .matrix_step_done
.matrix_not_gate:
    cmp rax, LARGE_DIM
    jne .matrix_tall
    cmp rcx, LARGE_DIM
    jne .matrix_wide
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP LARGE_DIM, LARGE_DIM, 0, 1
    jmp .matrix_step_done
.matrix_wide:
    cmp rcx, MAX_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 0
    jne fail
    MUON_RUN_STEP LARGE_DIM, MAX_DIM, 0, 0
    jmp .matrix_step_done
.matrix_tall:
    cmp rax, MAX_DIM
    jne fail
    cmp rcx, LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP MAX_DIM, LARGE_DIM, 1, 1
.matrix_step_done:
    lea rdi, [h_large_param]
    mov rsi, [d_ptrs + 0]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    lea rdi, [h_large_grad]
    mov rsi, [d_ptrs + 16]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    lea rdi, [h_current_factor]
    mov rsi, [d_ptrs + 24]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_dtoh

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_current_factor]
    mov rdx, [current_factor_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_factor_bytes]
    jne fail

    inc qword [current_row]
    jmp .matrix_row_loop
.matrix_rows_done:

    mov rdi, [source_fd]
    call sys_close
    mov rdi, [gradient_fd]
    call sys_close
    mov rdi, [checkpoint_fd]
    call sys_close

    WRITE_OUTPUT param_out_file, h_param_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT momentum_out_file, h_momentum_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT second_out_file, h_second_out, (PLAN_ROWS * FACTOR_BYTES)
    WRITE_OUTPUT update_out_file, h_update_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT large_param_out_file, h_large_param_out, LARGE_BYTES
    WRITE_OUTPUT large_momentum_out_file, h_large_momentum_out, LARGE_BYTES
    WRITE_OUTPUT large_second_out_file, h_large_second_out, LARGE_FACTOR_BYTES
    WRITE_OUTPUT large_update_out_file, h_large_update_out, LARGE_BYTES

    xor r12, r12
.free_loop:
    cmp r12, 16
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
