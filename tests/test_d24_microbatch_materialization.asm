%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_pread
extern sys_write
extern sys_close
extern sys_print

%define MICRO_BATCH_ROWS 40
%define MICRO_BATCH_FIELDS 12
%define MICRO_BATCH_ROW_BYTES (MICRO_BATCH_FIELDS * 8)
%define MICRO_SPLIT_ID 0
%define MICRO_ORDINAL 1
%define MICRO_MICROSTEP 2
%define MICRO_RANK 3
%define MICRO_GLOBAL_TOKEN_OFFSET 4
%define MICRO_STREAM_TOKEN_OFFSET 5
%define MICRO_TARGET_TOKEN_OFFSET 6
%define MICRO_TOKEN_COUNT 7
%define MICRO_SEQUENCE_COUNT 9
%define MICRO_SEQ_LEN 10
%define MICRO_DEVICE_BATCH_SIZE 11

%define TOPOLOGY_ROWS 175
%define DEVICE_SLOT_INDEX_FIELDS 5
%define PERSISTENT_PTR_SLOTS (TOPOLOGY_ROWS * DEVICE_SLOT_INDEX_FIELDS)
%define ACTIVATION_WORKSPACE_PLAN_ROWS 67
%define TOTAL_PTR_SLOTS (PERSISTENT_PTR_SLOTS + ACTIVATION_WORKSPACE_PLAN_ROWS)
%define PTR_TABLE_BYTES (TOTAL_PTR_SLOTS * 8)
%define ACTIVATION_WORKSPACE_PLAN_FIELDS 10
%define ACTIVATION_WORKSPACE_PLAN_ROW_BYTES (ACTIVATION_WORKSPACE_PLAN_FIELDS * 8)
%define ACT_BUFFER_KIND_ID 0
%define ACT_WORKSPACE_SLOT 3
%define ACT_ELEMENT_COUNT 4
%define ACT_BYTE_COUNT 5
%define ACT_TOKENS_ROW 0
%define ACT_TARGETS_ROW 1
%define ACT_KIND_TOKENS 0
%define ACT_KIND_TARGETS 1

%define TOKEN_COUNT 32768
%define SLICE_TOKENS (TOKEN_COUNT + 1)
%define TOKEN_BYTES (TOKEN_COUNT * 4)
%define SLICE_BYTES (SLICE_TOKENS * 4)
%define TOKEN_OUTPUT_BYTES (MICRO_BATCH_ROWS * TOKEN_BYTES)
%define THREADS_1D 256
%define GRID_BLOCKS ((TOKEN_COUNT + THREADS_1D - 1) / THREADS_1D)
%define META_VALUES 14
%define META_ROW_BYTES (META_VALUES * 8)
%define META_BYTES (MICRO_BATCH_ROWS * META_ROW_BYTES)

section .data
    msg_ok db "D24 microbatch materialization test wrote outputs", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "D24 microbatch materialization test failed", 10
    msg_fail_len equ $ - msg_fail

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    batch_kernel_name db "token_batch_current_offset_batch", 0
    microbatch_plan_in incbin "tests/benchmark_schedule/nanochat_d24_speedrun_microbatch_plan_i64.bin"
    activation_workspace_plan_in incbin "tests/benchmark_schedule/nanochat_d24_speedrun_activation_workspace_plan_i64.bin"

    train_corpus_file db "tests/benchmark_schedule/d24_microbatch_train_corpus_i32.bin", 0
    val_corpus_file db "tests/benchmark_schedule/d24_microbatch_val_corpus_i32.bin", 0
    tokens_out_file db "tests/benchmark_schedule/d24_microbatch_tokens_gpu_i32.bin", 0
    targets_out_file db "tests/benchmark_schedule/d24_microbatch_targets_gpu_i32.bin", 0
    meta_out_file db "tests/benchmark_schedule/d24_microbatch_gpu_meta_i64.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_batch resq 1
    d_slice resq 1
    d_ptrs resq TOTAL_PTR_SLOTS
    kernel_args resq 8
    fd resq 1
    train_fd resq 1
    val_fd resq 1
    current_row resq 1
    current_row_offset resq 1
    current_token_offset resq 1
    base_step_param resd 1
    batch_size_param resd 1
    seq_len_param resd 1
    split_offset_param resd 1
    h_slice resb SLICE_BYTES
    gpu_meta resb META_BYTES
    h_tokens resb TOKEN_OUTPUT_BYTES
    h_targets resb TOKEN_OUTPUT_BYTES

section .text
global _start

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail

    mov rdi, [fd]
    call sys_close
%endmacro

_start:
    mov rdi, train_corpus_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [train_fd], rax

    mov rdi, val_corpus_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [val_fd], rax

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

    lea rdi, [f_batch]
    mov rsi, [cu_module]
    lea rdx, [batch_kernel_name]
    call cuda_module_get_function

    lea rdi, [d_slice]
    mov rsi, SLICE_BYTES
    call cuda_mem_alloc
    cmp qword [d_slice], 0
    je fail

    cmp qword [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BUFFER_KIND_ID * 8], ACT_KIND_TOKENS
    jne fail
    cmp qword [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BUFFER_KIND_ID * 8], ACT_KIND_TARGETS
    jne fail
    cmp qword [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_ELEMENT_COUNT * 8], TOKEN_COUNT
    jne fail
    cmp qword [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_ELEMENT_COUNT * 8], TOKEN_COUNT
    jne fail
    cmp qword [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BYTE_COUNT * 8], TOKEN_BYTES
    jne fail
    cmp qword [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BYTE_COUNT * 8], TOKEN_BYTES
    jne fail

    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    lea rdi, [d_ptrs + r14]
    mov rsi, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_ptrs + r14], 0
    je fail

    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    cmp r15, PTR_TABLE_BYTES
    jae fail
    lea rdi, [d_ptrs + r15]
    mov rsi, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_ptrs + r15], 0
    je fail

    mov qword [current_row], 0
.row_loop:
    mov r12, [current_row]
    cmp r12, MICRO_BATCH_ROWS
    jge .row_done

    mov r13, r12
    imul r13, MICRO_BATCH_ROW_BYTES
    mov [current_row_offset], r13

    cmp [microbatch_plan_in + r13 + MICRO_ORDINAL * 8], r12
    jne fail
    mov rax, [microbatch_plan_in + r13 + MICRO_TARGET_TOKEN_OFFSET * 8]
    mov rbx, [microbatch_plan_in + r13 + MICRO_STREAM_TOKEN_OFFSET * 8]
    inc rbx
    cmp rax, rbx
    jne fail
    cmp qword [microbatch_plan_in + r13 + MICRO_TOKEN_COUNT * 8], TOKEN_COUNT
    jne fail
    mov rax, [microbatch_plan_in + r13 + MICRO_SEQUENCE_COUNT * 8]
    imul rax, [microbatch_plan_in + r13 + MICRO_SEQ_LEN * 8]
    cmp rax, TOKEN_COUNT
    jne fail
    mov rax, [microbatch_plan_in + r13 + MICRO_SEQUENCE_COUNT * 8]
    cmp rax, [microbatch_plan_in + r13 + MICRO_DEVICE_BATCH_SIZE * 8]
    jne fail

    mov rdi, [train_fd]
    cmp qword [microbatch_plan_in + r13 + MICRO_SPLIT_ID * 8], 0
    je .fd_ready
    cmp qword [microbatch_plan_in + r13 + MICRO_SPLIT_ID * 8], 1
    jne fail
    mov rdi, [val_fd]
.fd_ready:
    mov rcx, [microbatch_plan_in + r13 + MICRO_GLOBAL_TOKEN_OFFSET * 8]
    shl rcx, 2
    lea rsi, [h_slice]
    mov rdx, SLICE_BYTES
    call sys_pread
    cmp rax, SLICE_BYTES
    jne fail

    mov rdi, [d_slice]
    lea rsi, [h_slice]
    mov rdx, SLICE_BYTES
    call cuda_memcpy_htod

    mov dword [base_step_param], 0
    mov r13, [current_row_offset]
    mov eax, [microbatch_plan_in + r13 + MICRO_DEVICE_BATCH_SIZE * 8]
    mov [batch_size_param], eax
    mov eax, [microbatch_plan_in + r13 + MICRO_SEQ_LEN * 8]
    mov [seq_len_param], eax
    mov dword [split_offset_param], 0

    lea rax, [d_slice]
    mov [kernel_args + 0 * 8], rax
    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 2 * 8], rax
    lea rax, [base_step_param]
    mov [kernel_args + 3 * 8], rax
    lea rax, [batch_size_param]
    mov [kernel_args + 4 * 8], rax
    lea rax, [seq_len_param]
    mov [kernel_args + 5 * 8], rax
    lea rax, [split_offset_param]
    mov [kernel_args + 6 * 8], rax

    mov rdi, [f_batch]
    mov rsi, GRID_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, THREADS_1D
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [current_row]
    mov r13, r12
    imul r13, TOKEN_BYTES
    mov [current_token_offset], r13

    lea rdi, [h_tokens + r13]
    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rsi, [d_ptrs + r14]
    mov rdx, TOKEN_BYTES
    call cuda_memcpy_dtoh
    mov r13, [current_token_offset]
    lea rdi, [h_targets + r13]
    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rsi, [d_ptrs + r15]
    mov rdx, TOKEN_BYTES
    call cuda_memcpy_dtoh

    mov r12, [current_row]
    mov r13, r12
    imul r13, MICRO_BATCH_ROW_BYTES
    mov r14, r12
    imul r14, META_ROW_BYTES

    mov [gpu_meta + r14 + 0 * 8], r12
    mov rax, [microbatch_plan_in + r13 + MICRO_SPLIT_ID * 8]
    mov [gpu_meta + r14 + 1 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_MICROSTEP * 8]
    mov [gpu_meta + r14 + 2 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_RANK * 8]
    mov [gpu_meta + r14 + 3 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_STREAM_TOKEN_OFFSET * 8]
    mov [gpu_meta + r14 + 4 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_TARGET_TOKEN_OFFSET * 8]
    mov [gpu_meta + r14 + 5 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_TOKEN_COUNT * 8]
    mov [gpu_meta + r14 + 6 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_SEQUENCE_COUNT * 8]
    mov [gpu_meta + r14 + 7 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_SEQ_LEN * 8]
    mov [gpu_meta + r14 + 8 * 8], rax
    mov rax, [microbatch_plan_in + r13 + MICRO_DEVICE_BATCH_SIZE * 8]
    mov [gpu_meta + r14 + 9 * 8], rax
    mov rax, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov [gpu_meta + r14 + 10 * 8], rax
    mov rax, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov [gpu_meta + r14 + 11 * 8], rax

    mov r15, [current_token_offset]
    xor rcx, rcx
    xor rax, rax
.token_sum_loop:
    cmp rcx, TOKEN_COUNT
    jge .token_sum_done
    movsxd rdx, dword [h_tokens + r15 + rcx * 4]
    add rax, rdx
    inc rcx
    jmp .token_sum_loop
.token_sum_done:
    mov [gpu_meta + r14 + 12 * 8], rax

    xor rcx, rcx
    xor rax, rax
.target_sum_loop:
    cmp rcx, TOKEN_COUNT
    jge .target_sum_done
    movsxd rdx, dword [h_targets + r15 + rcx * 4]
    add rax, rdx
    inc rcx
    jmp .target_sum_loop
.target_sum_done:
    mov [gpu_meta + r14 + 13 * 8], rax

    inc qword [current_row]
    jmp .row_loop

.row_done:
    WRITE_OUTPUT tokens_out_file, h_tokens, TOKEN_OUTPUT_BYTES
    WRITE_OUTPUT targets_out_file, h_targets, TOKEN_OUTPUT_BYTES
    WRITE_OUTPUT meta_out_file, gpu_meta, META_BYTES

    mov rdi, [d_slice]
    call cuda_mem_free
    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rdi, [d_ptrs + r14]
    call cuda_mem_free
    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rdi, [d_ptrs + r15]
    call cuda_mem_free
    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
    mov rdi, [train_fd]
    call sys_close
    mov rdi, [val_fd]
    call sys_close

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    xor rdi, rdi
    call sys_exit

fail:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, 1
    call sys_exit
