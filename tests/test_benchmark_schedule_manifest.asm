%include "sys.inc"

extern sys_exit
extern sys_open
extern sys_read
extern sys_write
extern sys_close
extern sys_print

%define I64_FIELDS 29
%define SCHEDULE_BYTES (I64_FIELDS * 8)
%define TOPOLOGY_META_FIELDS 22
%define TOPOLOGY_META_BYTES (TOPOLOGY_META_FIELDS * 8)
%define TOPOLOGY_ROW_FIELDS 8
%define TOPOLOGY_ROWS 175
%define TOPOLOGY_ROW_BYTES (TOPOLOGY_ROW_FIELDS * 8)
%define TOPOLOGY_BYTES (TOPOLOGY_ROWS * TOPOLOGY_ROW_BYTES)
%define CHECKPOINT_INDEX_FIELDS 11
%define CHECKPOINT_INDEX_ROWS 525
%define CHECKPOINT_INDEX_ROW_BYTES (CHECKPOINT_INDEX_FIELDS * 8)
%define CHECKPOINT_INDEX_BYTES (CHECKPOINT_INDEX_ROWS * CHECKPOINT_INDEX_ROW_BYTES)
%define DEVICE_SLOT_INDEX_FIELDS 5
%define DEVICE_SLOT_INDEX_ROW_BYTES (DEVICE_SLOT_INDEX_FIELDS * 8)
%define DEVICE_SLOT_INDEX_BYTES (TOPOLOGY_ROWS * DEVICE_SLOT_INDEX_ROW_BYTES)
%define ALLOCATION_PLAN_FIELDS 14
%define ALLOCATION_PLAN_ROWS (TOPOLOGY_ROWS * DEVICE_SLOT_INDEX_FIELDS)
%define ALLOCATION_PLAN_ROW_BYTES (ALLOCATION_PLAN_FIELDS * 8)
%define ALLOCATION_PLAN_BYTES (ALLOCATION_PLAN_ROWS * ALLOCATION_PLAN_ROW_BYTES)
%define LAYER_PARAM_INDEX_FIELDS 21
%define LAYER_PARAM_INDEX_ROWS 24
%define LAYER_PARAM_INDEX_ROW_BYTES (LAYER_PARAM_INDEX_FIELDS * 8)
%define LAYER_PARAM_INDEX_BYTES (LAYER_PARAM_INDEX_ROWS * LAYER_PARAM_INDEX_ROW_BYTES)
%define ACTIVATION_WORKSPACE_PLAN_FIELDS 10
%define ACTIVATION_WORKSPACE_PLAN_ROWS 67
%define ACTIVATION_WORKSPACE_PLAN_ROW_BYTES (ACTIVATION_WORKSPACE_PLAN_FIELDS * 8)
%define ACTIVATION_WORKSPACE_PLAN_BYTES (ACTIVATION_WORKSPACE_PLAN_ROWS * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES)
%define MANIFEST_VALUES 8
%define MANIFEST_BYTES (MANIFEST_VALUES * 8)
%define TOPOLOGY_CHECK_VALUES 8
%define TOPOLOGY_CHECK_BYTES (TOPOLOGY_CHECK_VALUES * 8)
%define CHECKPOINT_CHECK_VALUES 8
%define CHECKPOINT_CHECK_BYTES (CHECKPOINT_CHECK_VALUES * 8)
%define DEVICE_SLOT_CHECK_VALUES 8
%define DEVICE_SLOT_CHECK_BYTES (DEVICE_SLOT_CHECK_VALUES * 8)
%define ALLOCATION_CHECK_VALUES 8
%define ALLOCATION_CHECK_BYTES (ALLOCATION_CHECK_VALUES * 8)
%define LAYER_PARAM_CHECK_VALUES 8
%define LAYER_PARAM_CHECK_BYTES (LAYER_PARAM_CHECK_VALUES * 8)
%define ACTIVATION_CHECK_VALUES 8
%define ACTIVATION_CHECK_BYTES (ACTIVATION_CHECK_VALUES * 8)
%define RUNTIME_POLICY_FIELDS 8
%define RUNTIME_POLICY_ROWS 3
%define RUNTIME_POLICY_ROW_BYTES (RUNTIME_POLICY_FIELDS * 8)
%define RUNTIME_POLICY_BYTES (RUNTIME_POLICY_ROWS * RUNTIME_POLICY_ROW_BYTES)
%define RUNTIME_POLICY_CHECK_VALUES (RUNTIME_POLICY_ROWS * RUNTIME_POLICY_FIELDS)
%define RUNTIME_POLICY_CHECK_BYTES (RUNTIME_POLICY_CHECK_VALUES * 8)
%define PARAMETER_PROBE_FIELDS 15
%define PARAMETER_PROBE_BYTES (PARAMETER_PROBE_FIELDS * 8)
%define PARAMETER_PROBE_CHECK_VALUES 8
%define PARAMETER_PROBE_CHECK_BYTES (PARAMETER_PROBE_CHECK_VALUES * 8)
%define PARAMETER_STAGE_PLAN_FIELDS 15
%define PARAMETER_STAGE_PLAN_ROWS 17
%define PARAMETER_STAGE_PLAN_ROW_BYTES (PARAMETER_STAGE_PLAN_FIELDS * 8)
%define PARAMETER_STAGE_PLAN_BYTES (PARAMETER_STAGE_PLAN_ROWS * PARAMETER_STAGE_PLAN_ROW_BYTES)
%define PARAMETER_STAGE_CHECK_VALUES 8
%define PARAMETER_STAGE_CHECK_BYTES (PARAMETER_STAGE_CHECK_VALUES * 8)
%define OPTIMIZER_GROUP_FIELDS 6
%define OPTIMIZER_GROUP_ROWS 10
%define OPTIMIZER_GROUP_ROW_BYTES (OPTIMIZER_GROUP_FIELDS * 8)
%define OPTIMIZER_GROUP_BYTES (OPTIMIZER_GROUP_ROWS * OPTIMIZER_GROUP_ROW_BYTES)
%define OPTIMIZER_SCHEDULE_FIELDS 7
%define OPTIMIZER_SCHEDULE_GROUP_ROW_BYTES (OPTIMIZER_SCHEDULE_FIELDS * 4)
%define OPTIMIZER_SCHEDULE_STEP_BYTES (OPTIMIZER_GROUP_ROWS * OPTIMIZER_SCHEDULE_GROUP_ROW_BYTES)
%define OPTIMIZER_SCHEDULE_STEPS 5568
%define OPTIMIZER_SCHEDULE_BYTES (OPTIMIZER_SCHEDULE_STEPS * OPTIMIZER_SCHEDULE_STEP_BYTES)
%define OPTIMIZER_STATE_FIELDS 10
%define OPTIMIZER_STATE_ROWS (TOPOLOGY_ROWS * 3)
%define OPTIMIZER_STATE_ROW_BYTES (OPTIMIZER_STATE_FIELDS * 8)
%define OPTIMIZER_STATE_BYTES (OPTIMIZER_STATE_ROWS * OPTIMIZER_STATE_ROW_BYTES)
%define OPTIMIZER_CHECK_VALUES 10
%define OPTIMIZER_CHECK_BYTES (OPTIMIZER_CHECK_VALUES * 8)

%define IDX_DEPTH 0
%define IDX_SEQ_LEN 3
%define IDX_TOTAL_BATCH_SIZE 19
%define IDX_NUM_ITERATIONS 20
%define IDX_TOTAL_TOKENS 21
%define IDX_DEVICE_BATCH_SIZE 22
%define IDX_WORLD_SIZE 23
%define IDX_GRAD_ACCUM_STEPS 24
%define IDX_EVAL_TOKENS 25
%define IDX_EVAL_STEPS 26
%define IDX_WARMDOWN_ITERS 28

%define IDX_WTE_PARAMS 11
%define IDX_TOTAL_PARAMS 16
%define IDX_SCALING_PARAMS 17

%define META_DEPTH 0
%define META_MODEL_DIM 1
%define META_TENSOR_COUNT 9
%define META_CHECKPOINT_STATE_COUNT 10
%define META_CHECKPOINT_INDEX_ROWS 11
%define META_PARAM_VALUES 12
%define META_CHECKPOINT_VALUES 13
%define META_OPTIMIZER_GROUP_COUNT 14
%define META_TOTAL_PARAMS 20
%define META_SCALING_PARAMS 21

%define ROW_TENSOR_ID 0
%define ROW_KIND_ID 1
%define ROW_LAYER_IDX 2
%define ROW_OPTIMIZER_GROUP_ID 3
%define ROW_OFFSET 4
%define ROW_COUNT 5
%define ROW_DIM0 6
%define ROW_DIM1 7

%define KIND_ATTN_C_Q 2
%define KIND_ATTN_C_K 3
%define KIND_ATTN_C_V 4
%define KIND_ATTN_C_PROJ 5
%define KIND_MLP_C_FC 6
%define KIND_MLP_C_PROJ 7
%define KIND_ATTN_VE_GATE 8
%define KIND_VALUE_EMBED 9
%define KIND_RESID_LAMBDAS 10

%define CP_TENSOR_ID 0
%define CP_STATE_ID 1
%define CP_TOPOLOGY_ROW 2
%define CP_PARAM_OFFSET 3
%define CP_CHECKPOINT_OFFSET 4
%define CP_COUNT 5
%define CP_KIND_ID 6
%define CP_LAYER_IDX 7
%define CP_OPTIMIZER_GROUP_ID 8
%define CP_DIM0 9
%define CP_DIM1 10

%define SLOT_PARAM 0
%define SLOT_ACCUM_GRAD 1
%define SLOT_SCRATCH_GRAD 2
%define SLOT_OPTIM_M 3
%define SLOT_OPTIM_V 4

%define ALLOC_TENSOR_ID 0
%define ALLOC_BUFFER_KIND_ID 1
%define ALLOC_TOPOLOGY_ROW 2
%define ALLOC_STATE_ID 3
%define ALLOC_DEVICE_SLOT 4
%define ALLOC_PARAM_OFFSET 5
%define ALLOC_CHECKPOINT_OFFSET 6
%define ALLOC_COUNT 7
%define ALLOC_BYTE_COUNT 8
%define ALLOC_KIND_ID 9
%define ALLOC_LAYER_IDX 10
%define ALLOC_OPTIMIZER_GROUP_ID 11
%define ALLOC_DIM0 12
%define ALLOC_DIM1 13

%define BUFFER_PARAM 0
%define BUFFER_ACCUM_GRAD 1
%define BUFFER_SCRATCH_GRAD 2
%define BUFFER_OPTIM_M 3
%define BUFFER_OPTIM_V 4

%define LAYER_LAYER_IDX 0
%define LAYER_ATTENTION_WINDOW 1
%define LAYER_HAS_VALUE_EMBED 2
%define LAYER_Q_ROW 3
%define LAYER_K_ROW 4
%define LAYER_V_ROW 5
%define LAYER_PROJ_ROW 6
%define LAYER_VE_GATE_ROW 7
%define LAYER_MLP_FC_ROW 8
%define LAYER_MLP_PROJ_ROW 9
%define LAYER_VALUE_EMBED_ROW 10
%define LAYER_Q_SLOT 11
%define LAYER_K_SLOT 12
%define LAYER_V_SLOT 13
%define LAYER_PROJ_SLOT 14
%define LAYER_VE_GATE_SLOT 15
%define LAYER_MLP_FC_SLOT 16
%define LAYER_MLP_PROJ_SLOT 17
%define LAYER_VALUE_EMBED_SLOT 18
%define LAYER_RESID_LAMBDA_PARAM_OFFSET 19
%define LAYER_X0_LAMBDA_PARAM_OFFSET 20

%define D24_RESID_LAMBDAS_ROW 158
%define D24_X0_LAMBDAS_ROW 159

%define ACT_KIND_TOKENS 0
%define ACT_KIND_TARGETS 1
%define ACT_KIND_LOSS 2
%define ACT_KIND_VAL_LOSS 3
%define ACT_KIND_SAVED_HIDDEN 4
%define ACT_SCOPE_GLOBAL 0
%define ACT_SCOPE_SAVED 1
%define ACT_SCOPE_REUSABLE 2
%define DTYPE_F32 0
%define DTYPE_I32 1

%define ACT_BUFFER_KIND_ID 0
%define ACT_SCOPE_KIND_ID 1
%define ACT_LAYER_IDX 2
%define ACT_WORKSPACE_SLOT 3
%define ACT_ELEMENT_COUNT 4
%define ACT_BYTE_COUNT 5
%define ACT_DTYPE_ID 6
%define ACT_DIM0 7
%define ACT_DIM1 8
%define ACT_DIM2 9

%define D24_WORKSPACE_SLOT_BASE (TOPOLOGY_ROWS * DEVICE_SLOT_INDEX_FIELDS * 8)

%define POLICY_VERSION 0
%define POLICY_PERSISTENT_ROW_MAX_BYTES 1
%define POLICY_WORKSPACE_ROW_MAX_BYTES 2
%define POLICY_RESIDENCY_CAP_BYTES 3
%define POLICY_REQUIRE_CAP_WITHIN_FREE_BYTES 4
%define POLICY_ALLOCATION_TIER_ID 5
%define POLICY_PERSISTENT_ALLOCATION_ROWS 6
%define POLICY_ACTIVATION_WORKSPACE_ROWS 7

%define PARAM_PROBE_TOPOLOGY_ROW 0
%define PARAM_PROBE_PARAM_ALLOCATION_ROW 1
%define PARAM_PROBE_SCRATCH_ALLOCATION_ROW 2
%define PARAM_PROBE_PARAM_SLOT 3
%define PARAM_PROBE_SCRATCH_SLOT 4
%define PARAM_PROBE_CHECKPOINT_ROW 5
%define PARAM_PROBE_CHECKPOINT_OFFSET 6
%define PARAM_PROBE_PARAM_OFFSET 7
%define PARAM_PROBE_COUNT 8
%define PARAM_PROBE_BYTE_COUNT 9
%define PARAM_PROBE_KIND_ID 10
%define PARAM_PROBE_LAYER_IDX 11
%define PARAM_PROBE_DIM0 12
%define PARAM_PROBE_DIM1 13
%define PARAM_PROBE_VALUES 14

%define OPT_GROUP_ID 0
%define OPT_GROUP_KIND 1
%define OPT_GROUP_DIM0 2
%define OPT_GROUP_DIM1 3
%define OPT_GROUP_NS_STEPS 4
%define OPT_GROUP_REDUCTION_DIM 5

%define OPT_KIND_ADAMW 0
%define OPT_KIND_MUON 1

%define OPT_STATE_TENSOR_ID 0
%define OPT_STATE_STATE_ID 1
%define OPT_STATE_TOPOLOGY_ROW 2
%define OPT_STATE_OFFSET 3
%define OPT_STATE_COUNT 4
%define OPT_STATE_GROUP_ID 7
%define OPT_STATE_DIM0 8
%define OPT_STATE_DIM1 9

section .data
    msg_ok db "Benchmark schedule manifest test passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Benchmark schedule manifest test failed", 10
    msg_fail_len equ $ - msg_fail

    schedule_file db "tests/benchmark_schedule/nanochat_d24_speedrun_schedule_i64.bin", 0
    topology_meta_file db "tests/benchmark_schedule/nanochat_d24_speedrun_topology_meta_i64.bin", 0
    topology_rows_file db "tests/benchmark_schedule/nanochat_d24_speedrun_topology_rows_i64.bin", 0
    checkpoint_index_file db "tests/benchmark_schedule/nanochat_d24_speedrun_checkpoint_index_i64.bin", 0
    device_slot_index_file db "tests/benchmark_schedule/nanochat_d24_speedrun_device_slot_index_i64.bin", 0
    allocation_plan_file db "tests/benchmark_schedule/nanochat_d24_speedrun_allocation_plan_i64.bin", 0
    layer_param_index_file db "tests/benchmark_schedule/nanochat_d24_speedrun_layer_param_index_i64.bin", 0
    activation_workspace_plan_file db "tests/benchmark_schedule/nanochat_d24_speedrun_activation_workspace_plan_i64.bin", 0
    runtime_policy_file db "tests/benchmark_schedule/nanochat_d24_speedrun_runtime_policy_i64.bin", 0
    parameter_probe_file db "tests/benchmark_schedule/nanochat_d24_speedrun_parameter_probe_i64.bin", 0
    parameter_stage_plan_file db "tests/benchmark_schedule/nanochat_d24_speedrun_parameter_stage_plan_i64.bin", 0
    optimizer_group_file db "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_group_index_i64.bin", 0
    optimizer_schedule_file db "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_schedule_f32.bin", 0
    optimizer_state_file db "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_state_index_i64.bin", 0
    manifest_file db "tests/benchmark_schedule/manifest_checked_i64.bin", 0
    topology_check_file db "tests/benchmark_schedule/topology_checked_i64.bin", 0
    checkpoint_check_file db "tests/benchmark_schedule/checkpoint_index_checked_i64.bin", 0
    device_slot_check_file db "tests/benchmark_schedule/device_slot_checked_i64.bin", 0
    allocation_check_file db "tests/benchmark_schedule/allocation_plan_checked_i64.bin", 0
    layer_param_check_file db "tests/benchmark_schedule/layer_param_index_checked_i64.bin", 0
    activation_check_file db "tests/benchmark_schedule/activation_workspace_plan_checked_i64.bin", 0
    runtime_policy_check_file db "tests/benchmark_schedule/runtime_policy_checked_i64.bin", 0
    parameter_probe_check_file db "tests/benchmark_schedule/parameter_probe_checked_i64.bin", 0
    parameter_stage_check_file db "tests/benchmark_schedule/parameter_stage_plan_checked_i64.bin", 0
    optimizer_check_file db "tests/benchmark_schedule/optimizer_schedule_checked_i64.bin", 0

section .bss
    fd resq 1
    schedule_buf resq I64_FIELDS
    topology_meta_buf resq TOPOLOGY_META_FIELDS
    topology_rows_buf resb TOPOLOGY_BYTES
    checkpoint_index_buf resb CHECKPOINT_INDEX_BYTES
    device_slot_index_buf resb DEVICE_SLOT_INDEX_BYTES
    allocation_plan_buf resb ALLOCATION_PLAN_BYTES
    layer_param_index_buf resb LAYER_PARAM_INDEX_BYTES
    activation_workspace_plan_buf resb ACTIVATION_WORKSPACE_PLAN_BYTES
    runtime_policy_buf resq RUNTIME_POLICY_CHECK_VALUES
    parameter_probe_buf resq PARAMETER_PROBE_FIELDS
    parameter_stage_plan_buf resb PARAMETER_STAGE_PLAN_BYTES
    optimizer_group_buf resb OPTIMIZER_GROUP_BYTES
    optimizer_schedule_buf resb OPTIMIZER_SCHEDULE_BYTES
    optimizer_state_buf resb OPTIMIZER_STATE_BYTES
    manifest_buf resq MANIFEST_VALUES
    topology_check_buf resq TOPOLOGY_CHECK_VALUES
    checkpoint_check_buf resq CHECKPOINT_CHECK_VALUES
    device_slot_check_buf resq DEVICE_SLOT_CHECK_VALUES
    allocation_check_buf resq ALLOCATION_CHECK_VALUES
    layer_param_check_buf resq LAYER_PARAM_CHECK_VALUES
    activation_check_buf resq ACTIVATION_CHECK_VALUES
    runtime_policy_check_buf resq RUNTIME_POLICY_CHECK_VALUES
    parameter_probe_check_buf resq PARAMETER_PROBE_CHECK_VALUES
    parameter_stage_check_buf resq PARAMETER_STAGE_CHECK_VALUES
    optimizer_check_buf resq OPTIMIZER_CHECK_VALUES

section .text
global _start

%macro READ_INPUT 3
    mov rdi, %1
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_read
    cmp rax, %3
    jne fail

    mov rdi, [fd]
    call sys_close
%endmacro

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

%macro CHECK_LAYER_ROW_SLOT 3
    mov rax, [layer_param_index_buf + r10 + %1 * 8]
    cmp rax, 0
    jl fail
    cmp rax, TOPOLOGY_ROWS
    jge fail
    mov r11, rax
    imul r11, TOPOLOGY_ROW_BYTES
    mov rbx, [topology_rows_buf + r11 + ROW_KIND_ID * 8]
    cmp rbx, %3
    jne fail
    mov rbx, [topology_rows_buf + r11 + ROW_LAYER_IDX * 8]
    cmp rbx, rcx
    jne fail
    mov r11, rax
    imul r11, DEVICE_SLOT_INDEX_ROW_BYTES
    mov rbx, [device_slot_index_buf + r11 + SLOT_PARAM * 8]
    cmp rbx, [layer_param_index_buf + r10 + %2 * 8]
    jne fail
%endmacro

_start:
    READ_INPUT schedule_file, schedule_buf, SCHEDULE_BYTES
    READ_INPUT topology_meta_file, topology_meta_buf, TOPOLOGY_META_BYTES
    READ_INPUT topology_rows_file, topology_rows_buf, TOPOLOGY_BYTES
    READ_INPUT checkpoint_index_file, checkpoint_index_buf, CHECKPOINT_INDEX_BYTES
    READ_INPUT device_slot_index_file, device_slot_index_buf, DEVICE_SLOT_INDEX_BYTES
    READ_INPUT allocation_plan_file, allocation_plan_buf, ALLOCATION_PLAN_BYTES
    READ_INPUT layer_param_index_file, layer_param_index_buf, LAYER_PARAM_INDEX_BYTES
    READ_INPUT activation_workspace_plan_file, activation_workspace_plan_buf, ACTIVATION_WORKSPACE_PLAN_BYTES
    READ_INPUT runtime_policy_file, runtime_policy_buf, RUNTIME_POLICY_BYTES
    READ_INPUT parameter_probe_file, parameter_probe_buf, PARAMETER_PROBE_BYTES
    READ_INPUT parameter_stage_plan_file, parameter_stage_plan_buf, PARAMETER_STAGE_PLAN_BYTES
    READ_INPUT optimizer_group_file, optimizer_group_buf, OPTIMIZER_GROUP_BYTES
    READ_INPUT optimizer_schedule_file, optimizer_schedule_buf, OPTIMIZER_SCHEDULE_BYTES
    READ_INPUT optimizer_state_file, optimizer_state_buf, OPTIMIZER_STATE_BYTES

    mov rax, [schedule_buf + IDX_DEPTH * 8]
    cmp rax, 24
    jne fail

    cmp rax, [topology_meta_buf + META_DEPTH * 8]
    jne fail

    mov rax, [topology_meta_buf + META_MODEL_DIM * 8]
    cmp rax, 1536
    jne fail

    mov rax, [topology_meta_buf + META_TENSOR_COUNT * 8]
    cmp rax, TOPOLOGY_ROWS
    jne fail

    mov rax, [topology_meta_buf + META_CHECKPOINT_STATE_COUNT * 8]
    cmp rax, 3
    jne fail

    mov rax, [topology_meta_buf + META_TENSOR_COUNT * 8]
    mov rbx, [topology_meta_buf + META_CHECKPOINT_STATE_COUNT * 8]
    mul rbx
    cmp rax, [topology_meta_buf + META_CHECKPOINT_INDEX_ROWS * 8]
    jne fail

    mov rax, [topology_meta_buf + META_PARAM_VALUES * 8]
    cmp rax, [schedule_buf + IDX_TOTAL_PARAMS * 8]
    jne fail
    cmp rax, [topology_meta_buf + META_TOTAL_PARAMS * 8]
    jne fail

    mov rax, [topology_meta_buf + META_SCALING_PARAMS * 8]
    cmp rax, [schedule_buf + IDX_SCALING_PARAMS * 8]
    jne fail

    mov rax, [topology_meta_buf + META_PARAM_VALUES * 8]
    mov rbx, [topology_meta_buf + META_CHECKPOINT_STATE_COUNT * 8]
    mul rbx
    cmp rax, [topology_meta_buf + META_CHECKPOINT_VALUES * 8]
    jne fail

    ; first row is the token embedding table.
    mov rax, [topology_rows_buf + ROW_TENSOR_ID * 8]
    test rax, rax
    jne fail
    mov rax, [topology_rows_buf + ROW_KIND_ID * 8]
    test rax, rax
    jne fail
    mov rax, [topology_rows_buf + ROW_COUNT * 8]
    cmp rax, [schedule_buf + IDX_WTE_PARAMS * 8]
    jne fail

    xor rcx, rcx ; row index
    xor r8, r8 ; expected offset
    xor r9, r9 ; count sum
.topology_loop:
    cmp rcx, TOPOLOGY_ROWS
    jge .topology_done

    mov r10, rcx
    imul r10, TOPOLOGY_ROW_BYTES

    mov rax, [topology_rows_buf + r10 + ROW_TENSOR_ID * 8]
    cmp rax, rcx
    jne fail

    mov rax, [topology_rows_buf + r10 + ROW_OFFSET * 8]
    cmp rax, r8
    jne fail

    mov rax, [topology_rows_buf + r10 + ROW_COUNT * 8]
    cmp rax, 0
    jle fail
    add r8, rax
    add r9, rax

    mov rax, [topology_rows_buf + r10 + ROW_DIM0 * 8]
    cmp rax, 0
    jle fail
    mov rax, [topology_rows_buf + r10 + ROW_DIM1 * 8]
    cmp rax, 0
    jle fail

    inc rcx
    jmp .topology_loop
.topology_done:
    cmp r9, [topology_meta_buf + META_PARAM_VALUES * 8]
    jne fail

    xor rcx, rcx ; checkpoint row index
    xor r11, r11 ; expected checkpoint offset
    xor r12, r12 ; checkpoint value sum
.checkpoint_loop:
    cmp rcx, CHECKPOINT_INDEX_ROWS
    jge .checkpoint_done

    mov r10, rcx
    imul r10, CHECKPOINT_INDEX_ROW_BYTES

    mov rax, rcx
    xor rdx, rdx
    mov rbx, TOPOLOGY_ROWS
    div rbx
    mov r13, rax ; state id
    mov r14, rdx ; tensor/topology row id

    mov r15, r14
    imul r15, TOPOLOGY_ROW_BYTES

    mov rax, [checkpoint_index_buf + r10 + CP_TENSOR_ID * 8]
    cmp rax, r14
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_STATE_ID * 8]
    cmp rax, r13
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_TOPOLOGY_ROW * 8]
    cmp rax, r14
    jne fail

    mov rax, [checkpoint_index_buf + r10 + CP_PARAM_OFFSET * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, r11
    jne fail

    mov rax, [checkpoint_index_buf + r10 + CP_COUNT * 8]
    cmp rax, 0
    jle fail
    cmp rax, [topology_rows_buf + r15 + ROW_COUNT * 8]
    jne fail
    add r11, rax
    add r12, rax

    mov rax, [checkpoint_index_buf + r10 + CP_KIND_ID * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_KIND_ID * 8]
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_LAYER_IDX * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_LAYER_IDX * 8]
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_OPTIMIZER_GROUP_ID * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_OPTIMIZER_GROUP_ID * 8]
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_DIM0 * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_DIM0 * 8]
    jne fail
    mov rax, [checkpoint_index_buf + r10 + CP_DIM1 * 8]
    cmp rax, [topology_rows_buf + r15 + ROW_DIM1 * 8]
    jne fail

    inc rcx
    jmp .checkpoint_loop
.checkpoint_done:
    cmp r12, [topology_meta_buf + META_CHECKPOINT_VALUES * 8]
    jne fail
    cmp r11, [topology_meta_buf + META_CHECKPOINT_VALUES * 8]
    jne fail

    xor rcx, rcx
.device_slot_loop:
    cmp rcx, TOPOLOGY_ROWS
    jge .device_slot_done

    mov r10, rcx
    imul r10, DEVICE_SLOT_INDEX_ROW_BYTES

    mov rax, [device_slot_index_buf + r10 + SLOT_PARAM * 8]
    test rax, 7
    jne fail
    mov rbx, rcx
    imul rbx, 8
    cmp rax, rbx
    jne fail

    mov rax, [device_slot_index_buf + r10 + SLOT_ACCUM_GRAD * 8]
    test rax, 7
    jne fail
    mov rbx, TOPOLOGY_ROWS
    add rbx, rcx
    imul rbx, 8
    cmp rax, rbx
    jne fail

    mov rax, [device_slot_index_buf + r10 + SLOT_SCRATCH_GRAD * 8]
    test rax, 7
    jne fail
    mov rbx, TOPOLOGY_ROWS * 2
    add rbx, rcx
    imul rbx, 8
    cmp rax, rbx
    jne fail

    mov rax, [device_slot_index_buf + r10 + SLOT_OPTIM_M * 8]
    test rax, 7
    jne fail
    mov rbx, TOPOLOGY_ROWS * 3
    add rbx, rcx
    imul rbx, 8
    cmp rax, rbx
    jne fail

    mov rax, [device_slot_index_buf + r10 + SLOT_OPTIM_V * 8]
    test rax, 7
    jne fail
    mov rbx, TOPOLOGY_ROWS * 4
    add rbx, rcx
    imul rbx, 8
    cmp rax, rbx
    jne fail

    inc rcx
    jmp .device_slot_loop
.device_slot_done:

    xor rcx, rcx
    xor r12, r12 ; allocation value sum
    xor r13, r13 ; allocation byte sum
.allocation_loop:
    cmp rcx, ALLOCATION_PLAN_ROWS
    jge .allocation_done

    mov r10, rcx
    imul r10, ALLOCATION_PLAN_ROW_BYTES

    mov rax, rcx
    xor rdx, rdx
    mov rbx, DEVICE_SLOT_INDEX_FIELDS
    div rbx
    mov r14, rax ; topology row
    mov r15, rdx ; buffer kind

    mov rax, [allocation_plan_buf + r10 + ALLOC_TENSOR_ID * 8]
    cmp rax, r14
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_BUFFER_KIND_ID * 8]
    cmp rax, r15
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_TOPOLOGY_ROW * 8]
    cmp rax, r14
    jne fail

    mov r11, r14
    imul r11, TOPOLOGY_ROW_BYTES

    mov rax, [allocation_plan_buf + r10 + ALLOC_PARAM_OFFSET * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_OFFSET * 8]
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_COUNT * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_COUNT * 8]
    jne fail
    add r12, rax
    shl rax, 2
    cmp rax, [allocation_plan_buf + r10 + ALLOC_BYTE_COUNT * 8]
    jne fail
    add r13, rax

    mov rax, [allocation_plan_buf + r10 + ALLOC_KIND_ID * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_KIND_ID * 8]
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_LAYER_IDX * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_LAYER_IDX * 8]
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_OPTIMIZER_GROUP_ID * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_OPTIMIZER_GROUP_ID * 8]
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_DIM0 * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_DIM0 * 8]
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_DIM1 * 8]
    cmp rax, [topology_rows_buf + r11 + ROW_DIM1 * 8]
    jne fail

    mov rax, r14
    imul rax, DEVICE_SLOT_INDEX_ROW_BYTES
    mov rbx, r15
    imul rbx, 8
    mov rax, [device_slot_index_buf + rax + rbx]
    cmp rax, [allocation_plan_buf + r10 + ALLOC_DEVICE_SLOT * 8]
    jne fail

    cmp r15, BUFFER_PARAM
    je .allocation_param_checkpoint
    cmp r15, BUFFER_OPTIM_M
    je .allocation_m_checkpoint
    cmp r15, BUFFER_OPTIM_V
    je .allocation_v_checkpoint

    mov rax, [allocation_plan_buf + r10 + ALLOC_STATE_ID * 8]
    cmp rax, -1
    jne fail
    mov rax, [allocation_plan_buf + r10 + ALLOC_CHECKPOINT_OFFSET * 8]
    cmp rax, -1
    jne fail
    jmp .allocation_next

.allocation_param_checkpoint:
    mov rax, [allocation_plan_buf + r10 + ALLOC_STATE_ID * 8]
    cmp rax, 0
    jne fail
    mov rbx, r14
    jmp .allocation_check_checkpoint_row
.allocation_m_checkpoint:
    mov rax, [allocation_plan_buf + r10 + ALLOC_STATE_ID * 8]
    cmp rax, 1
    jne fail
    mov rbx, TOPOLOGY_ROWS
    add rbx, r14
    jmp .allocation_check_checkpoint_row
.allocation_v_checkpoint:
    mov rax, [allocation_plan_buf + r10 + ALLOC_STATE_ID * 8]
    cmp rax, 2
    jne fail
    mov rbx, TOPOLOGY_ROWS * 2
    add rbx, r14
.allocation_check_checkpoint_row:
    imul rbx, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [allocation_plan_buf + r10 + ALLOC_CHECKPOINT_OFFSET * 8]
    cmp rax, [checkpoint_index_buf + rbx + CP_CHECKPOINT_OFFSET * 8]
    jne fail

.allocation_next:
    inc rcx
    jmp .allocation_loop
.allocation_done:
    mov [allocation_check_buf + 4 * 8], r12
    mov [allocation_check_buf + 5 * 8], r13

    xor rcx, rcx
    xor r12, r12 ; value-embed layer count
.layer_param_loop:
    cmp rcx, LAYER_PARAM_INDEX_ROWS
    jge .layer_param_done

    mov r10, rcx
    imul r10, LAYER_PARAM_INDEX_ROW_BYTES

    mov rax, [layer_param_index_buf + r10 + LAYER_LAYER_IDX * 8]
    cmp rax, rcx
    jne fail

    mov r15, rcx
    and r15, 1
    mov rax, [layer_param_index_buf + r10 + LAYER_HAS_VALUE_EMBED * 8]
    cmp rax, r15
    jne fail
    add r12, r15

    cmp rcx, LAYER_PARAM_INDEX_ROWS - 1
    je .layer_window_long
    mov rax, rcx
    xor rdx, rdx
    mov rbx, 4
    div rbx
    cmp rdx, 3
    je .layer_window_long
    mov rax, [layer_param_index_buf + r10 + LAYER_ATTENTION_WINDOW * 8]
    cmp rax, 512
    jne fail
    jmp .layer_window_done
.layer_window_long:
    mov rax, [layer_param_index_buf + r10 + LAYER_ATTENTION_WINDOW * 8]
    cmp rax, 2048
    jne fail
.layer_window_done:

    CHECK_LAYER_ROW_SLOT LAYER_Q_ROW, LAYER_Q_SLOT, KIND_ATTN_C_Q
    CHECK_LAYER_ROW_SLOT LAYER_K_ROW, LAYER_K_SLOT, KIND_ATTN_C_K
    CHECK_LAYER_ROW_SLOT LAYER_V_ROW, LAYER_V_SLOT, KIND_ATTN_C_V
    CHECK_LAYER_ROW_SLOT LAYER_PROJ_ROW, LAYER_PROJ_SLOT, KIND_ATTN_C_PROJ
    CHECK_LAYER_ROW_SLOT LAYER_MLP_FC_ROW, LAYER_MLP_FC_SLOT, KIND_MLP_C_FC
    CHECK_LAYER_ROW_SLOT LAYER_MLP_PROJ_ROW, LAYER_MLP_PROJ_SLOT, KIND_MLP_C_PROJ

    test r15, r15
    jz .layer_no_value_embed
    CHECK_LAYER_ROW_SLOT LAYER_VE_GATE_ROW, LAYER_VE_GATE_SLOT, KIND_ATTN_VE_GATE
    CHECK_LAYER_ROW_SLOT LAYER_VALUE_EMBED_ROW, LAYER_VALUE_EMBED_SLOT, KIND_VALUE_EMBED
    jmp .layer_value_embed_done
.layer_no_value_embed:
    mov rax, [layer_param_index_buf + r10 + LAYER_VE_GATE_ROW * 8]
    cmp rax, -1
    jne fail
    mov rax, [layer_param_index_buf + r10 + LAYER_VALUE_EMBED_ROW * 8]
    cmp rax, -1
    jne fail
    mov rax, [layer_param_index_buf + r10 + LAYER_VE_GATE_SLOT * 8]
    cmp rax, -1
    jne fail
    mov rax, [layer_param_index_buf + r10 + LAYER_VALUE_EMBED_SLOT * 8]
    cmp rax, -1
    jne fail
.layer_value_embed_done:

    mov r11, D24_RESID_LAMBDAS_ROW
    imul r11, TOPOLOGY_ROW_BYTES
    mov rax, [topology_rows_buf + r11 + ROW_OFFSET * 8]
    add rax, rcx
    cmp rax, [layer_param_index_buf + r10 + LAYER_RESID_LAMBDA_PARAM_OFFSET * 8]
    jne fail

    mov r11, D24_X0_LAMBDAS_ROW
    imul r11, TOPOLOGY_ROW_BYTES
    mov rax, [topology_rows_buf + r11 + ROW_OFFSET * 8]
    add rax, rcx
    cmp rax, [layer_param_index_buf + r10 + LAYER_X0_LAMBDA_PARAM_OFFSET * 8]
    jne fail

    inc rcx
    jmp .layer_param_loop
.layer_param_done:
    cmp r12, 12
    jne fail

    xor rcx, rcx
    xor r12, r12 ; activation element sum
    xor r13, r13 ; activation byte sum
    xor r14, r14 ; max element count
    xor r15, r15 ; saved hidden rows
.activation_loop:
    cmp rcx, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge .activation_done

    mov r10, rcx
    imul r10, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES

    mov rax, D24_WORKSPACE_SLOT_BASE
    mov rbx, rcx
    imul rbx, 8
    add rax, rbx
    cmp rax, [activation_workspace_plan_buf + r10 + ACT_WORKSPACE_SLOT * 8]
    jne fail

    mov rax, [activation_workspace_plan_buf + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, 0
    jle fail
    add r12, rax
    cmp rax, r14
    jle .activation_max_done
    mov r14, rax
.activation_max_done:
    shl rax, 2
    cmp rax, [activation_workspace_plan_buf + r10 + ACT_BYTE_COUNT * 8]
    jne fail
    add r13, rax

    mov rax, [activation_workspace_plan_buf + r10 + ACT_SCOPE_KIND_ID * 8]
    cmp rax, ACT_SCOPE_SAVED
    jne .activation_not_saved
    mov rax, [activation_workspace_plan_buf + r10 + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_KIND_SAVED_HIDDEN
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_LAYER_IDX * 8]
    cmp rax, r15
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, 50331648
    jne fail
    inc r15
    jmp .activation_next
.activation_not_saved:
    cmp rax, ACT_SCOPE_GLOBAL
    je .activation_next
    cmp rax, ACT_SCOPE_REUSABLE
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_LAYER_IDX * 8]
    cmp rax, -1
    jne fail

.activation_next:
    inc rcx
    jmp .activation_loop
.activation_done:
    cmp r15, 25
    jne fail

    mov rax, [activation_workspace_plan_buf + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_KIND_TOKENS
    jne fail
    mov rax, [activation_workspace_plan_buf + ACT_SCOPE_KIND_ID * 8]
    cmp rax, ACT_SCOPE_GLOBAL
    jne fail
    mov rax, [activation_workspace_plan_buf + ACT_ELEMENT_COUNT * 8]
    cmp rax, 32768
    jne fail
    mov rax, [activation_workspace_plan_buf + ACT_DTYPE_ID * 8]
    cmp rax, DTYPE_I32
    jne fail

    mov r10, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rax, [activation_workspace_plan_buf + r10 + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_KIND_TARGETS
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, 32768
    jne fail

    mov r10, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES * 2
    mov rax, [activation_workspace_plan_buf + r10 + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_KIND_LOSS
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, [schedule_buf + IDX_NUM_ITERATIONS * 8]
    jne fail

    mov r10, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES * 3
    mov rax, [activation_workspace_plan_buf + r10 + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_KIND_VAL_LOSS
    jne fail
    mov rax, [activation_workspace_plan_buf + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, [schedule_buf + IDX_EVAL_STEPS * 8]
    jne fail

    mov rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    mov [activation_check_buf + 0 * 8], rax
    mov rax, ACTIVATION_WORKSPACE_PLAN_FIELDS
    mov [activation_check_buf + 1 * 8], rax
    mov rax, [activation_workspace_plan_buf + ACT_WORKSPACE_SLOT * 8]
    mov [activation_check_buf + 2 * 8], rax
    mov rax, ACTIVATION_WORKSPACE_PLAN_ROWS - 1
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_buf + rax + ACT_WORKSPACE_SLOT * 8]
    mov [activation_check_buf + 3 * 8], rbx
    mov [activation_check_buf + 4 * 8], r12
    mov [activation_check_buf + 5 * 8], r13
    mov [activation_check_buf + 6 * 8], r14
    mov [activation_check_buf + 7 * 8], r15

    xor rcx, rcx
    xor r12, r12
.runtime_policy_loop:
    cmp rcx, RUNTIME_POLICY_ROWS
    jge .runtime_policy_done

    mov r10, rcx
    imul r10, RUNTIME_POLICY_ROW_BYTES

    mov rax, [runtime_policy_buf + r10 + POLICY_VERSION * 8]
    cmp rax, 1
    jne fail
    mov rax, [runtime_policy_buf + r10 + POLICY_PERSISTENT_ROW_MAX_BYTES * 8]
    cmp rax, 0
    jle fail
    mov rbx, [runtime_policy_buf + r10 + POLICY_RESIDENCY_CAP_BYTES * 8]
    cmp rbx, 0
    jle fail
    cmp rax, rbx
    jg fail
    cmp rbx, r12
    jle fail
    mov r12, rbx
    mov rax, [runtime_policy_buf + r10 + POLICY_WORKSPACE_ROW_MAX_BYTES * 8]
    cmp rax, 0
    jle fail
    cmp rax, rbx
    jg fail
    mov rax, [runtime_policy_buf + r10 + POLICY_REQUIRE_CAP_WITHIN_FREE_BYTES * 8]
    cmp rax, 1
    jne fail
    mov rax, [runtime_policy_buf + r10 + POLICY_ALLOCATION_TIER_ID * 8]
    cmp rax, rcx
    jne fail
    mov rax, [runtime_policy_buf + r10 + POLICY_PERSISTENT_ALLOCATION_ROWS * 8]
    cmp rax, ALLOCATION_PLAN_ROWS
    jne fail
    mov rax, [runtime_policy_buf + r10 + POLICY_ACTIVATION_WORKSPACE_ROWS * 8]
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jne fail

    mov rax, [runtime_policy_buf + r10 + 0 * 8]
    mov [runtime_policy_check_buf + r10 + 0 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 1 * 8]
    mov [runtime_policy_check_buf + r10 + 1 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 2 * 8]
    mov [runtime_policy_check_buf + r10 + 2 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 3 * 8]
    mov [runtime_policy_check_buf + r10 + 3 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 4 * 8]
    mov [runtime_policy_check_buf + r10 + 4 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 5 * 8]
    mov [runtime_policy_check_buf + r10 + 5 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 6 * 8]
    mov [runtime_policy_check_buf + r10 + 6 * 8], rax
    mov rax, [runtime_policy_buf + r10 + 7 * 8]
    mov [runtime_policy_check_buf + r10 + 7 * 8], rax

    inc rcx
    jmp .runtime_policy_loop
.runtime_policy_done:

    mov rax, [parameter_probe_buf + PARAM_PROBE_TOPOLOGY_ROW * 8]
    cmp rax, D24_RESID_LAMBDAS_ROW
    jne fail
    mov r10, rax
    imul r10, TOPOLOGY_ROW_BYTES
    mov rax, [topology_rows_buf + r10 + ROW_KIND_ID * 8]
    cmp rax, KIND_RESID_LAMBDAS
    jne fail

    mov rax, [parameter_probe_buf + PARAM_PROBE_PARAM_ALLOCATION_ROW * 8]
    imul rax, ALLOCATION_PLAN_ROW_BYTES
    mov rbx, [allocation_plan_buf + rax + ALLOC_TOPOLOGY_ROW * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_BUFFER_KIND_ID * 8]
    cmp rbx, BUFFER_PARAM
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_DEVICE_SLOT * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_PARAM_SLOT * 8]
    jne fail

    mov rax, [parameter_probe_buf + PARAM_PROBE_SCRATCH_ALLOCATION_ROW * 8]
    imul rax, ALLOCATION_PLAN_ROW_BYTES
    mov rbx, [allocation_plan_buf + rax + ALLOC_TOPOLOGY_ROW * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_BUFFER_KIND_ID * 8]
    cmp rbx, BUFFER_SCRATCH_GRAD
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_DEVICE_SLOT * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_SCRATCH_SLOT * 8]
    jne fail

    mov rax, [parameter_probe_buf + PARAM_PROBE_CHECKPOINT_ROW * 8]
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_buf + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_buf + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_buf + rax + CP_COUNT * 8]
    cmp rbx, [parameter_probe_buf + PARAM_PROBE_COUNT * 8]
    jne fail

    mov rax, [parameter_probe_buf + PARAM_PROBE_COUNT * 8]
    shl rax, 2
    cmp rax, [parameter_probe_buf + PARAM_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [parameter_probe_buf + PARAM_PROBE_VALUES * 8]
    cmp rax, 0
    jle fail
    cmp rax, [parameter_probe_buf + PARAM_PROBE_COUNT * 8]
    jg fail

    mov rax, [parameter_probe_buf + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [parameter_probe_check_buf + 0 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_PARAM_SLOT * 8]
    mov [parameter_probe_check_buf + 1 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_SCRATCH_SLOT * 8]
    mov [parameter_probe_check_buf + 2 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    mov [parameter_probe_check_buf + 3 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_COUNT * 8]
    mov [parameter_probe_check_buf + 4 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_BYTE_COUNT * 8]
    mov [parameter_probe_check_buf + 5 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_KIND_ID * 8]
    mov [parameter_probe_check_buf + 6 * 8], rax
    mov rax, [parameter_probe_buf + PARAM_PROBE_VALUES * 8]
    mov [parameter_probe_check_buf + 7 * 8], rax

    xor rcx, rcx
    xor r12, r12 ; staged bytes
    xor r13, r13 ; staged probe values
.parameter_stage_loop:
    cmp rcx, PARAMETER_STAGE_PLAN_ROWS
    jge .parameter_stage_done

    mov r10, rcx
    imul r10, PARAMETER_STAGE_PLAN_ROW_BYTES

    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_TOPOLOGY_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, TOPOLOGY_ROWS
    jge fail
    mov r11, rax
    imul r11, TOPOLOGY_ROW_BYTES
    mov rbx, [topology_rows_buf + r11 + ROW_KIND_ID * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_KIND_ID * 8]
    jne fail
    mov rbx, [topology_rows_buf + r11 + ROW_LAYER_IDX * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_LAYER_IDX * 8]
    jne fail
    mov rbx, [topology_rows_buf + r11 + ROW_OFFSET * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [topology_rows_buf + r11 + ROW_COUNT * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_COUNT * 8]
    jne fail

    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_PARAM_ALLOCATION_ROW * 8]
    imul rax, ALLOCATION_PLAN_ROW_BYTES
    mov rbx, [allocation_plan_buf + rax + ALLOC_TOPOLOGY_ROW * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_BUFFER_KIND_ID * 8]
    cmp rbx, BUFFER_PARAM
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_DEVICE_SLOT * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_PARAM_SLOT * 8]
    jne fail

    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_SCRATCH_ALLOCATION_ROW * 8]
    imul rax, ALLOCATION_PLAN_ROW_BYTES
    mov rbx, [allocation_plan_buf + rax + ALLOC_TOPOLOGY_ROW * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_BUFFER_KIND_ID * 8]
    cmp rbx, BUFFER_SCRATCH_GRAD
    jne fail
    mov rbx, [allocation_plan_buf + rax + ALLOC_DEVICE_SLOT * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_SCRATCH_SLOT * 8]
    jne fail

    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_CHECKPOINT_ROW * 8]
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_buf + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_buf + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_buf + rax + CP_COUNT * 8]
    cmp rbx, [parameter_stage_plan_buf + r10 + PARAM_PROBE_COUNT * 8]
    jne fail

    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_COUNT * 8]
    shl rax, 2
    cmp rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_BYTE_COUNT * 8]
    jne fail
    add r12, rax
    mov rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_VALUES * 8]
    cmp rax, 0
    jle fail
    cmp rax, [parameter_stage_plan_buf + r10 + PARAM_PROBE_COUNT * 8]
    jg fail
    add r13, rax

    inc rcx
    jmp .parameter_stage_loop
.parameter_stage_done:
    mov qword [parameter_stage_check_buf + 0 * 8], PARAMETER_STAGE_PLAN_ROWS
    mov qword [parameter_stage_check_buf + 1 * 8], PARAMETER_STAGE_PLAN_FIELDS
    mov rax, [parameter_stage_plan_buf + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [parameter_stage_check_buf + 2 * 8], rax
    mov rax, (PARAMETER_STAGE_PLAN_ROWS - 1) * PARAMETER_STAGE_PLAN_ROW_BYTES
    mov rbx, [parameter_stage_plan_buf + rax + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [parameter_stage_check_buf + 3 * 8], rbx
    mov [parameter_stage_check_buf + 4 * 8], r12
    mov [parameter_stage_check_buf + 5 * 8], r13
    mov rbx, [parameter_stage_plan_buf + PARAM_PROBE_PARAM_SLOT * 8]
    mov [parameter_stage_check_buf + 6 * 8], rbx
    mov rbx, [parameter_stage_plan_buf + rax + PARAM_PROBE_SCRATCH_SLOT * 8]
    mov [parameter_stage_check_buf + 7 * 8], rbx

    xor rcx, rcx
.optimizer_group_loop:
    cmp rcx, OPTIMIZER_GROUP_ROWS
    jge .optimizer_group_done
    mov r10, rcx
    imul r10, OPTIMIZER_GROUP_ROW_BYTES
    cmp [optimizer_group_buf + r10 + OPT_GROUP_ID * 8], rcx
    jne fail
    cmp rcx, 6
    jl .optimizer_group_adamw
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_KIND * 8], OPT_KIND_MUON
    jne fail
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_DIM0 * 8], 0
    jle fail
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_DIM1 * 8], 0
    jle fail
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_NS_STEPS * 8], 5
    jne fail
    mov rax, [optimizer_group_buf + r10 + OPT_GROUP_REDUCTION_DIM * 8]
    cmp rax, -1
    je .optimizer_group_next
    cmp rax, -2
    jne fail
    jmp .optimizer_group_next
.optimizer_group_adamw:
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_KIND * 8], OPT_KIND_ADAMW
    jne fail
    cmp qword [optimizer_group_buf + r10 + OPT_GROUP_NS_STEPS * 8], 0
    jne fail
.optimizer_group_next:
    inc rcx
    jmp .optimizer_group_loop
.optimizer_group_done:
    mov qword [optimizer_check_buf + 0 * 8], OPTIMIZER_GROUP_ROWS
    mov qword [optimizer_check_buf + 1 * 8], OPTIMIZER_GROUP_FIELDS
    mov qword [optimizer_check_buf + 2 * 8], OPTIMIZER_SCHEDULE_STEPS
    mov qword [optimizer_check_buf + 3 * 8], OPTIMIZER_SCHEDULE_FIELDS
    mov rax, [optimizer_schedule_buf]
    mov [optimizer_check_buf + 4 * 8], rax
    mov rax, [optimizer_schedule_buf + 7 * OPTIMIZER_SCHEDULE_GROUP_ROW_BYTES]
    mov [optimizer_check_buf + 5 * 8], rax
    mov r10, (OPTIMIZER_SCHEDULE_STEPS - 1) * OPTIMIZER_SCHEDULE_STEP_BYTES
    mov rax, [optimizer_schedule_buf + r10]
    mov [optimizer_check_buf + 6 * 8], rax
    add r10, 9 * OPTIMIZER_SCHEDULE_GROUP_ROW_BYTES
    mov rax, [optimizer_schedule_buf + r10]
    mov [optimizer_check_buf + 7 * 8], rax

    xor rcx, rcx
    xor r12, r12
.optimizer_state_loop:
    cmp rcx, OPTIMIZER_STATE_ROWS
    jge .optimizer_state_done
    mov r10, rcx
    imul r10, OPTIMIZER_STATE_ROW_BYTES
    mov rax, rcx
    xor rdx, rdx
    mov rbx, TOPOLOGY_ROWS
    div rbx
    cmp [optimizer_state_buf + r10 + OPT_STATE_STATE_ID * 8], rax
    jne fail
    cmp [optimizer_state_buf + r10 + OPT_STATE_TOPOLOGY_ROW * 8], rdx
    jne fail
    cmp [optimizer_state_buf + r10 + OPT_STATE_TENSOR_ID * 8], rdx
    jne fail
    cmp [optimizer_state_buf + r10 + OPT_STATE_OFFSET * 8], r12
    jne fail

    mov r11, rdx
    imul r11, TOPOLOGY_ROW_BYTES
    mov r13, [topology_rows_buf + r11 + ROW_COUNT * 8]
    cmp rax, 2
    jne .optimizer_state_count_ready
    mov r14, [optimizer_state_buf + r10 + OPT_STATE_GROUP_ID * 8]
    cmp r14, 6
    jl .optimizer_state_count_ready
    mov r13, [optimizer_state_buf + r10 + OPT_STATE_DIM0 * 8]
    mov r14, [optimizer_state_buf + r10 + OPT_STATE_DIM1 * 8]
    cmp r13, r14
    cmovl r13, r14
.optimizer_state_count_ready:
    cmp [optimizer_state_buf + r10 + OPT_STATE_COUNT * 8], r13
    jne fail
    add r12, r13
    inc rcx
    jmp .optimizer_state_loop
.optimizer_state_done:
    mov qword [optimizer_check_buf + 8 * 8], OPTIMIZER_STATE_ROWS
    mov [optimizer_check_buf + 9 * 8], r12

    mov rax, [schedule_buf + IDX_SEQ_LEN * 8]
    mov rbx, [schedule_buf + IDX_DEVICE_BATCH_SIZE * 8]
    mul rbx
    mov rbx, [schedule_buf + IDX_WORLD_SIZE * 8]
    mul rbx
    mov r8, rax

    mov rax, [schedule_buf + IDX_TOTAL_BATCH_SIZE * 8]
    xor rdx, rdx
    div r8
    test rdx, rdx
    jne fail
    cmp rax, [schedule_buf + IDX_GRAD_ACCUM_STEPS * 8]
    jne fail

    mov rax, [schedule_buf + IDX_NUM_ITERATIONS * 8]
    mov rbx, [schedule_buf + IDX_TOTAL_BATCH_SIZE * 8]
    mul rbx
    cmp rax, [schedule_buf + IDX_TOTAL_TOKENS * 8]
    jne fail

    mov rax, [schedule_buf + IDX_EVAL_TOKENS * 8]
    xor rdx, rdx
    div r8
    test rdx, rdx
    jne fail
    cmp rax, [schedule_buf + IDX_EVAL_STEPS * 8]
    jne fail

    mov rax, [schedule_buf + IDX_DEPTH * 8]
    mov [manifest_buf + 0 * 8], rax
    mov rax, [schedule_buf + IDX_SEQ_LEN * 8]
    mov [manifest_buf + 1 * 8], rax
    mov rax, [schedule_buf + IDX_TOTAL_BATCH_SIZE * 8]
    mov [manifest_buf + 2 * 8], rax
    mov rax, [schedule_buf + IDX_NUM_ITERATIONS * 8]
    mov [manifest_buf + 3 * 8], rax
    mov rax, [schedule_buf + IDX_TOTAL_TOKENS * 8]
    mov [manifest_buf + 4 * 8], rax
    mov rax, [schedule_buf + IDX_GRAD_ACCUM_STEPS * 8]
    mov [manifest_buf + 5 * 8], rax
    mov rax, [schedule_buf + IDX_EVAL_STEPS * 8]
    mov [manifest_buf + 6 * 8], rax
    mov rax, [schedule_buf + IDX_WARMDOWN_ITERS * 8]
    mov [manifest_buf + 7 * 8], rax

    WRITE_OUTPUT manifest_file, manifest_buf, MANIFEST_BYTES

    mov rax, [topology_meta_buf + META_TENSOR_COUNT * 8]
    mov [topology_check_buf + 0 * 8], rax
    mov rax, [topology_meta_buf + META_PARAM_VALUES * 8]
    mov [topology_check_buf + 1 * 8], rax
    mov rax, [topology_meta_buf + META_CHECKPOINT_INDEX_ROWS * 8]
    mov [topology_check_buf + 2 * 8], rax
    mov rax, [topology_meta_buf + META_OPTIMIZER_GROUP_COUNT * 8]
    mov [topology_check_buf + 3 * 8], rax
    mov rax, [topology_rows_buf + ROW_COUNT * 8]
    mov [topology_check_buf + 4 * 8], rax
    mov [topology_check_buf + 5 * 8], r9
    mov rax, [topology_meta_buf + META_SCALING_PARAMS * 8]
    mov [topology_check_buf + 6 * 8], rax
    mov rax, [topology_meta_buf + META_TOTAL_PARAMS * 8]
    mov [topology_check_buf + 7 * 8], rax

    WRITE_OUTPUT topology_check_file, topology_check_buf, TOPOLOGY_CHECK_BYTES

    mov rax, [topology_meta_buf + META_CHECKPOINT_INDEX_ROWS * 8]
    mov [checkpoint_check_buf + 0 * 8], rax
    mov rax, [topology_meta_buf + META_CHECKPOINT_VALUES * 8]
    mov [checkpoint_check_buf + 1 * 8], rax
    mov rax, [checkpoint_index_buf + CP_CHECKPOINT_OFFSET * 8]
    mov [checkpoint_check_buf + 2 * 8], rax
    mov rax, CHECKPOINT_INDEX_ROWS - 1
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_buf + rax + CP_CHECKPOINT_OFFSET * 8]
    mov [checkpoint_check_buf + 3 * 8], rbx
    mov rcx, [checkpoint_index_buf + rax + CP_COUNT * 8]
    mov [checkpoint_check_buf + 4 * 8], rcx
    add rbx, rcx
    mov [checkpoint_check_buf + 5 * 8], rbx
    mov rax, [topology_meta_buf + META_PARAM_VALUES * 8]
    mov [checkpoint_check_buf + 6 * 8], rax
    mov rax, [topology_meta_buf + META_CHECKPOINT_STATE_COUNT * 8]
    mov [checkpoint_check_buf + 7 * 8], rax

    WRITE_OUTPUT checkpoint_check_file, checkpoint_check_buf, CHECKPOINT_CHECK_BYTES

    mov rax, TOPOLOGY_ROWS
    mov [device_slot_check_buf + 0 * 8], rax
    mov rax, DEVICE_SLOT_INDEX_FIELDS
    mov [device_slot_check_buf + 1 * 8], rax
    mov rax, [device_slot_index_buf + SLOT_PARAM * 8]
    mov [device_slot_check_buf + 2 * 8], rax
    mov rax, TOPOLOGY_ROWS - 1
    imul rax, DEVICE_SLOT_INDEX_ROW_BYTES
    mov rbx, [device_slot_index_buf + rax + SLOT_PARAM * 8]
    mov [device_slot_check_buf + 3 * 8], rbx
    mov rbx, [device_slot_index_buf + SLOT_ACCUM_GRAD * 8]
    mov [device_slot_check_buf + 4 * 8], rbx
    mov rbx, [device_slot_index_buf + SLOT_SCRATCH_GRAD * 8]
    mov [device_slot_check_buf + 5 * 8], rbx
    mov rbx, [device_slot_index_buf + SLOT_OPTIM_M * 8]
    mov [device_slot_check_buf + 6 * 8], rbx
    mov rbx, [device_slot_index_buf + rax + SLOT_OPTIM_V * 8]
    mov [device_slot_check_buf + 7 * 8], rbx

    WRITE_OUTPUT device_slot_check_file, device_slot_check_buf, DEVICE_SLOT_CHECK_BYTES

    mov rax, ALLOCATION_PLAN_ROWS
    mov [allocation_check_buf + 0 * 8], rax
    mov rax, ALLOCATION_PLAN_FIELDS
    mov [allocation_check_buf + 1 * 8], rax
    mov rax, [allocation_plan_buf + ALLOC_DEVICE_SLOT * 8]
    mov [allocation_check_buf + 2 * 8], rax
    mov rax, ALLOCATION_PLAN_ROWS - 1
    imul rax, ALLOCATION_PLAN_ROW_BYTES
    mov rbx, [allocation_plan_buf + rax + ALLOC_DEVICE_SLOT * 8]
    mov [allocation_check_buf + 3 * 8], rbx
    mov rbx, [topology_meta_buf + META_CHECKPOINT_VALUES * 8]
    mov [allocation_check_buf + 6 * 8], rbx
    mov rbx, [topology_meta_buf + META_TENSOR_COUNT * 8]
    mov [allocation_check_buf + 7 * 8], rbx

    WRITE_OUTPUT allocation_check_file, allocation_check_buf, ALLOCATION_CHECK_BYTES

    mov rax, LAYER_PARAM_INDEX_ROWS
    mov [layer_param_check_buf + 0 * 8], rax
    mov rax, LAYER_PARAM_INDEX_FIELDS
    mov [layer_param_check_buf + 1 * 8], rax
    mov rax, 12
    mov [layer_param_check_buf + 2 * 8], rax
    mov rax, [layer_param_index_buf + LAYER_Q_ROW * 8]
    mov [layer_param_check_buf + 3 * 8], rax
    mov rax, LAYER_PARAM_INDEX_ROWS - 1
    imul rax, LAYER_PARAM_INDEX_ROW_BYTES
    mov rbx, [layer_param_index_buf + rax + LAYER_MLP_PROJ_ROW * 8]
    mov [layer_param_check_buf + 4 * 8], rbx
    mov rbx, [layer_param_index_buf + rax + LAYER_ATTENTION_WINDOW * 8]
    mov [layer_param_check_buf + 5 * 8], rbx
    mov rbx, [layer_param_index_buf + LAYER_RESID_LAMBDA_PARAM_OFFSET * 8]
    mov [layer_param_check_buf + 6 * 8], rbx
    mov rbx, [layer_param_index_buf + rax + LAYER_X0_LAMBDA_PARAM_OFFSET * 8]
    mov [layer_param_check_buf + 7 * 8], rbx

    WRITE_OUTPUT layer_param_check_file, layer_param_check_buf, LAYER_PARAM_CHECK_BYTES
    WRITE_OUTPUT activation_check_file, activation_check_buf, ACTIVATION_CHECK_BYTES
    WRITE_OUTPUT runtime_policy_check_file, runtime_policy_check_buf, RUNTIME_POLICY_CHECK_BYTES
    WRITE_OUTPUT parameter_probe_check_file, parameter_probe_check_buf, PARAMETER_PROBE_CHECK_BYTES
    WRITE_OUTPUT parameter_stage_check_file, parameter_stage_check_buf, PARAMETER_STAGE_CHECK_BYTES
    WRITE_OUTPUT optimizer_check_file, optimizer_check_buf, OPTIMIZER_CHECK_BYTES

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
