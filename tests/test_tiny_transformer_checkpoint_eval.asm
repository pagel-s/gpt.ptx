%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

%define SEQ_LEN 4
%define VAL_STEPS 1
%define TRAIN_STREAM_TOKENS 13
%define VAL_STREAM_TOKENS 9
%define DATASET_BYTES ((TRAIN_STREAM_TOKENS + VAL_STREAM_TOKENS) * 4)
%define VAL_LOSS_BYTES (VAL_STEPS * 4)
%define VOCAB 6
%define CHANNELS 4
%define MID 5
%define THREADS_1D 256
%define MATMUL_TILE_X 16
%define MATMUL_TILE_Y 16
%define ATTENTION_TILE 256

%define RUNTIME_SCHEDULE_VALUES 47
%define RUNTIME_SCHEDULE_BYTES (RUNTIME_SCHEDULE_VALUES * 8)
%define SCHED_NUM_ITERATIONS 0
%define SCHED_EVAL_STEPS 1
%define SCHED_SEQ_LEN 2
%define SCHED_VOCAB_SIZE 3
%define SCHED_MODEL_DIM 4
%define SCHED_MLP_DIM 5
%define SCHED_DEVICE_BATCH_SIZE 6
%define SCHED_WORLD_SIZE 7
%define SCHED_GRAD_ACCUM_STEPS 8
%define SCHED_TOTAL_BATCH_SIZE 9
%define SCHED_TOTAL_TOKENS 10
%define SCHED_EVAL_TOKENS 11
%define SCHED_TRAIN_OFFSET 12
%define SCHED_TRAIN_STREAM_TOKENS 13
%define SCHED_VAL_OFFSET 14
%define SCHED_VAL_STREAM_TOKENS 15
%define SCHED_LOSS_VALUES 16
%define SCHED_VAL_LOSS_VALUES 17
%define SCHED_CHECKPOINT_VALUES 18
%define SCHED_TOKENS_PER_FWDBWD 19
%define SCHED_WORLD_TOKENS_PER_FWDBWD 20
%define SCHED_LOSS_BYTES 21
%define SCHED_VAL_LOSS_BYTES 22
%define SCHED_CHECKPOINT_MAGIC 23
%define SCHED_CHECKPOINT_VERSION 24
%define SCHED_CHECKPOINT_TENSOR_COUNT 25
%define SCHED_CHECKPOINT_STATE_COUNT 26
%define SCHED_CHECKPOINT_INDEX_ROWS 27
%define SCHED_CHECKPOINT_BYTES 28
%define SCHED_OPTIMIZER_SCHEDULE_ROWS 29
%define SCHED_OPTIMIZER_SCHEDULE_FIELDS 30
%define SCHED_OPTIMIZER_SCHEDULE_BYTES 31
%define SCHED_N_HEAD 32
%define SCHED_HEAD_DIM 33
%define SCHED_QKV_DIM 34
%define SCHED_ATTENTION_ROWS 35
%define SCHED_MODEL_ELEMENTS 36
%define SCHED_MLP_ELEMENTS 37
%define SCHED_LOGIT_ELEMENTS 38
%define SCHED_ATTENTION_SCORE_ELEMENTS 39
%define SCHED_QKV_ELEMENTS 40
%define SCHED_BATCH_ATTENTION_ROWS 41
%define SCHED_BATCH_MODEL_ELEMENTS 42
%define SCHED_BATCH_MLP_ELEMENTS 43
%define SCHED_BATCH_LOGIT_ELEMENTS 44
%define SCHED_BATCH_ATTENTION_SCORE_ELEMENTS 45
%define SCHED_BATCH_QKV_ELEMENTS 46

%define CHECKPOINT_INDEX_ROW_BYTES 88
%define CHECKPOINT_INDEX_PARAM_OFFSET_VALUES 24
%define CHECKPOINT_INDEX_OFFSET_VALUES 32
%define CHECKPOINT_INDEX_COUNT_VALUES 40

%define P_TOKENS 0
%define P_TARGETS 8
%define P_WTE 16
%define P_WPE 24
%define P_LN1_W 32
%define P_LN1_B 40
%define P_QKV_W 48
%define P_QKV_B 56
%define P_PROJ_W 64
%define P_PROJ_B 72
%define P_LN2_W 80
%define P_LN2_B 88
%define P_FC_W 96
%define P_FC_B 104
%define P_MLP_W 112
%define P_MLP_B 120
%define P_X 128
%define P_LN1 136
%define P_QKV 144
%define P_Q 152
%define P_K 160
%define P_V 168
%define P_SCORES 176
%define P_MASKED 184
%define P_PROBS 192
%define P_ATTN_H 200
%define P_ATTN 208
%define P_ATTN_PROJ 216
%define P_RES1 224
%define P_LN2 232
%define P_FC 240
%define P_GELU 248
%define P_MLP_OUT 256
%define P_RES2 264
%define P_LOGITS 272
%define P_DATASET 280
%define P_VAL_LOSS 288

section .data
    msg_ok db "Tiny transformer checkpoint eval wrote losses", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    embedding_name db "embedding", 0
    embedding_batch_name db "embedding_batch", 0
    layernorm_name db "layernorm", 0
    matmul_name db "naive_matmul", 0
    mtb_name db "matmul_transb", 0
    rowwise_add_name db "rowwise_add", 0
    residual_add_name db "residual_add", 0
    qkv_name db "qkv_split", 0
    qkv_batch_name db "qkv_split_batch", 0
    bqk_name db "bmm_qk_trans", 0
    bqk_batch_name db "bmm_qk_trans_batch", 0
    cms_name db "causal_mask_scale", 0
    cms_batch_name db "causal_mask_scale_batch", 0
    softmax_name db "softmax", 0
    bsv_name db "bmm_sv", 0
    bsv_batch_name db "bmm_sv_batch", 0
    trans_name db "transpose_out", 0
    trans_batch_name db "transpose_out_batch", 0
    gelu_name db "gelu", 0
    ce_loss_name db "softmax_cross_entropy_loss", 0
    batch_current_name db "token_batch_current_offset", 0
    batch_current_batch_name db "token_batch_current_offset_batch", 0

    align 8
    runtime_schedule_in incbin "tests/tiny_transformer_training_loop/runtime_schedule_i64.bin"
    dataset_in incbin "tests/tiny_transformer_training_loop/dataset_i32.bin"
    split_meta_in incbin "tests/tiny_transformer_training_loop/split_meta_i32.bin"
    checkpoint_index_in incbin "tests/tiny_transformer_training_loop/checkpoint_index_i64.bin"
    checkpoint_in incbin "tests/tiny_transformer_training_loop/checkpoint_final_ref.bin"
    val_loss_out_file db "tests/tiny_transformer_training_loop/checkpoint_eval_val_loss_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_embedding resq 1
    f_embedding_batch resq 1
    f_layernorm resq 1
    f_matmul resq 1
    f_mtb resq 1
    f_rowwise_add resq 1
    f_residual_add resq 1
    f_qkv resq 1
    f_qkv_batch resq 1
    f_bqk resq 1
    f_bqk_batch resq 1
    f_cms resq 1
    f_cms_batch resq 1
    f_softmax resq 1
    f_bsv resq 1
    f_bsv_batch resq 1
    f_trans resq 1
    f_trans_batch resq 1
    f_gelu resq 1
    f_ce_loss resq 1
    f_batch_current resq 1
    f_batch_current_batch resq 1
    kernel_args resq 16
    d_ptrs resq 40
    fd resq 1
    val_step resq 1
    h_out resb 1024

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

%macro ALLOC_COPY_DATASET_SCHED 1
    mov rsi, [runtime_schedule_in + SCHED_TRAIN_STREAM_TOKENS * 8]
    add rsi, [runtime_schedule_in + SCHED_VAL_STREAM_TOKENS * 8]
    shl rsi, 2
    lea rdi, [d_ptrs + %1]
    call cuda_mem_alloc
    mov rdx, [runtime_schedule_in + SCHED_TRAIN_STREAM_TOKENS * 8]
    add rdx, [runtime_schedule_in + SCHED_VAL_STREAM_TOKENS * 8]
    shl rdx, 2
    mov rdi, [d_ptrs + %1]
    lea rsi, [dataset_in]
    call cuda_memcpy_htod
%endmacro

%macro ALLOC_COPY_CHECKPOINT_PARAMS 0
    xor r12, r12
%%param_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%param_done

    mov r13, r12
    imul r13, CHECKPOINT_INDEX_ROW_BYTES

    lea rdi, [d_ptrs + P_WTE + r12 * 8]
    mov rsi, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    shl rsi, 2
    call cuda_mem_alloc

    mov rdi, [d_ptrs + P_WTE + r12 * 8]
    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_OFFSET_VALUES]
    shl rax, 2
    lea rsi, [checkpoint_in]
    add rsi, rax
    mov rdx, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    shl rdx, 2
    call cuda_memcpy_htod

    inc r12
    jmp %%param_loop
%%param_done:
%endmacro

%macro ALLOC_EMPTY 2
    lea rdi, [d_ptrs + %1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

%macro ALLOC_EMPTY_SCHED_BYTES 2
    lea rdi, [d_ptrs + %1]
    mov rsi, [runtime_schedule_in + %2 * 8]
    call cuda_mem_alloc
%endmacro

%macro ALLOC_EMPTY_SCHED_F32 2
    lea rdi, [d_ptrs + %1]
    mov rsi, [runtime_schedule_in + %2 * 8]
    shl rsi, 2
    call cuda_mem_alloc
%endmacro

%macro ALLOC_EMPTY_SCHED_I32 2
    lea rdi, [d_ptrs + %1]
    mov rsi, [runtime_schedule_in + %2 * 8]
    shl rsi, 2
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

%macro PUSH_SCHED_ARG 2
    mov rax, [runtime_schedule_in + %2 * 8]
    PUSH_ARG %1, rax
%endmacro

%macro LAUNCH 5
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, 1
    mov r8, %4
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %5
    call cuda_ctx_synchronize
%endmacro

%macro LAUNCH_BLOCK 6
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

%macro LAUNCH_GRID3 6
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, %4
    mov r8, %5
    mov r9, 1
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

%macro LOAD_GRID_CEIL_SCHED 2
    mov rax, [runtime_schedule_in + %1 * 8]
    add rax, %2 - 1
    xor rdx, rdx
    mov r10, %2
    div r10
    mov r10, rax
%endmacro

%macro LOAD_GRID_CEIL_SCHED_TO 3
    mov rax, [runtime_schedule_in + %1 * 8]
    add rax, %2 - 1
    xor rdx, rdx
    mov r12, %2
    div r12
    mov %3, rax
%endmacro

%macro LAUNCH_1D_SCHED 4
    LOAD_GRID_CEIL_SCHED %2, %3
    LAUNCH %1, r10, 1, %3, %4
%endmacro

%macro LAUNCH_REDUCE_ROWS_SCHED 3
    LAUNCH %1, [runtime_schedule_in + %2 * 8], 1, THREADS_1D, %3
%endmacro

%macro LAUNCH_SEQ_MODEL_TILED 2
    LOAD_GRID_CEIL_SCHED SCHED_MODEL_DIM, THREADS_1D
    LAUNCH %1, [runtime_schedule_in + SCHED_SEQ_LEN * 8], r10, THREADS_1D, %2
%endmacro

%macro LAUNCH_BATCH_MODEL_TILED 2
    LOAD_GRID_CEIL_SCHED SCHED_MODEL_DIM, THREADS_1D
    LAUNCH %1, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8], r10, THREADS_1D, %2
%endmacro

%macro LAUNCH_MATMUL_SCHED 4
    LOAD_GRID_CEIL_SCHED_TO %2, MATMUL_TILE_X, r10
    LOAD_GRID_CEIL_SCHED_TO %3, MATMUL_TILE_Y, r11
    LAUNCH_BLOCK %1, r10, r11, MATMUL_TILE_X, MATMUL_TILE_Y, %4
%endmacro

%macro LAUNCH_HEAD_SEQ_Z_SCHED 3
    LOAD_GRID_CEIL_SCHED_TO %2, ATTENTION_TILE, r11
    LAUNCH_GRID3 %1, [runtime_schedule_in + SCHED_N_HEAD * 8], [runtime_schedule_in + SCHED_SEQ_LEN * 8], r11, ATTENTION_TILE, %3
%endmacro

%macro LAUNCH_SEQ_HEAD_Z_SCHED 3
    LOAD_GRID_CEIL_SCHED_TO %2, ATTENTION_TILE, r11
    LAUNCH_GRID3 %1, [runtime_schedule_in + SCHED_SEQ_LEN * 8], [runtime_schedule_in + SCHED_N_HEAD * 8], r11, ATTENTION_TILE, %3
%endmacro

%macro LAUNCH_BATCH_HEAD_SEQ_Z_SCHED 3
    LOAD_GRID_CEIL_SCHED_TO %2, ATTENTION_TILE, r11
    mov r10, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    imul r10, [runtime_schedule_in + SCHED_N_HEAD * 8]
    LAUNCH_GRID3 %1, r10, [runtime_schedule_in + SCHED_SEQ_LEN * 8], r11, ATTENTION_TILE, %3
%endmacro

%macro LAUNCH_BATCH_SEQ_HEAD_Z_SCHED 3
    LOAD_GRID_CEIL_SCHED_TO %2, ATTENTION_TILE, r11
    mov r10, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    imul r10, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    LAUNCH_GRID3 %1, r10, [runtime_schedule_in + SCHED_N_HEAD * 8], r11, ATTENTION_TILE, %3
%endmacro

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, 577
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

%macro DUMP_DEV_SCHED_BYTES 3
    mov r12, [runtime_schedule_in + %3 * 8]
    cmp r12, 1024
    ja fail
    lea rdi, [h_out]
    mov rsi, [d_ptrs + %2]
    mov rdx, r12
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, h_out, r12
%endmacro

%macro REQUIRE_SCHED_EQ_IMM 2
    mov rax, [runtime_schedule_in + %1 * 8]
    cmp rax, %2
    jne fail
%endmacro

%macro REQUIRE_SCHED_EQ_SPLIT32 2
    mov rax, [runtime_schedule_in + %1 * 8]
    movsxd rbx, dword [split_meta_in + %2]
    cmp rax, rbx
    jne fail
%endmacro

%macro REQUIRE_SCHED_POSITIVE 1
    mov rax, [runtime_schedule_in + %1 * 8]
    cmp rax, 0
    jle fail
%endmacro

%macro REQUIRE_SCHED_EQ_SCHED 2
    mov rax, [runtime_schedule_in + %1 * 8]
    cmp rax, [runtime_schedule_in + %2 * 8]
    jne fail
%endmacro

%macro VALIDATE_RUNTIME_SCHEDULE 0
    REQUIRE_SCHED_POSITIVE SCHED_EVAL_STEPS
    REQUIRE_SCHED_POSITIVE SCHED_SEQ_LEN
    REQUIRE_SCHED_POSITIVE SCHED_VOCAB_SIZE
    REQUIRE_SCHED_POSITIVE SCHED_MODEL_DIM
    REQUIRE_SCHED_POSITIVE SCHED_MLP_DIM
    REQUIRE_SCHED_POSITIVE SCHED_TOTAL_BATCH_SIZE
    REQUIRE_SCHED_POSITIVE SCHED_EVAL_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_TRAIN_STREAM_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_VAL_STREAM_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_VAL_LOSS_VALUES
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_VALUES
    REQUIRE_SCHED_POSITIVE SCHED_TOKENS_PER_FWDBWD
    REQUIRE_SCHED_POSITIVE SCHED_WORLD_TOKENS_PER_FWDBWD
    REQUIRE_SCHED_POSITIVE SCHED_VAL_LOSS_BYTES
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_TENSOR_COUNT
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_STATE_COUNT
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_INDEX_ROWS
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_BYTES
    REQUIRE_SCHED_POSITIVE SCHED_N_HEAD
    REQUIRE_SCHED_POSITIVE SCHED_HEAD_DIM
    REQUIRE_SCHED_POSITIVE SCHED_QKV_DIM
    REQUIRE_SCHED_POSITIVE SCHED_ATTENTION_ROWS
    REQUIRE_SCHED_POSITIVE SCHED_MODEL_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_MLP_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_LOGIT_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_ATTENTION_SCORE_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_QKV_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_ATTENTION_ROWS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_MODEL_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_MLP_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_LOGIT_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    REQUIRE_SCHED_POSITIVE SCHED_BATCH_QKV_ELEMENTS

    REQUIRE_SCHED_EQ_IMM SCHED_WORLD_SIZE, 1
    REQUIRE_SCHED_EQ_IMM SCHED_CHECKPOINT_TENSOR_COUNT, 14
    REQUIRE_SCHED_EQ_IMM SCHED_CHECKPOINT_STATE_COUNT, 3

    REQUIRE_SCHED_EQ_SPLIT32 SCHED_EVAL_STEPS, 4
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_SEQ_LEN, 8
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_TRAIN_OFFSET, 12
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_TRAIN_STREAM_TOKENS, 16
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_VAL_OFFSET, 20
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_VAL_STREAM_TOKENS, 24

    REQUIRE_SCHED_EQ_SCHED SCHED_VAL_LOSS_VALUES, SCHED_EVAL_STEPS

    mov rax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    mov rbx, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    mov rbx, [runtime_schedule_in + SCHED_WORLD_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_WORLD_TOKENS_PER_FWDBWD * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_EVAL_STEPS * 8]
    mov rbx, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mul rbx
    test rdx, rdx
    jne fail
    mov rbx, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_EVAL_TOKENS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mov rbx, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    mov rbx, [runtime_schedule_in + SCHED_WORLD_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_WORLD_TOKENS_PER_FWDBWD * 8]
    jne fail
    mov rbx, [runtime_schedule_in + SCHED_GRAD_ACCUM_STEPS * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_TOTAL_BATCH_SIZE * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_EVAL_TOKENS * 8]
    inc rax
    cmp rax, [runtime_schedule_in + SCHED_VAL_STREAM_TOKENS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_VAL_LOSS_VALUES * 8]
    shl rax, 2
    cmp rax, [runtime_schedule_in + SCHED_VAL_LOSS_BYTES * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_CHECKPOINT_VALUES * 8]
    shl rax, 2
    cmp rax, [runtime_schedule_in + SCHED_CHECKPOINT_BYTES * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    mov rbx, [runtime_schedule_in + SCHED_CHECKPOINT_STATE_COUNT * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_CHECKPOINT_INDEX_ROWS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_N_HEAD * 8]
    mov rbx, [runtime_schedule_in + SCHED_HEAD_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_MODEL_DIM * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_MODEL_DIM * 8]
    mov rbx, 3
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_QKV_DIM * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mov rbx, [runtime_schedule_in + SCHED_QKV_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_QKV_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_N_HEAD * 8]
    mov rbx, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_ATTENTION_ROWS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mov rbx, [runtime_schedule_in + SCHED_MODEL_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_MODEL_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mov rbx, [runtime_schedule_in + SCHED_MLP_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_MLP_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mov rbx, [runtime_schedule_in + SCHED_VOCAB_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_LOGIT_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_ATTENTION_ROWS * 8]
    mov rbx, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_ATTENTION_SCORE_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    mov rbx, [runtime_schedule_in + SCHED_ATTENTION_ROWS * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_ATTENTION_ROWS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    mov rbx, [runtime_schedule_in + SCHED_MODEL_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_MODEL_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    mov rbx, [runtime_schedule_in + SCHED_MLP_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_MLP_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    mov rbx, [runtime_schedule_in + SCHED_VOCAB_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_LOGIT_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_BATCH_ATTENTION_ROWS * 8]
    mov rbx, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_ATTENTION_SCORE_ELEMENTS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    mov rbx, [runtime_schedule_in + SCHED_QKV_DIM * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_BATCH_QKV_ELEMENTS * 8]
    jne fail

    xor rcx, rcx
    xor r8, r8
%%checkpoint_index_loop:
    cmp rcx, [runtime_schedule_in + SCHED_CHECKPOINT_INDEX_ROWS * 8]
    jge %%checkpoint_index_done

    mov r9, rcx
    imul r9, CHECKPOINT_INDEX_ROW_BYTES

    mov rax, rcx
    xor rdx, rdx
    mov rbx, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    div rbx

    mov r10, [checkpoint_index_in + r9]
    cmp r10, rdx
    jne fail
    mov r10, [checkpoint_index_in + r9 + 8]
    cmp r10, rax
    jne fail
    mov r10, [checkpoint_index_in + r9 + 16]
    cmp r10, rdx
    jne fail
    mov r10, [checkpoint_index_in + r9 + CHECKPOINT_INDEX_OFFSET_VALUES]
    cmp r10, r8
    jne fail
    mov r10, [checkpoint_index_in + r9 + CHECKPOINT_INDEX_COUNT_VALUES]
    cmp r10, 0
    jle fail
    add r8, r10
    inc rcx
    jmp %%checkpoint_index_loop
%%checkpoint_index_done:
    cmp r8, [runtime_schedule_in + SCHED_CHECKPOINT_VALUES * 8]
    jne fail
%endmacro

%macro LOAD_VALIDATION_BATCH 0
    SET_PTR_ARG 0, P_DATASET
    SET_PTR_ARG 8, P_TOKENS
    SET_PTR_ARG 16, P_TARGETS
    mov rax, [val_step]
    imul rax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    PUSH_ARG 24, rax
    mov eax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    PUSH_ARG 32, rax
    mov eax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    PUSH_ARG 40, rax
    mov eax, [runtime_schedule_in + SCHED_VAL_OFFSET * 8]
    PUSH_ARG 48, rax
    LAUNCH_1D_SCHED f_batch_current_batch, SCHED_TOKENS_PER_FWDBWD, THREADS_1D, 32
%endmacro

%macro RECORD_VAL_LOSS 0
    SET_PTR_ARG 0, P_LOGITS
    SET_PTR_ARG 8, P_TARGETS
    SET_PTR_ARG 16, P_VAL_LOSS
    mov rax, [val_step]
    PUSH_ARG 24, rax
    mov eax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    PUSH_ARG 32, rax
    mov eax, [runtime_schedule_in + SCHED_VOCAB_SIZE * 8]
    PUSH_ARG 40, rax
    LAUNCH f_ce_loss, 1, 1, THREADS_1D, 24
%endmacro

%macro FORWARD_PASS 0
    SET_PTR_ARG 0, P_WTE
    SET_PTR_ARG 8, P_WPE
    SET_PTR_ARG 16, P_TOKENS
    SET_PTR_ARG 24, P_X
    PUSH_SCHED_ARG 48, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 40, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 32, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_MODEL_TILED f_embedding_batch, 24

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_LN1_W
    SET_PTR_ARG 16, P_LN1_B
    SET_PTR_ARG 24, P_LN1
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_layernorm, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_LN1
    SET_PTR_ARG 8, P_QKV_W
    SET_PTR_ARG 16, P_QKV
    PUSH_SCHED_ARG 40, SCHED_QKV_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_matmul, SCHED_QKV_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_QKV
    SET_PTR_ARG 8, P_QKV_B
    SET_PTR_ARG 16, P_QKV
    PUSH_SCHED_ARG 32, SCHED_QKV_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_1D_SCHED f_rowwise_add, SCHED_BATCH_QKV_ELEMENTS, THREADS_1D, 16

    SET_PTR_ARG 0, P_QKV
    SET_PTR_ARG 8, P_Q
    SET_PTR_ARG 16, P_K
    SET_PTR_ARG 24, P_V
    PUSH_SCHED_ARG 56, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 48, SCHED_N_HEAD
    PUSH_SCHED_ARG 40, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 32, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_qkv_batch, SCHED_HEAD_DIM, 32

    SET_PTR_ARG 0, P_Q
    SET_PTR_ARG 8, P_K
    SET_PTR_ARG 16, P_SCORES
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bqk_batch, SCHED_SEQ_LEN, 32

    SET_PTR_ARG 0, P_SCORES
    SET_PTR_ARG 8, P_MASKED
    mov eax, 0x3f3504f3
    PUSH_ARG 40, rax
    PUSH_SCHED_ARG 32, SCHED_N_HEAD
    PUSH_SCHED_ARG 24, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 16, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_cms_batch, SCHED_SEQ_LEN, 24

    SET_PTR_ARG 0, P_MASKED
    SET_PTR_ARG 8, P_PROBS
    PUSH_SCHED_ARG 24, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 16, SCHED_BATCH_ATTENTION_ROWS
    LAUNCH_REDUCE_ROWS_SCHED f_softmax, SCHED_BATCH_ATTENTION_ROWS, 16

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_V
    SET_PTR_ARG 16, P_ATTN_H
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bsv_batch, SCHED_HEAD_DIM, 32

    SET_PTR_ARG 0, P_ATTN_H
    SET_PTR_ARG 8, P_ATTN
    PUSH_SCHED_ARG 40, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 32, SCHED_N_HEAD
    PUSH_SCHED_ARG 24, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 16, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_SEQ_HEAD_Z_SCHED f_trans_batch, SCHED_HEAD_DIM, 24

    SET_PTR_ARG 0, P_ATTN
    SET_PTR_ARG 8, P_PROJ_W
    SET_PTR_ARG 16, P_ATTN_PROJ
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_matmul, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_ATTN_PROJ
    SET_PTR_ARG 8, P_PROJ_B
    SET_PTR_ARG 16, P_ATTN_PROJ
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_1D_SCHED f_rowwise_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 16

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_ATTN_PROJ
    SET_PTR_ARG 16, P_RES1
    PUSH_SCHED_ARG 24, SCHED_BATCH_MODEL_ELEMENTS
    LAUNCH_1D_SCHED f_residual_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 8

    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_LN2_W
    SET_PTR_ARG 16, P_LN2_B
    SET_PTR_ARG 24, P_LN2
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_layernorm, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_LN2
    SET_PTR_ARG 8, P_FC_W
    SET_PTR_ARG 16, P_FC
    PUSH_SCHED_ARG 40, SCHED_MLP_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_matmul, SCHED_MLP_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_FC_B
    SET_PTR_ARG 16, P_FC
    PUSH_SCHED_ARG 32, SCHED_MLP_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_1D_SCHED f_rowwise_add, SCHED_BATCH_MLP_ELEMENTS, THREADS_1D, 16

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_GELU
    PUSH_SCHED_ARG 16, SCHED_BATCH_MLP_ELEMENTS
    LAUNCH_1D_SCHED f_gelu, SCHED_BATCH_MLP_ELEMENTS, THREADS_1D, 8

    SET_PTR_ARG 0, P_GELU
    SET_PTR_ARG 8, P_MLP_W
    SET_PTR_ARG 16, P_MLP_OUT
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MLP_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_matmul, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_MLP_OUT
    SET_PTR_ARG 8, P_MLP_B
    SET_PTR_ARG 16, P_MLP_OUT
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_1D_SCHED f_rowwise_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 16

    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_MLP_OUT
    SET_PTR_ARG 16, P_RES2
    PUSH_SCHED_ARG 24, SCHED_BATCH_MODEL_ELEMENTS
    LAUNCH_1D_SCHED f_residual_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 8

    SET_PTR_ARG 0, P_RES2
    SET_PTR_ARG 8, P_WTE
    SET_PTR_ARG 16, P_LOGITS
    PUSH_SCHED_ARG 40, SCHED_VOCAB_SIZE
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mtb, SCHED_VOCAB_SIZE, SCHED_TOKENS_PER_FWDBWD, 24
%endmacro

_start:
    VALIDATE_RUNTIME_SCHEDULE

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

    GET_FUNC f_embedding, embedding_name
    GET_FUNC f_embedding_batch, embedding_batch_name
    GET_FUNC f_layernorm, layernorm_name
    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_mtb, mtb_name
    GET_FUNC f_rowwise_add, rowwise_add_name
    GET_FUNC f_residual_add, residual_add_name
    GET_FUNC f_qkv, qkv_name
    GET_FUNC f_qkv_batch, qkv_batch_name
    GET_FUNC f_bqk, bqk_name
    GET_FUNC f_bqk_batch, bqk_batch_name
    GET_FUNC f_cms, cms_name
    GET_FUNC f_cms_batch, cms_batch_name
    GET_FUNC f_softmax, softmax_name
    GET_FUNC f_bsv, bsv_name
    GET_FUNC f_bsv_batch, bsv_batch_name
    GET_FUNC f_trans, trans_name
    GET_FUNC f_trans_batch, trans_batch_name
    GET_FUNC f_gelu, gelu_name
    GET_FUNC f_ce_loss, ce_loss_name
    GET_FUNC f_batch_current, batch_current_name
    GET_FUNC f_batch_current_batch, batch_current_batch_name

    ALLOC_EMPTY_SCHED_I32 P_TOKENS, SCHED_TOKENS_PER_FWDBWD
    ALLOC_EMPTY_SCHED_I32 P_TARGETS, SCHED_TOKENS_PER_FWDBWD
    ALLOC_COPY_CHECKPOINT_PARAMS

    ALLOC_EMPTY_SCHED_F32 P_X, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_LN1, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_QKV, SCHED_BATCH_QKV_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_Q, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_K, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_V, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_SCORES, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_MASKED, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_PROBS, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_ATTN_H, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_ATTN, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_ATTN_PROJ, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_RES1, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_LN2, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_FC, SCHED_BATCH_MLP_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_GELU, SCHED_BATCH_MLP_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_MLP_OUT, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_RES2, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_LOGITS, SCHED_BATCH_LOGIT_ELEMENTS
    ALLOC_COPY_DATASET_SCHED P_DATASET
    ALLOC_EMPTY_SCHED_BYTES P_VAL_LOSS, SCHED_VAL_LOSS_BYTES

    mov qword [val_step], 0
.val_loop:
    LOAD_VALIDATION_BATCH
    FORWARD_PASS
    RECORD_VAL_LOSS
    inc qword [val_step]
    mov rax, [runtime_schedule_in + SCHED_EVAL_STEPS * 8]
    cmp qword [val_step], rax
    jl .val_loop

    DUMP_DEV_SCHED_BYTES val_loss_out_file, P_VAL_LOSS, SCHED_VAL_LOSS_BYTES

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit

fail:
    mov rdi, 1
    call sys_exit
