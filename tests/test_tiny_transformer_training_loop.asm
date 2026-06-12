%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_clock_gettime
extern sys_print

%define SEQ_LEN 4
%define TRAIN_STEPS 3
%define VAL_STEPS 1
%define DEVICE_BATCH_SIZE 2
%define GRAD_ACCUM_STEPS 2
%define TRAIN_STREAM_TOKENS (TRAIN_STEPS * GRAD_ACCUM_STEPS * DEVICE_BATCH_SIZE * SEQ_LEN + 1)
%define VAL_STREAM_TOKENS (VAL_STEPS * DEVICE_BATCH_SIZE * SEQ_LEN + 1)
%define DATASET_BYTES ((TRAIN_STREAM_TOKENS + VAL_STREAM_TOKENS) * 4)
%define SPLIT_META_BYTES 28
%define LOSS_BYTES (TRAIN_STEPS * 4)
%define VAL_LOSS_BYTES (VAL_STEPS * 4)
%define VOCAB 6
%define CHANNELS 4
%define MID 5
%define HEADS 2
%define HEAD_DIM 2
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
%define DEVICE_SLOT_INDEX_ROW_BYTES 40
%define DEVICE_SLOT_PARAM 0
%define DEVICE_SLOT_ACCUM_GRAD 8
%define DEVICE_SLOT_SCRATCH_GRAD 16
%define DEVICE_SLOT_OPTIM_M 24
%define DEVICE_SLOT_OPTIM_V 32
%define ALLOCATION_PLAN_FIELDS 14
%define ALLOCATION_PLAN_BUFFER_COUNT 5
%define ALLOCATION_PLAN_ROW_BYTES (ALLOCATION_PLAN_FIELDS * 8)
%define ALLOC_TENSOR_ID 0
%define ALLOC_BUFFER_KIND_ID 8
%define ALLOC_TOPOLOGY_ROW 16
%define ALLOC_STATE_ID 24
%define ALLOC_DEVICE_SLOT 32
%define ALLOC_PARAM_OFFSET 40
%define ALLOC_CHECKPOINT_OFFSET 48
%define ALLOC_COUNT 56
%define ALLOC_BYTE_COUNT 64
%define ALLOC_KIND_ID 72
%define ALLOC_LAYER_IDX 80
%define ALLOC_OPTIMIZER_GROUP_ID 88
%define ALLOC_DIM0 96
%define ALLOC_DIM1 104
%define BUFFER_PARAM 0
%define BUFFER_ACCUM_GRAD 1
%define BUFFER_SCRATCH_GRAD 2
%define BUFFER_OPTIM_M 3
%define BUFFER_OPTIM_V 4

%define OPTIMIZER_SCHEDULE_FIELDS 7
%define OPTIMIZER_SCHEDULE_ROW_BYTES (OPTIMIZER_SCHEDULE_FIELDS * 4)
%define OPTIMIZER_SCHEDULE_BYTES (TRAIN_STEPS * OPTIMIZER_SCHEDULE_ROW_BYTES)
%define OPT_LR 0
%define OPT_BETA1 1
%define OPT_BETA2 2
%define OPT_EPS 3
%define OPT_WEIGHT_DECAY 4
%define OPT_BIAS_CORRECTION1 5
%define OPT_BIAS_CORRECTION2 6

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
%define P_DLOGITS 280
%define P_DRES2 288
%define P_D_WTE 296
%define P_D_WPE 304
%define P_DGELU 312
%define P_D_MLP_W 320
%define P_D_MLP_B 328
%define P_DFC 336
%define P_DLN2 344
%define P_D_FC_W 352
%define P_D_FC_B 360
%define P_DRES1_LN2 368
%define P_D_LN2_W 376
%define P_D_LN2_B 384
%define P_DRES1 392
%define P_DATTN 400
%define P_D_PROJ_W 408
%define P_D_PROJ_B 416
%define P_DATTN_H 424
%define P_DPROBS 432
%define P_DV 440
%define P_DMASKED 448
%define P_DSCORES 456
%define P_DQ 464
%define P_DK 472
%define P_DQKV 480
%define P_DLN1 488
%define P_D_QKV_W 496
%define P_D_QKV_B 504
%define P_DX_LN1 512
%define P_D_LN1_W 520
%define P_D_LN1_B 528
%define P_DX_TOTAL 536
%define P_WTE_M 544
%define P_WTE_V 552
%define P_WPE_M 560
%define P_WPE_V 568
%define P_LN1_W_M 576
%define P_LN1_W_V 584
%define P_LN1_B_M 592
%define P_LN1_B_V 600
%define P_QKV_W_M 608
%define P_QKV_W_V 616
%define P_QKV_B_M 624
%define P_QKV_B_V 632
%define P_PROJ_W_M 640
%define P_PROJ_W_V 648
%define P_PROJ_B_M 656
%define P_PROJ_B_V 664
%define P_LN2_W_M 672
%define P_LN2_W_V 680
%define P_LN2_B_M 688
%define P_LN2_B_V 696
%define P_FC_W_M 704
%define P_FC_W_V 712
%define P_FC_B_M 720
%define P_FC_B_V 728
%define P_MLP_W_M 736
%define P_MLP_W_V 744
%define P_MLP_B_M 752
%define P_MLP_B_V 760
%define P_DATASET 768
%define P_LOSS 776
%define P_SPLIT_META 784
%define P_VAL_LOSS 792
%define P_G_WTE 800
%define P_G_WPE 808
%define P_G_LN1_W 816
%define P_G_LN1_B 824
%define P_G_QKV_W 832
%define P_G_QKV_B 840
%define P_G_PROJ_W 848
%define P_G_PROJ_B 856
%define P_G_LN2_W 864
%define P_G_LN2_B 872
%define P_G_FC_W 880
%define P_G_FC_B 888
%define P_G_MLP_W 896
%define P_G_MLP_B 904

section .data
    msg_ok db "Tiny transformer training loop wrote final state", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Tiny transformer training loop manifest check failed", 10
    msg_fail_len equ $ - msg_fail

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    embedding_name db "embedding", 0
    embedding_batch_name db "embedding_batch", 0
    emb_bwd_name db "embedding_backward", 0
    emb_bwd_batch_name db "embedding_backward_batch", 0
    layernorm_name db "layernorm", 0
    matmul_name db "naive_matmul", 0
    mtb_name db "matmul_transb", 0
    mtba_name db "matmul_transb_backward_a", 0
    mtbb_name db "matmul_transb_backward_b", 0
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
    ce_name db "softmax_cross_entropy_grad", 0
    ce_loss_name db "softmax_cross_entropy_loss", 0
    mba_name db "matmul_backward_a", 0
    mbb_name db "matmul_backward_b", 0
    rbg_name db "rowwise_bias_grad", 0
    gelu_bwd_name db "gelu_backward", 0
    lnbx_name db "layernorm_backward_x", 0
    lnwg_name db "layernorm_weight_grad", 0
    tob_name db "transpose_out_backward", 0
    tob_batch_name db "transpose_out_backward_batch", 0
    bsvbs_name db "bmm_sv_backward_scores", 0
    bsvbs_batch_name db "bmm_sv_backward_scores_batch", 0
    bsvbv_name db "bmm_sv_backward_v", 0
    bsvbv_batch_name db "bmm_sv_backward_v_batch", 0
    smb_name db "softmax_backward", 0
    cmsb_name db "causal_mask_scale_backward", 0
    cmsb_batch_name db "causal_mask_scale_backward_batch", 0
    bqkbq_name db "bmm_qk_trans_backward_q", 0
    bqkbq_batch_name db "bmm_qk_trans_backward_q_batch", 0
    bqkbk_name db "bmm_qk_trans_backward_k", 0
    bqkbk_batch_name db "bmm_qk_trans_backward_k_batch", 0
    qkvb_name db "qkv_split_backward", 0
    qkvb_batch_name db "qkv_split_backward_batch", 0
    adamw_name db "adamw_update", 0
    accum_name db "accum_add_div_f32", 0
    batch_current_name db "token_batch_current_offset", 0
    batch_current_batch_name db "token_batch_current_offset_batch", 0

    align 8
    runtime_schedule_in incbin "tests/tiny_transformer_training_loop/runtime_schedule_i64.bin"
    align 4
    optimizer_schedule_in incbin "tests/tiny_transformer_training_loop/optimizer_schedule_f32.bin"
    dataset_in incbin "tests/tiny_transformer_training_loop/dataset_i32.bin"
    split_meta_in incbin "tests/tiny_transformer_training_loop/split_meta_i32.bin"
    checkpoint_meta_in incbin "tests/tiny_transformer_training_loop/checkpoint_meta_i32.bin"
    align 8
    checkpoint_index_in incbin "tests/tiny_transformer_training_loop/checkpoint_index_i64.bin"
    device_slot_index_in incbin "tests/tiny_transformer_training_loop/device_slot_index_i64.bin"
    allocation_plan_in incbin "tests/tiny_transformer_training_loop/allocation_plan_i64.bin"
    align 4
    initial_params_in incbin "tests/tiny_transformer_training_loop/initial_params_f32.bin"
    zero_params_in incbin "tests/tiny_transformer_training_loop/zero_params_f32.bin"
    loss_out_file db "tests/tiny_transformer_training_loop/loss_before_gpu.bin", 0
    val_loss_out_file db "tests/tiny_transformer_training_loop/val_loss_gpu.bin", 0
    checkpoint_out_file db "tests/tiny_transformer_training_loop/checkpoint_final_gpu.bin", 0
    train_time_out_file db "tests/tiny_transformer_training_loop/train_time_ns_gpu.bin", 0
    runtime_schedule_checked_out_file db "tests/tiny_transformer_training_loop/runtime_schedule_checked_i64.bin", 0
    optimizer_schedule_checked_out_file db "tests/tiny_transformer_training_loop/optimizer_schedule_checked_f32.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_embedding resq 1
    f_embedding_batch resq 1
    f_emb_bwd resq 1
    f_emb_bwd_batch resq 1
    f_layernorm resq 1
    f_matmul resq 1
    f_mtb resq 1
    f_mtba resq 1
    f_mtbb resq 1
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
    f_ce resq 1
    f_ce_loss resq 1
    f_mba resq 1
    f_mbb resq 1
    f_rbg resq 1
    f_gelu_bwd resq 1
    f_lnbx resq 1
    f_lnwg resq 1
    f_tob resq 1
    f_tob_batch resq 1
    f_bsvbs resq 1
    f_bsvbs_batch resq 1
    f_bsvbv resq 1
    f_bsvbv_batch resq 1
    f_smb resq 1
    f_cmsb resq 1
    f_cmsb_batch resq 1
    f_bqkbq resq 1
    f_bqkbq_batch resq 1
    f_bqkbk resq 1
    f_bqkbk_batch resq 1
    f_qkvb resq 1
    f_qkvb_batch resq 1
    f_adamw resq 1
    f_accum resq 1
    f_batch_current resq 1
    f_batch_current_batch resq 1
    kernel_args resq 16
    d_ptrs resq 128
    fd resq 1
    train_step resq 1
    accum_step resq 1
    start_ts resq 2
    end_ts resq 2
    elapsed_ns resq 1
    h_out resb 4096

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

%macro ALLOC_COPY_PARAM_HOSTS 0
    xor r12, r12
%%param_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%param_done

    mov r13, r12
    imul r13, ALLOCATION_PLAN_BUFFER_COUNT
    add r13, BUFFER_PARAM
    imul r13, ALLOCATION_PLAN_ROW_BYTES
    mov r15, [allocation_plan_in + r13 + ALLOC_DEVICE_SLOT]

    lea rdi, [d_ptrs + r15]
    mov rsi, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_mem_alloc

    mov rdi, [d_ptrs + r15]
    mov rax, [allocation_plan_in + r13 + ALLOC_PARAM_OFFSET]
    shl rax, 2
    lea rsi, [initial_params_in + rax]
    mov rdx, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_memcpy_htod

    inc r12
    jmp %%param_loop
%%param_done:
%endmacro

%macro ALLOC_COPY_ACCUM_GRADS 0
    xor r12, r12
%%grad_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%grad_done

    mov r13, r12
    imul r13, ALLOCATION_PLAN_BUFFER_COUNT
    add r13, BUFFER_ACCUM_GRAD
    imul r13, ALLOCATION_PLAN_ROW_BYTES
    mov r15, [allocation_plan_in + r13 + ALLOC_DEVICE_SLOT]

    lea rdi, [d_ptrs + r15]
    mov rsi, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_mem_alloc

    mov rdi, [d_ptrs + r15]
    mov rax, [allocation_plan_in + r13 + ALLOC_PARAM_OFFSET]
    shl rax, 2
    lea rsi, [zero_params_in + rax]
    mov rdx, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_memcpy_htod

    inc r12
    jmp %%grad_loop
%%grad_done:
%endmacro

%macro ALLOC_COPY_SCRATCH_GRADS 0
    xor r12, r12
%%scratch_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%scratch_done

    mov r13, r12
    imul r13, ALLOCATION_PLAN_BUFFER_COUNT
    add r13, BUFFER_SCRATCH_GRAD
    imul r13, ALLOCATION_PLAN_ROW_BYTES
    mov r15, [allocation_plan_in + r13 + ALLOC_DEVICE_SLOT]

    lea rdi, [d_ptrs + r15]
    mov rsi, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_mem_alloc

    mov rdi, [d_ptrs + r15]
    mov rax, [allocation_plan_in + r13 + ALLOC_PARAM_OFFSET]
    shl rax, 2
    lea rsi, [zero_params_in + rax]
    mov rdx, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_memcpy_htod

    inc r12
    jmp %%scratch_loop
%%scratch_done:
%endmacro

%macro ALLOC_COPY_OPT_STATE 2
    xor r12, r12
%%state_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%state_done

    mov r13, r12
    imul r13, ALLOCATION_PLAN_BUFFER_COUNT
    add r13, %1
    imul r13, ALLOCATION_PLAN_ROW_BYTES
    mov r15, [allocation_plan_in + r13 + ALLOC_DEVICE_SLOT]

    lea rdi, [d_ptrs + r15]
    mov rsi, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_mem_alloc

    mov rdi, [d_ptrs + r15]
    mov rax, [allocation_plan_in + r13 + ALLOC_PARAM_OFFSET]
    shl rax, 2
    lea rsi, [zero_params_in + rax]
    mov rdx, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT]
    call cuda_memcpy_htod

    inc r12
    jmp %%state_loop
%%state_done:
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

%macro LOAD_GRID_CEIL_INDEX 2
    mov rax, [checkpoint_index_in + (%1) * CHECKPOINT_INDEX_ROW_BYTES + CHECKPOINT_INDEX_COUNT_VALUES]
    add rax, %2 - 1
    xor rdx, rdx
    mov r10, %2
    div r10
    mov r10, rax
%endmacro

%macro LAUNCH_1D_SCHED 4
    LOAD_GRID_CEIL_SCHED %2, %3
    LAUNCH %1, r10, 1, %3, %4
%endmacro

%macro LAUNCH_REDUCE_COLS_SCHED 3
    LAUNCH %1, [runtime_schedule_in + %2 * 8], 1, THREADS_1D, %3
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

%macro ADAMW_UPDATE_ALL 0
    xor r12, r12
%%update_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%update_done

    mov r13, r12
    imul r13, CHECKPOINT_INDEX_ROW_BYTES
    mov r11, r12
    imul r11, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r14, [train_step]
    imul r14, OPTIMIZER_SCHEDULE_ROW_BYTES

    mov r15, [device_slot_index_in + r11 + DEVICE_SLOT_PARAM]
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 0], rax
    mov r15, [device_slot_index_in + r11 + DEVICE_SLOT_ACCUM_GRAD]
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 8], rax
    mov r15, [device_slot_index_in + r11 + DEVICE_SLOT_OPTIM_M]
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 16], rax
    mov r15, [device_slot_index_in + r11 + DEVICE_SLOT_OPTIM_V]
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 24], rax

    mov eax, [optimizer_schedule_in + r14 + OPT_BIAS_CORRECTION2 * 4]
    PUSH_ARG 88, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_BIAS_CORRECTION1 * 4]
    PUSH_ARG 80, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_WEIGHT_DECAY * 4]
    PUSH_ARG 72, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_EPS * 4]
    PUSH_ARG 64, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_BETA2 * 4]
    PUSH_ARG 56, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_BETA1 * 4]
    PUSH_ARG 48, rax
    mov eax, [optimizer_schedule_in + r14 + OPT_LR * 4]
    PUSH_ARG 40, rax
    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    PUSH_ARG 32, rax

    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    add rax, THREADS_1D - 1
    xor rdx, rdx
    mov r10, THREADS_1D
    div r10
    mov r10, rax
    LAUNCH f_adamw, r10, 1, THREADS_1D, 64

    inc r12
    jmp %%update_loop
%%update_done:
%endmacro

%macro RESET_ACCUM_GRADS 0
    xor r12, r12
%%reset_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%reset_done

    mov r13, r12
    imul r13, CHECKPOINT_INDEX_ROW_BYTES
    mov r14, r12
    imul r14, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r15, [device_slot_index_in + r14 + DEVICE_SLOT_ACCUM_GRAD]

    mov rdi, [d_ptrs + r15]
    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_PARAM_OFFSET_VALUES]
    shl rax, 2
    lea rsi, [zero_params_in + rax]
    mov rdx, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    shl rdx, 2
    call cuda_memcpy_htod

    inc r12
    jmp %%reset_loop
%%reset_done:
%endmacro

%macro ACCUM_PARAM_GRADS 0
    xor r12, r12
%%accum_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge %%accum_done

    mov r13, r12
    imul r13, CHECKPOINT_INDEX_ROW_BYTES
    mov r11, r12
    imul r11, DEVICE_SLOT_INDEX_ROW_BYTES

    mov r14, [device_slot_index_in + r11 + DEVICE_SLOT_ACCUM_GRAD]
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0], rax
    mov r14, [device_slot_index_in + r11 + DEVICE_SLOT_SCRATCH_GRAD]
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 8], rax
    mov rax, [runtime_schedule_in + SCHED_GRAD_ACCUM_STEPS * 8]
    PUSH_ARG 16, rax
    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    PUSH_ARG 24, rax

    mov rax, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    add rax, THREADS_1D - 1
    xor rdx, rdx
    mov r10, THREADS_1D
    div r10
    mov r10, rax
    LAUNCH f_accum, r10, 1, THREADS_1D, 16

    inc r12
    jmp %%accum_loop
%%accum_done:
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

%macro WRITE_OUTPUT_DYNAMIC 3
    mov r12, %3
    mov rdi, %1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, r12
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
    cmp r12, 4096
    ja fail
    lea rdi, [h_out]
    mov rsi, [d_ptrs + %2]
    mov rdx, r12
    call cuda_memcpy_dtoh
    WRITE_OUTPUT_DYNAMIC %1, h_out, r12
%endmacro

%macro OPEN_OUTPUT 1
    mov rdi, %1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
%endmacro

%macro WRITE_DEV_CHUNK 2
    lea rdi, [h_out]
    mov rsi, [d_ptrs + %1]
    mov rdx, %2
    call cuda_memcpy_dtoh
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, %2
    call sys_write
%endmacro

%macro WRITE_FINAL_CHECKPOINT_INDEX 0
    xor r12, r12
%%write_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_INDEX_ROWS * 8]
    jge %%write_done

    mov r13, r12
    imul r13, CHECKPOINT_INDEX_ROW_BYTES
    mov r14, [checkpoint_index_in + r13 + CHECKPOINT_INDEX_COUNT_VALUES]
    shl r14, 2
    cmp r14, 4096
    ja fail

    mov rbx, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    cmp r12, rbx
    jl %%param_slot

    mov rax, rbx
    shl rax, 1
    cmp r12, rax
    jl %%m_slot

    mov rax, r12
    sub rax, rbx
    sub rax, rbx
    imul rax, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r15, [device_slot_index_in + rax + DEVICE_SLOT_OPTIM_V]
    jmp %%write_chunk

%%m_slot:
    mov rax, r12
    sub rax, rbx
    imul rax, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r15, [device_slot_index_in + rax + DEVICE_SLOT_OPTIM_M]
    jmp %%write_chunk

%%param_slot:
    mov rax, r12
    imul rax, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r15, [device_slot_index_in + rax + DEVICE_SLOT_PARAM]

%%write_chunk:
    lea rdi, [h_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, r14
    call cuda_memcpy_dtoh
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, r14
    call sys_write
    cmp rax, r14
    jne fail

    inc r12
    jmp %%write_loop
%%write_done:
%endmacro

%macro CLOSE_OUTPUT 0
    mov rdi, [fd]
    call sys_close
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

%macro REQUIRE_SCHED_EQ_CHECKPOINT_META32 2
    mov rax, [runtime_schedule_in + %1 * 8]
    movsxd rbx, dword [checkpoint_meta_in + %2]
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
    REQUIRE_SCHED_POSITIVE SCHED_NUM_ITERATIONS
    REQUIRE_SCHED_POSITIVE SCHED_EVAL_STEPS
    REQUIRE_SCHED_POSITIVE SCHED_SEQ_LEN
    REQUIRE_SCHED_POSITIVE SCHED_VOCAB_SIZE
    REQUIRE_SCHED_POSITIVE SCHED_MODEL_DIM
    REQUIRE_SCHED_POSITIVE SCHED_MLP_DIM
    REQUIRE_SCHED_POSITIVE SCHED_TOTAL_BATCH_SIZE
    REQUIRE_SCHED_POSITIVE SCHED_TOTAL_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_EVAL_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_TRAIN_STREAM_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_VAL_STREAM_TOKENS
    REQUIRE_SCHED_POSITIVE SCHED_LOSS_VALUES
    REQUIRE_SCHED_POSITIVE SCHED_VAL_LOSS_VALUES
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_VALUES
    REQUIRE_SCHED_POSITIVE SCHED_TOKENS_PER_FWDBWD
    REQUIRE_SCHED_POSITIVE SCHED_WORLD_TOKENS_PER_FWDBWD
    REQUIRE_SCHED_POSITIVE SCHED_LOSS_BYTES
    REQUIRE_SCHED_POSITIVE SCHED_VAL_LOSS_BYTES
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_TENSOR_COUNT
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_STATE_COUNT
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_INDEX_ROWS
    REQUIRE_SCHED_POSITIVE SCHED_CHECKPOINT_BYTES
    REQUIRE_SCHED_POSITIVE SCHED_OPTIMIZER_SCHEDULE_ROWS
    REQUIRE_SCHED_POSITIVE SCHED_OPTIMIZER_SCHEDULE_FIELDS
    REQUIRE_SCHED_POSITIVE SCHED_OPTIMIZER_SCHEDULE_BYTES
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
    REQUIRE_SCHED_EQ_IMM SCHED_OPTIMIZER_SCHEDULE_FIELDS, OPTIMIZER_SCHEDULE_FIELDS
    REQUIRE_SCHED_EQ_IMM SCHED_CHECKPOINT_TENSOR_COUNT, 14
    REQUIRE_SCHED_EQ_IMM SCHED_CHECKPOINT_STATE_COUNT, 3

    REQUIRE_SCHED_EQ_SPLIT32 SCHED_NUM_ITERATIONS, 0
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_EVAL_STEPS, 4
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_SEQ_LEN, 8
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_TRAIN_OFFSET, 12
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_TRAIN_STREAM_TOKENS, 16
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_VAL_OFFSET, 20
    REQUIRE_SCHED_EQ_SPLIT32 SCHED_VAL_STREAM_TOKENS, 24

    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_MAGIC, 0
    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_VERSION, 4
    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_TENSOR_COUNT, 8
    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_STATE_COUNT, 12
    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_INDEX_ROWS, 16
    REQUIRE_SCHED_EQ_CHECKPOINT_META32 SCHED_CHECKPOINT_VALUES, 20

    REQUIRE_SCHED_EQ_SCHED SCHED_LOSS_VALUES, SCHED_NUM_ITERATIONS
    REQUIRE_SCHED_EQ_SCHED SCHED_VAL_LOSS_VALUES, SCHED_EVAL_STEPS
    REQUIRE_SCHED_EQ_SCHED SCHED_OPTIMIZER_SCHEDULE_ROWS, SCHED_NUM_ITERATIONS

    mov rax, [runtime_schedule_in + SCHED_NUM_ITERATIONS * 8]
    mov rbx, [runtime_schedule_in + SCHED_TOTAL_BATCH_SIZE * 8]
    mul rbx
    test rdx, rdx
    jne fail
    cmp rax, [runtime_schedule_in + SCHED_TOTAL_TOKENS * 8]
    jne fail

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

    mov rax, [runtime_schedule_in + SCHED_TOTAL_TOKENS * 8]
    inc rax
    cmp rax, [runtime_schedule_in + SCHED_TRAIN_STREAM_TOKENS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_EVAL_TOKENS * 8]
    inc rax
    cmp rax, [runtime_schedule_in + SCHED_VAL_STREAM_TOKENS * 8]
    jne fail

    mov rax, [runtime_schedule_in + SCHED_LOSS_VALUES * 8]
    shl rax, 2
    cmp rax, [runtime_schedule_in + SCHED_LOSS_BYTES * 8]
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

    mov rax, [runtime_schedule_in + SCHED_OPTIMIZER_SCHEDULE_ROWS * 8]
    mov rbx, [runtime_schedule_in + SCHED_OPTIMIZER_SCHEDULE_FIELDS * 8]
    mul rbx
    test rdx, rdx
    jne fail
    shl rax, 2
    cmp rax, [runtime_schedule_in + SCHED_OPTIMIZER_SCHEDULE_BYTES * 8]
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

%macro LOAD_CURRENT_BATCH 0
    SET_PTR_ARG 0, P_DATASET
    SET_PTR_ARG 8, P_TOKENS
    SET_PTR_ARG 16, P_TARGETS
    mov rax, [train_step]
    imul rax, [runtime_schedule_in + SCHED_GRAD_ACCUM_STEPS * 8]
    add rax, [accum_step]
    imul rax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    PUSH_ARG 24, rax
    mov eax, [runtime_schedule_in + SCHED_DEVICE_BATCH_SIZE * 8]
    PUSH_ARG 32, rax
    mov eax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    PUSH_ARG 40, rax
    mov eax, [runtime_schedule_in + SCHED_TRAIN_OFFSET * 8]
    PUSH_ARG 48, rax
    LAUNCH_1D_SCHED f_batch_current_batch, SCHED_TOKENS_PER_FWDBWD, THREADS_1D, 32
%endmacro

%macro LOAD_VALIDATION_BATCH 0
    SET_PTR_ARG 0, P_DATASET
    SET_PTR_ARG 8, P_TOKENS
    SET_PTR_ARG 16, P_TARGETS
    mov rax, [train_step]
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

%macro RESET_WPE_GRAD 0
    xor r12, r12
%%find_wpe_loop:
    cmp r12, [runtime_schedule_in + SCHED_CHECKPOINT_TENSOR_COUNT * 8]
    jge fail
    mov r14, r12
    imul r14, DEVICE_SLOT_INDEX_ROW_BYTES
    mov r13, [device_slot_index_in + r14 + DEVICE_SLOT_SCRATCH_GRAD]
    cmp r13, P_D_WPE
    je %%found_wpe
    inc r12
    jmp %%find_wpe_loop

%%found_wpe:
    mov r14, r12
    imul r14, CHECKPOINT_INDEX_ROW_BYTES
    mov rdi, [d_ptrs + r13]
    mov rax, [checkpoint_index_in + r14 + CHECKPOINT_INDEX_PARAM_OFFSET_VALUES]
    shl rax, 2
    lea rsi, [zero_params_in + rax]
    mov rdx, [checkpoint_index_in + r14 + CHECKPOINT_INDEX_COUNT_VALUES]
    shl rdx, 2
    call cuda_memcpy_htod
%endmacro

%macro RECORD_LOSS 0
    SET_PTR_ARG 0, P_LOGITS
    SET_PTR_ARG 8, P_TARGETS
    SET_PTR_ARG 16, P_LOSS
    mov rax, [train_step]
    PUSH_ARG 24, rax
    mov eax, [runtime_schedule_in + SCHED_SEQ_LEN * 8]
    PUSH_ARG 32, rax
    mov eax, [runtime_schedule_in + SCHED_VOCAB_SIZE * 8]
    PUSH_ARG 40, rax
    LAUNCH f_ce_loss, 1, 1, THREADS_1D, 24
%endmacro

%macro RECORD_VAL_LOSS 0
    SET_PTR_ARG 0, P_LOGITS
    SET_PTR_ARG 8, P_TARGETS
    SET_PTR_ARG 16, P_VAL_LOSS
    mov rax, [train_step]
    PUSH_ARG 24, rax
    mov eax, [runtime_schedule_in + SCHED_TOKENS_PER_FWDBWD * 8]
    PUSH_ARG 32, rax
    mov eax, [runtime_schedule_in + SCHED_VOCAB_SIZE * 8]
    PUSH_ARG 40, rax
    LAUNCH f_ce_loss, 1, 1, THREADS_1D, 24
%endmacro

%macro NOW 1
    mov rdi, CLOCK_MONOTONIC
    lea rsi, [%1]
    call sys_clock_gettime
%endmacro

%macro RECORD_ELAPSED_NS 0
    mov rax, [end_ts]
    mov rcx, 1000000000
    mul rcx
    add rax, [end_ts + 8]
    mov r8, rax
    mov rax, [start_ts]
    mov rcx, 1000000000
    mul rcx
    add rax, [start_ts + 8]
    sub r8, rax
    mov [elapsed_ns], r8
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
    GET_FUNC f_emb_bwd, emb_bwd_name
    GET_FUNC f_emb_bwd_batch, emb_bwd_batch_name
    GET_FUNC f_layernorm, layernorm_name
    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_mtb, mtb_name
    GET_FUNC f_mtba, mtba_name
    GET_FUNC f_mtbb, mtbb_name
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
    GET_FUNC f_ce, ce_name
    GET_FUNC f_ce_loss, ce_loss_name
    GET_FUNC f_mba, mba_name
    GET_FUNC f_mbb, mbb_name
    GET_FUNC f_rbg, rbg_name
    GET_FUNC f_gelu_bwd, gelu_bwd_name
    GET_FUNC f_lnbx, lnbx_name
    GET_FUNC f_lnwg, lnwg_name
    GET_FUNC f_tob, tob_name
    GET_FUNC f_tob_batch, tob_batch_name
    GET_FUNC f_bsvbs, bsvbs_name
    GET_FUNC f_bsvbs_batch, bsvbs_batch_name
    GET_FUNC f_bsvbv, bsvbv_name
    GET_FUNC f_bsvbv_batch, bsvbv_batch_name
    GET_FUNC f_smb, smb_name
    GET_FUNC f_cmsb, cmsb_name
    GET_FUNC f_cmsb_batch, cmsb_batch_name
    GET_FUNC f_bqkbq, bqkbq_name
    GET_FUNC f_bqkbq_batch, bqkbq_batch_name
    GET_FUNC f_bqkbk, bqkbk_name
    GET_FUNC f_bqkbk_batch, bqkbk_batch_name
    GET_FUNC f_qkvb, qkvb_name
    GET_FUNC f_qkvb_batch, qkvb_batch_name
    GET_FUNC f_adamw, adamw_name
    GET_FUNC f_accum, accum_name
    GET_FUNC f_batch_current, batch_current_name
    GET_FUNC f_batch_current_batch, batch_current_batch_name

    ALLOC_EMPTY_SCHED_I32 P_TOKENS, SCHED_TOKENS_PER_FWDBWD
    ALLOC_EMPTY_SCHED_I32 P_TARGETS, SCHED_TOKENS_PER_FWDBWD
    ALLOC_COPY_DATASET_SCHED P_DATASET
    ALLOC_EMPTY_SCHED_BYTES P_LOSS, SCHED_LOSS_BYTES
    ALLOC_COPY P_SPLIT_META, split_meta_in, SPLIT_META_BYTES
    ALLOC_EMPTY_SCHED_BYTES P_VAL_LOSS, SCHED_VAL_LOSS_BYTES
    ALLOC_COPY_ACCUM_GRADS
    ALLOC_COPY_PARAM_HOSTS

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
    ALLOC_EMPTY_SCHED_F32 P_DLOGITS, SCHED_BATCH_LOGIT_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DRES2, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_COPY_SCRATCH_GRADS
    ALLOC_EMPTY_SCHED_F32 P_DGELU, SCHED_BATCH_MLP_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DFC, SCHED_BATCH_MLP_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DLN2, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DRES1_LN2, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DRES1, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DATTN, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DATTN_H, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DPROBS, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DV, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DMASKED, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DSCORES, SCHED_BATCH_ATTENTION_SCORE_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DQ, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DK, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DQKV, SCHED_BATCH_QKV_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DLN1, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DX_LN1, SCHED_BATCH_MODEL_ELEMENTS
    ALLOC_EMPTY_SCHED_F32 P_DX_TOTAL, SCHED_BATCH_MODEL_ELEMENTS

    ALLOC_COPY_OPT_STATE BUFFER_OPTIM_M, 1
    ALLOC_COPY_OPT_STATE BUFFER_OPTIM_V, 2

    NOW start_ts
    mov qword [train_step], 0
.train_loop:
    RESET_ACCUM_GRADS
    mov qword [accum_step], 0
.accum_loop:
    LOAD_CURRENT_BATCH
    RESET_WPE_GRAD

    ; x = wte[tokens] + wpe[pos]
    SET_PTR_ARG 0, P_WTE
    SET_PTR_ARG 8, P_WPE
    SET_PTR_ARG 16, P_TOKENS
    SET_PTR_ARG 24, P_X
    PUSH_SCHED_ARG 48, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 40, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 32, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_MODEL_TILED f_embedding_batch, 24

    ; ln1 = layernorm(x)
    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_LN1_W
    SET_PTR_ARG 16, P_LN1_B
    SET_PTR_ARG 24, P_LN1
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_layernorm, SCHED_TOKENS_PER_FWDBWD, 24

    ; attention block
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

    ; MLP block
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

    ; logits = res2 @ wte^T
    SET_PTR_ARG 0, P_RES2
    SET_PTR_ARG 8, P_WTE
    SET_PTR_ARG 16, P_LOGITS
    PUSH_SCHED_ARG 40, SCHED_VOCAB_SIZE
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mtb, SCHED_VOCAB_SIZE, SCHED_TOKENS_PER_FWDBWD, 24
    cmp qword [accum_step], 0
    jne .skip_record_train_loss
    RECORD_LOSS
.skip_record_train_loss:

    ; backward from loss
    SET_PTR_ARG 0, P_LOGITS
    SET_PTR_ARG 8, P_TARGETS
    SET_PTR_ARG 16, P_DLOGITS
    PUSH_SCHED_ARG 32, SCHED_VOCAB_SIZE
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_ce, SCHED_TOKENS_PER_FWDBWD, 16

    ; dres2 = dlogits @ wte, d_wte starts as tied-head gradient
    SET_PTR_ARG 0, P_DLOGITS
    SET_PTR_ARG 8, P_WTE
    SET_PTR_ARG 16, P_DRES2
    PUSH_SCHED_ARG 40, SCHED_VOCAB_SIZE
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mtba, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_RES2
    SET_PTR_ARG 8, P_DLOGITS
    SET_PTR_ARG 16, P_D_WTE
    PUSH_SCHED_ARG 40, SCHED_VOCAB_SIZE
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mtbb, SCHED_MODEL_DIM, SCHED_VOCAB_SIZE, 24

    ; MLP backward
    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_MLP_W
    SET_PTR_ARG 16, P_DGELU
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MLP_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mba, SCHED_MLP_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_GELU
    SET_PTR_ARG 8, P_DRES2
    SET_PTR_ARG 16, P_D_MLP_W
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MLP_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mbb, SCHED_MODEL_DIM, SCHED_MLP_DIM, 24

    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_D_MLP_B
    PUSH_SCHED_ARG 24, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_MODEL_DIM, 16

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_DGELU
    SET_PTR_ARG 16, P_DFC
    PUSH_SCHED_ARG 24, SCHED_BATCH_MLP_ELEMENTS
    LAUNCH_1D_SCHED f_gelu_bwd, SCHED_BATCH_MLP_ELEMENTS, THREADS_1D, 8

    SET_PTR_ARG 0, P_DFC
    SET_PTR_ARG 8, P_FC_W
    SET_PTR_ARG 16, P_DLN2
    PUSH_SCHED_ARG 40, SCHED_MLP_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mba, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_LN2
    SET_PTR_ARG 8, P_DFC
    SET_PTR_ARG 16, P_D_FC_W
    PUSH_SCHED_ARG 40, SCHED_MLP_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mbb, SCHED_MLP_DIM, SCHED_MODEL_DIM, 24

    SET_PTR_ARG 0, P_DFC
    SET_PTR_ARG 8, P_D_FC_B
    PUSH_SCHED_ARG 24, SCHED_MLP_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_MLP_DIM, 16

    ; ln2 backward and residual routing
    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_LN2_W
    SET_PTR_ARG 16, P_DLN2
    SET_PTR_ARG 24, P_DRES1_LN2
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_lnbx, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_DLN2
    SET_PTR_ARG 16, P_D_LN2_W
    mov eax, 0x3727c5ac
    PUSH_ARG 40, rax
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_lnwg, SCHED_MODEL_DIM, 24

    SET_PTR_ARG 0, P_DLN2
    SET_PTR_ARG 8, P_D_LN2_B
    PUSH_SCHED_ARG 24, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_MODEL_DIM, 16

    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_DRES1_LN2
    SET_PTR_ARG 16, P_DRES1
    PUSH_SCHED_ARG 24, SCHED_BATCH_MODEL_ELEMENTS
    LAUNCH_1D_SCHED f_residual_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 8

    ; attention projection backward
    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_PROJ_W
    SET_PTR_ARG 16, P_DATTN
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mba, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_ATTN
    SET_PTR_ARG 8, P_DRES1
    SET_PTR_ARG 16, P_D_PROJ_W
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mbb, SCHED_MODEL_DIM, SCHED_MODEL_DIM, 24

    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_D_PROJ_B
    PUSH_SCHED_ARG 24, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_MODEL_DIM, 16

    ; attention backward
    SET_PTR_ARG 0, P_DATTN
    SET_PTR_ARG 8, P_DATTN_H
    PUSH_SCHED_ARG 40, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 32, SCHED_N_HEAD
    PUSH_SCHED_ARG 24, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 16, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_SEQ_HEAD_Z_SCHED f_tob_batch, SCHED_HEAD_DIM, 24

    SET_PTR_ARG 0, P_DATTN_H
    SET_PTR_ARG 8, P_V
    SET_PTR_ARG 16, P_DPROBS
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bsvbs_batch, SCHED_SEQ_LEN, 32

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_DATTN_H
    SET_PTR_ARG 16, P_DV
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bsvbv_batch, SCHED_HEAD_DIM, 32

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_DPROBS
    SET_PTR_ARG 16, P_DMASKED
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_BATCH_ATTENTION_ROWS
    LAUNCH_REDUCE_ROWS_SCHED f_smb, SCHED_BATCH_ATTENTION_ROWS, 16

    SET_PTR_ARG 0, P_DMASKED
    SET_PTR_ARG 8, P_DSCORES
    mov eax, 0x3f3504f3
    PUSH_ARG 40, rax
    PUSH_SCHED_ARG 32, SCHED_N_HEAD
    PUSH_SCHED_ARG 24, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 16, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_cmsb_batch, SCHED_SEQ_LEN, 24

    SET_PTR_ARG 0, P_DSCORES
    SET_PTR_ARG 8, P_K
    SET_PTR_ARG 16, P_DQ
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bqkbq_batch, SCHED_HEAD_DIM, 32

    SET_PTR_ARG 0, P_DSCORES
    SET_PTR_ARG 8, P_Q
    SET_PTR_ARG 16, P_DK
    PUSH_SCHED_ARG 48, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 40, SCHED_N_HEAD
    PUSH_SCHED_ARG 32, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 24, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_bqkbk_batch, SCHED_HEAD_DIM, 32

    SET_PTR_ARG 0, P_DQ
    SET_PTR_ARG 8, P_DK
    SET_PTR_ARG 16, P_DV
    SET_PTR_ARG 24, P_DQKV
    PUSH_SCHED_ARG 56, SCHED_HEAD_DIM
    PUSH_SCHED_ARG 48, SCHED_N_HEAD
    PUSH_SCHED_ARG 40, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 32, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_HEAD_SEQ_Z_SCHED f_qkvb_batch, SCHED_HEAD_DIM, 32

    ; qkv projection and ln1 backward
    SET_PTR_ARG 0, P_DQKV
    SET_PTR_ARG 8, P_QKV_W
    SET_PTR_ARG 16, P_DLN1
    PUSH_SCHED_ARG 40, SCHED_QKV_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mba, SCHED_MODEL_DIM, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_LN1
    SET_PTR_ARG 8, P_DQKV
    SET_PTR_ARG 16, P_D_QKV_W
    PUSH_SCHED_ARG 40, SCHED_QKV_DIM
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_MATMUL_SCHED f_mbb, SCHED_QKV_DIM, SCHED_MODEL_DIM, 24

    SET_PTR_ARG 0, P_DQKV
    SET_PTR_ARG 8, P_D_QKV_B
    PUSH_SCHED_ARG 24, SCHED_QKV_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_QKV_DIM, 16

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_LN1_W
    SET_PTR_ARG 16, P_DLN1
    SET_PTR_ARG 24, P_DX_LN1
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_SCHED_ARG 40, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 32, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_ROWS_SCHED f_lnbx, SCHED_TOKENS_PER_FWDBWD, 24

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_DLN1
    SET_PTR_ARG 16, P_D_LN1_W
    mov eax, 0x3727c5ac
    PUSH_ARG 40, rax
    PUSH_SCHED_ARG 32, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 24, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_lnwg, SCHED_MODEL_DIM, 24

    SET_PTR_ARG 0, P_DLN1
    SET_PTR_ARG 8, P_D_LN1_B
    PUSH_SCHED_ARG 24, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 16, SCHED_TOKENS_PER_FWDBWD
    LAUNCH_REDUCE_COLS_SCHED f_rbg, SCHED_MODEL_DIM, 16

    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_DX_LN1
    SET_PTR_ARG 16, P_DX_TOTAL
    PUSH_SCHED_ARG 24, SCHED_BATCH_MODEL_ELEMENTS
    LAUNCH_1D_SCHED f_residual_add, SCHED_BATCH_MODEL_ELEMENTS, THREADS_1D, 8

    ; add input embedding gradients into d_wte/d_wpe
    SET_PTR_ARG 0, P_DX_TOTAL
    SET_PTR_ARG 8, P_TOKENS
    SET_PTR_ARG 16, P_D_WTE
    SET_PTR_ARG 24, P_D_WPE
    PUSH_SCHED_ARG 48, SCHED_MODEL_DIM
    PUSH_SCHED_ARG 40, SCHED_SEQ_LEN
    PUSH_SCHED_ARG 32, SCHED_DEVICE_BATCH_SIZE
    LAUNCH_BATCH_MODEL_TILED f_emb_bwd_batch, 24

    ACCUM_PARAM_GRADS

    inc qword [accum_step]
    mov rax, [runtime_schedule_in + SCHED_GRAD_ACCUM_STEPS * 8]
    cmp qword [accum_step], rax
    jl .accum_loop

    ; AdamW updates for generated parameter rows.
    ADAMW_UPDATE_ALL

    inc qword [train_step]
    mov rax, [runtime_schedule_in + SCHED_NUM_ITERATIONS * 8]
    cmp qword [train_step], rax
    jl .train_loop
    NOW end_ts
    RECORD_ELAPSED_NS

    mov qword [train_step], 0
.val_loop:
    LOAD_VALIDATION_BATCH

    ; Validation forward pass with the final trained weights.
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

    RECORD_VAL_LOSS

    inc qword [train_step]
    mov rax, [runtime_schedule_in + SCHED_EVAL_STEPS * 8]
    cmp qword [train_step], rax
    jl .val_loop

    DUMP_DEV_SCHED_BYTES loss_out_file, P_LOSS, SCHED_LOSS_BYTES
    DUMP_DEV_SCHED_BYTES val_loss_out_file, P_VAL_LOSS, SCHED_VAL_LOSS_BYTES

    OPEN_OUTPUT checkpoint_out_file
    WRITE_FINAL_CHECKPOINT_INDEX
    CLOSE_OUTPUT

    WRITE_OUTPUT train_time_out_file, elapsed_ns, 8
    WRITE_OUTPUT runtime_schedule_checked_out_file, runtime_schedule_in, RUNTIME_SCHEDULE_BYTES
    WRITE_OUTPUT_DYNAMIC optimizer_schedule_checked_out_file, optimizer_schedule_in, [runtime_schedule_in + SCHED_OPTIMIZER_SCHEDULE_BYTES * 8]

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit

fail:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, 1
    call sys_exit
