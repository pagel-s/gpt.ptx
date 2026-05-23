%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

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

section .data
    msg_ok db "Tiny transformer training step wrote updated parameters", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    embedding_name db "embedding", 0
    emb_bwd_name db "embedding_backward", 0
    layernorm_name db "layernorm", 0
    matmul_name db "naive_matmul", 0
    mtb_name db "matmul_transb", 0
    mtba_name db "matmul_transb_backward_a", 0
    mtbb_name db "matmul_transb_backward_b", 0
    rowwise_add_name db "rowwise_add", 0
    residual_add_name db "residual_add", 0
    qkv_name db "qkv_split", 0
    bqk_name db "bmm_qk_trans", 0
    cms_name db "causal_mask_scale", 0
    softmax_name db "softmax", 0
    bsv_name db "bmm_sv", 0
    trans_name db "transpose_out", 0
    gelu_name db "gelu", 0
    ce_name db "softmax_cross_entropy_grad", 0
    mba_name db "matmul_backward_a", 0
    mbb_name db "matmul_backward_b", 0
    rbg_name db "rowwise_bias_grad", 0
    gelu_bwd_name db "gelu_backward", 0
    lnbx_name db "layernorm_backward_x", 0
    lnwg_name db "layernorm_weight_grad", 0
    tob_name db "transpose_out_backward", 0
    bsvbs_name db "bmm_sv_backward_scores", 0
    bsvbv_name db "bmm_sv_backward_v", 0
    smb_name db "softmax_backward", 0
    cmsb_name db "causal_mask_scale_backward", 0
    bqkbq_name db "bmm_qk_trans_backward_q", 0
    bqkbk_name db "bmm_qk_trans_backward_k", 0
    qkvb_name db "qkv_split_backward", 0
    adamw_name db "adamw_update", 0

    tokens_in incbin "tests/tiny_transformer_training/tokens.bin"
    targets_in incbin "tests/tiny_transformer_training/targets.bin"
    wte_in incbin "tests/tiny_transformer_training/wte.bin"
    wpe_in incbin "tests/tiny_transformer_training/wpe.bin"
    ln1_w_in incbin "tests/tiny_transformer_training/ln1_w.bin"
    ln1_b_in incbin "tests/tiny_transformer_training/ln1_b.bin"
    qkv_w_in incbin "tests/tiny_transformer_training/qkv_w.bin"
    qkv_b_in incbin "tests/tiny_transformer_training/qkv_b.bin"
    proj_w_in incbin "tests/tiny_transformer_training/proj_w.bin"
    proj_b_in incbin "tests/tiny_transformer_training/proj_b.bin"
    ln2_w_in incbin "tests/tiny_transformer_training/ln2_w.bin"
    ln2_b_in incbin "tests/tiny_transformer_training/ln2_b.bin"
    fc_w_in incbin "tests/tiny_transformer_training/fc_w.bin"
    fc_b_in incbin "tests/tiny_transformer_training/fc_b.bin"
    mlp_w_in incbin "tests/tiny_transformer_training/mlp_w.bin"
    mlp_b_in incbin "tests/tiny_transformer_training/mlp_b.bin"
    wte_grad_init_in incbin "tests/tiny_transformer_training/wte_grad_init.bin"
    wpe_grad_init_in incbin "tests/tiny_transformer_training/wpe_grad_init.bin"

    wte_m_in incbin "tests/tiny_transformer_training/wte_m.bin"
    wte_v_in incbin "tests/tiny_transformer_training/wte_v.bin"
    wpe_m_in incbin "tests/tiny_transformer_training/wpe_m.bin"
    wpe_v_in incbin "tests/tiny_transformer_training/wpe_v.bin"
    ln1_w_m_in incbin "tests/tiny_transformer_training/ln1_w_m.bin"
    ln1_w_v_in incbin "tests/tiny_transformer_training/ln1_w_v.bin"
    ln1_b_m_in incbin "tests/tiny_transformer_training/ln1_b_m.bin"
    ln1_b_v_in incbin "tests/tiny_transformer_training/ln1_b_v.bin"
    qkv_w_m_in incbin "tests/tiny_transformer_training/qkv_w_m.bin"
    qkv_w_v_in incbin "tests/tiny_transformer_training/qkv_w_v.bin"
    qkv_b_m_in incbin "tests/tiny_transformer_training/qkv_b_m.bin"
    qkv_b_v_in incbin "tests/tiny_transformer_training/qkv_b_v.bin"
    proj_w_m_in incbin "tests/tiny_transformer_training/proj_w_m.bin"
    proj_w_v_in incbin "tests/tiny_transformer_training/proj_w_v.bin"
    proj_b_m_in incbin "tests/tiny_transformer_training/proj_b_m.bin"
    proj_b_v_in incbin "tests/tiny_transformer_training/proj_b_v.bin"
    ln2_w_m_in incbin "tests/tiny_transformer_training/ln2_w_m.bin"
    ln2_w_v_in incbin "tests/tiny_transformer_training/ln2_w_v.bin"
    ln2_b_m_in incbin "tests/tiny_transformer_training/ln2_b_m.bin"
    ln2_b_v_in incbin "tests/tiny_transformer_training/ln2_b_v.bin"
    fc_w_m_in incbin "tests/tiny_transformer_training/fc_w_m.bin"
    fc_w_v_in incbin "tests/tiny_transformer_training/fc_w_v.bin"
    fc_b_m_in incbin "tests/tiny_transformer_training/fc_b_m.bin"
    fc_b_v_in incbin "tests/tiny_transformer_training/fc_b_v.bin"
    mlp_w_m_in incbin "tests/tiny_transformer_training/mlp_w_m.bin"
    mlp_w_v_in incbin "tests/tiny_transformer_training/mlp_w_v.bin"
    mlp_b_m_in incbin "tests/tiny_transformer_training/mlp_b_m.bin"
    mlp_b_v_in incbin "tests/tiny_transformer_training/mlp_b_v.bin"

    wte_out_file db "tests/tiny_transformer_training/wte_updated_gpu.bin", 0
    wpe_out_file db "tests/tiny_transformer_training/wpe_updated_gpu.bin", 0
    ln1_w_out_file db "tests/tiny_transformer_training/ln1_w_updated_gpu.bin", 0
    ln1_b_out_file db "tests/tiny_transformer_training/ln1_b_updated_gpu.bin", 0
    qkv_w_out_file db "tests/tiny_transformer_training/qkv_w_updated_gpu.bin", 0
    qkv_b_out_file db "tests/tiny_transformer_training/qkv_b_updated_gpu.bin", 0
    proj_w_out_file db "tests/tiny_transformer_training/proj_w_updated_gpu.bin", 0
    proj_b_out_file db "tests/tiny_transformer_training/proj_b_updated_gpu.bin", 0
    ln2_w_out_file db "tests/tiny_transformer_training/ln2_w_updated_gpu.bin", 0
    ln2_b_out_file db "tests/tiny_transformer_training/ln2_b_updated_gpu.bin", 0
    fc_w_out_file db "tests/tiny_transformer_training/fc_w_updated_gpu.bin", 0
    fc_b_out_file db "tests/tiny_transformer_training/fc_b_updated_gpu.bin", 0
    mlp_w_out_file db "tests/tiny_transformer_training/mlp_w_updated_gpu.bin", 0
    mlp_b_out_file db "tests/tiny_transformer_training/mlp_b_updated_gpu.bin", 0

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_embedding resq 1
    f_emb_bwd resq 1
    f_layernorm resq 1
    f_matmul resq 1
    f_mtb resq 1
    f_mtba resq 1
    f_mtbb resq 1
    f_rowwise_add resq 1
    f_residual_add resq 1
    f_qkv resq 1
    f_bqk resq 1
    f_cms resq 1
    f_softmax resq 1
    f_bsv resq 1
    f_trans resq 1
    f_gelu resq 1
    f_ce resq 1
    f_mba resq 1
    f_mbb resq 1
    f_rbg resq 1
    f_gelu_bwd resq 1
    f_lnbx resq 1
    f_lnwg resq 1
    f_tob resq 1
    f_bsvbs resq 1
    f_bsvbv resq 1
    f_smb resq 1
    f_cmsb resq 1
    f_bqkbq resq 1
    f_bqkbk resq 1
    f_qkvb resq 1
    f_adamw resq 1
    kernel_args resq 16
    d_ptrs resq 110
    fd resq 1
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

%macro ADAMW_UPDATE 5
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, %2
    SET_PTR_ARG 16, %3
    SET_PTR_ARG 24, %4
    mov eax, 0x3a83126f
    PUSH_ARG 88, rax
    mov eax, 0x3dcccccd
    PUSH_ARG 80, rax
    mov eax, 0x3c23d70a
    PUSH_ARG 72, rax
    mov eax, 0x322bcc77
    PUSH_ARG 64, rax
    mov eax, 0x3f7fbe77
    PUSH_ARG 56, rax
    mov eax, 0x3f666666
    PUSH_ARG 48, rax
    mov eax, 0x3ba3d70a
    PUSH_ARG 40, rax
    PUSH_ARG 32, %5
    LAUNCH f_adamw, 1, 1, 64, 64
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

    GET_FUNC f_embedding, embedding_name
    GET_FUNC f_emb_bwd, emb_bwd_name
    GET_FUNC f_layernorm, layernorm_name
    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_mtb, mtb_name
    GET_FUNC f_mtba, mtba_name
    GET_FUNC f_mtbb, mtbb_name
    GET_FUNC f_rowwise_add, rowwise_add_name
    GET_FUNC f_residual_add, residual_add_name
    GET_FUNC f_qkv, qkv_name
    GET_FUNC f_bqk, bqk_name
    GET_FUNC f_cms, cms_name
    GET_FUNC f_softmax, softmax_name
    GET_FUNC f_bsv, bsv_name
    GET_FUNC f_trans, trans_name
    GET_FUNC f_gelu, gelu_name
    GET_FUNC f_ce, ce_name
    GET_FUNC f_mba, mba_name
    GET_FUNC f_mbb, mbb_name
    GET_FUNC f_rbg, rbg_name
    GET_FUNC f_gelu_bwd, gelu_bwd_name
    GET_FUNC f_lnbx, lnbx_name
    GET_FUNC f_lnwg, lnwg_name
    GET_FUNC f_tob, tob_name
    GET_FUNC f_bsvbs, bsvbs_name
    GET_FUNC f_bsvbv, bsvbv_name
    GET_FUNC f_smb, smb_name
    GET_FUNC f_cmsb, cmsb_name
    GET_FUNC f_bqkbq, bqkbq_name
    GET_FUNC f_bqkbk, bqkbk_name
    GET_FUNC f_qkvb, qkvb_name
    GET_FUNC f_adamw, adamw_name

    ALLOC_COPY P_TOKENS, tokens_in, 12
    ALLOC_COPY P_TARGETS, targets_in, 12
    ALLOC_COPY P_WTE, wte_in, 96
    ALLOC_COPY P_WPE, wpe_in, 48
    ALLOC_COPY P_LN1_W, ln1_w_in, 16
    ALLOC_COPY P_LN1_B, ln1_b_in, 16
    ALLOC_COPY P_QKV_W, qkv_w_in, 192
    ALLOC_COPY P_QKV_B, qkv_b_in, 48
    ALLOC_COPY P_PROJ_W, proj_w_in, 64
    ALLOC_COPY P_PROJ_B, proj_b_in, 16
    ALLOC_COPY P_LN2_W, ln2_w_in, 16
    ALLOC_COPY P_LN2_B, ln2_b_in, 16
    ALLOC_COPY P_FC_W, fc_w_in, 80
    ALLOC_COPY P_FC_B, fc_b_in, 20
    ALLOC_COPY P_MLP_W, mlp_w_in, 80
    ALLOC_COPY P_MLP_B, mlp_b_in, 16

    ALLOC_EMPTY P_X, 48
    ALLOC_EMPTY P_LN1, 48
    ALLOC_EMPTY P_QKV, 144
    ALLOC_EMPTY P_Q, 48
    ALLOC_EMPTY P_K, 48
    ALLOC_EMPTY P_V, 48
    ALLOC_EMPTY P_SCORES, 72
    ALLOC_EMPTY P_MASKED, 72
    ALLOC_EMPTY P_PROBS, 72
    ALLOC_EMPTY P_ATTN_H, 48
    ALLOC_EMPTY P_ATTN, 48
    ALLOC_EMPTY P_ATTN_PROJ, 48
    ALLOC_EMPTY P_RES1, 48
    ALLOC_EMPTY P_LN2, 48
    ALLOC_EMPTY P_FC, 60
    ALLOC_EMPTY P_GELU, 60
    ALLOC_EMPTY P_MLP_OUT, 48
    ALLOC_EMPTY P_RES2, 48
    ALLOC_EMPTY P_LOGITS, 72
    ALLOC_EMPTY P_DLOGITS, 72
    ALLOC_EMPTY P_DRES2, 48
    ALLOC_COPY P_D_WTE, wte_grad_init_in, 96
    ALLOC_COPY P_D_WPE, wpe_grad_init_in, 48
    ALLOC_EMPTY P_DGELU, 60
    ALLOC_EMPTY P_D_MLP_W, 80
    ALLOC_EMPTY P_D_MLP_B, 16
    ALLOC_EMPTY P_DFC, 60
    ALLOC_EMPTY P_DLN2, 48
    ALLOC_EMPTY P_D_FC_W, 80
    ALLOC_EMPTY P_D_FC_B, 20
    ALLOC_EMPTY P_DRES1_LN2, 48
    ALLOC_EMPTY P_D_LN2_W, 16
    ALLOC_EMPTY P_D_LN2_B, 16
    ALLOC_EMPTY P_DRES1, 48
    ALLOC_EMPTY P_DATTN, 48
    ALLOC_EMPTY P_D_PROJ_W, 64
    ALLOC_EMPTY P_D_PROJ_B, 16
    ALLOC_EMPTY P_DATTN_H, 48
    ALLOC_EMPTY P_DPROBS, 72
    ALLOC_EMPTY P_DV, 48
    ALLOC_EMPTY P_DMASKED, 72
    ALLOC_EMPTY P_DSCORES, 72
    ALLOC_EMPTY P_DQ, 48
    ALLOC_EMPTY P_DK, 48
    ALLOC_EMPTY P_DQKV, 144
    ALLOC_EMPTY P_DLN1, 48
    ALLOC_EMPTY P_D_QKV_W, 192
    ALLOC_EMPTY P_D_QKV_B, 48
    ALLOC_EMPTY P_DX_LN1, 48
    ALLOC_EMPTY P_D_LN1_W, 16
    ALLOC_EMPTY P_D_LN1_B, 16
    ALLOC_EMPTY P_DX_TOTAL, 48

    ALLOC_COPY P_WTE_M, wte_m_in, 96
    ALLOC_COPY P_WTE_V, wte_v_in, 96
    ALLOC_COPY P_WPE_M, wpe_m_in, 48
    ALLOC_COPY P_WPE_V, wpe_v_in, 48
    ALLOC_COPY P_LN1_W_M, ln1_w_m_in, 16
    ALLOC_COPY P_LN1_W_V, ln1_w_v_in, 16
    ALLOC_COPY P_LN1_B_M, ln1_b_m_in, 16
    ALLOC_COPY P_LN1_B_V, ln1_b_v_in, 16
    ALLOC_COPY P_QKV_W_M, qkv_w_m_in, 192
    ALLOC_COPY P_QKV_W_V, qkv_w_v_in, 192
    ALLOC_COPY P_QKV_B_M, qkv_b_m_in, 48
    ALLOC_COPY P_QKV_B_V, qkv_b_v_in, 48
    ALLOC_COPY P_PROJ_W_M, proj_w_m_in, 64
    ALLOC_COPY P_PROJ_W_V, proj_w_v_in, 64
    ALLOC_COPY P_PROJ_B_M, proj_b_m_in, 16
    ALLOC_COPY P_PROJ_B_V, proj_b_v_in, 16
    ALLOC_COPY P_LN2_W_M, ln2_w_m_in, 16
    ALLOC_COPY P_LN2_W_V, ln2_w_v_in, 16
    ALLOC_COPY P_LN2_B_M, ln2_b_m_in, 16
    ALLOC_COPY P_LN2_B_V, ln2_b_v_in, 16
    ALLOC_COPY P_FC_W_M, fc_w_m_in, 80
    ALLOC_COPY P_FC_W_V, fc_w_v_in, 80
    ALLOC_COPY P_FC_B_M, fc_b_m_in, 20
    ALLOC_COPY P_FC_B_V, fc_b_v_in, 20
    ALLOC_COPY P_MLP_W_M, mlp_w_m_in, 80
    ALLOC_COPY P_MLP_W_V, mlp_w_v_in, 80
    ALLOC_COPY P_MLP_B_M, mlp_b_m_in, 16
    ALLOC_COPY P_MLP_B_V, mlp_b_v_in, 16

    ; x = wte[tokens] + wpe[pos]
    SET_PTR_ARG 0, P_WTE
    SET_PTR_ARG 8, P_WPE
    SET_PTR_ARG 16, P_TOKENS
    SET_PTR_ARG 24, P_X
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_embedding, 3, 1, 4, 16

    ; ln1 = layernorm(x)
    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_LN1_W
    SET_PTR_ARG 16, P_LN1_B
    SET_PTR_ARG 24, P_LN1
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_layernorm, 3, 1, 1, 24

    ; attention block
    SET_PTR_ARG 0, P_LN1
    SET_PTR_ARG 8, P_QKV_W
    SET_PTR_ARG 16, P_QKV
    PUSH_ARG 40, 12
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 12, 3, 1, 24

    SET_PTR_ARG 0, P_QKV
    SET_PTR_ARG 8, P_QKV_B
    SET_PTR_ARG 16, P_QKV
    PUSH_ARG 32, 12
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    SET_PTR_ARG 0, P_QKV
    SET_PTR_ARG 8, P_Q
    SET_PTR_ARG 16, P_K
    SET_PTR_ARG 24, P_V
    PUSH_ARG 48, 2
    PUSH_ARG 40, 2
    PUSH_ARG 32, 3
    LAUNCH f_qkv, 2, 3, 2, 24

    SET_PTR_ARG 0, P_Q
    SET_PTR_ARG 8, P_K
    SET_PTR_ARG 16, P_SCORES
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqk, 2, 3, 3, 24

    SET_PTR_ARG 0, P_SCORES
    SET_PTR_ARG 8, P_MASKED
    mov eax, 0x3f3504f3
    PUSH_ARG 32, rax
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_cms, 2, 3, 3, 24

    SET_PTR_ARG 0, P_MASKED
    SET_PTR_ARG 8, P_PROBS
    PUSH_ARG 24, 3
    PUSH_ARG 16, 6
    LAUNCH f_softmax, 6, 1, 1, 16

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_V
    SET_PTR_ARG 16, P_ATTN_H
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsv, 2, 3, 2, 24

    SET_PTR_ARG 0, P_ATTN_H
    SET_PTR_ARG 8, P_ATTN
    PUSH_ARG 32, 2
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_trans, 3, 2, 2, 24

    SET_PTR_ARG 0, P_ATTN
    SET_PTR_ARG 8, P_PROJ_W
    SET_PTR_ARG 16, P_ATTN_PROJ
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 4, 3, 1, 24

    SET_PTR_ARG 0, P_ATTN_PROJ
    SET_PTR_ARG 8, P_PROJ_B
    SET_PTR_ARG 16, P_ATTN_PROJ
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_ATTN_PROJ
    SET_PTR_ARG 16, P_RES1
    PUSH_ARG 24, 12
    LAUNCH f_residual_add, 1, 1, 64, 8

    ; MLP block
    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_LN2_W
    SET_PTR_ARG 16, P_LN2_B
    SET_PTR_ARG 24, P_LN2
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_layernorm, 3, 1, 1, 24

    SET_PTR_ARG 0, P_LN2
    SET_PTR_ARG 8, P_FC_W
    SET_PTR_ARG 16, P_FC
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 5, 3, 1, 24

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_FC_B
    SET_PTR_ARG 16, P_FC
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_GELU
    PUSH_ARG 16, 15
    LAUNCH f_gelu, 1, 1, 32, 8

    SET_PTR_ARG 0, P_GELU
    SET_PTR_ARG 8, P_MLP_W
    SET_PTR_ARG 16, P_MLP_OUT
    PUSH_ARG 40, 4
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_matmul, 4, 3, 1, 24

    SET_PTR_ARG 0, P_MLP_OUT
    SET_PTR_ARG 8, P_MLP_B
    SET_PTR_ARG 16, P_MLP_OUT
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_rowwise_add, 1, 1, 64, 16

    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_MLP_OUT
    SET_PTR_ARG 16, P_RES2
    PUSH_ARG 24, 12
    LAUNCH f_residual_add, 1, 1, 64, 8

    ; logits = res2 @ wte^T
    SET_PTR_ARG 0, P_RES2
    SET_PTR_ARG 8, P_WTE
    SET_PTR_ARG 16, P_LOGITS
    PUSH_ARG 40, 6
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mtb, 6, 3, 1, 24

    ; backward from loss
    SET_PTR_ARG 0, P_LOGITS
    SET_PTR_ARG 8, P_TARGETS
    SET_PTR_ARG 16, P_DLOGITS
    PUSH_ARG 32, 6
    PUSH_ARG 24, 3
    LAUNCH f_ce, 3, 1, 1, 16

    ; dres2 = dlogits @ wte, d_wte starts as tied-head gradient
    SET_PTR_ARG 0, P_DLOGITS
    SET_PTR_ARG 8, P_WTE
    SET_PTR_ARG 16, P_DRES2
    PUSH_ARG 40, 6
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mtba, 4, 3, 1, 24

    SET_PTR_ARG 0, P_RES2
    SET_PTR_ARG 8, P_DLOGITS
    SET_PTR_ARG 16, P_D_WTE
    PUSH_ARG 40, 6
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mtbb, 4, 6, 1, 24

    ; MLP backward
    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_MLP_W
    SET_PTR_ARG 16, P_DGELU
    PUSH_ARG 40, 4
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_mba, 5, 3, 1, 24

    SET_PTR_ARG 0, P_GELU
    SET_PTR_ARG 8, P_DRES2
    SET_PTR_ARG 16, P_D_MLP_W
    PUSH_ARG 40, 4
    PUSH_ARG 32, 5
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 4, 5, 1, 24

    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_D_MLP_B
    PUSH_ARG 24, 4
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 4, 1, 1, 16

    SET_PTR_ARG 0, P_FC
    SET_PTR_ARG 8, P_DGELU
    SET_PTR_ARG 16, P_DFC
    PUSH_ARG 24, 15
    LAUNCH f_gelu_bwd, 1, 1, 32, 8

    SET_PTR_ARG 0, P_DFC
    SET_PTR_ARG 8, P_FC_W
    SET_PTR_ARG 16, P_DLN2
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mba, 4, 3, 1, 24

    SET_PTR_ARG 0, P_LN2
    SET_PTR_ARG 8, P_DFC
    SET_PTR_ARG 16, P_D_FC_W
    PUSH_ARG 40, 5
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 5, 4, 1, 24

    SET_PTR_ARG 0, P_DFC
    SET_PTR_ARG 8, P_D_FC_B
    PUSH_ARG 24, 5
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 5, 1, 1, 16

    ; ln2 backward and residual routing
    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_LN2_W
    SET_PTR_ARG 16, P_DLN2
    SET_PTR_ARG 24, P_DRES1_LN2
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_lnbx, 3, 1, 1, 24

    SET_PTR_ARG 0, P_RES1
    SET_PTR_ARG 8, P_DLN2
    SET_PTR_ARG 16, P_D_LN2_W
    mov eax, 0x3727c5ac
    PUSH_ARG 40, rax
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_lnwg, 4, 1, 1, 24

    SET_PTR_ARG 0, P_DLN2
    SET_PTR_ARG 8, P_D_LN2_B
    PUSH_ARG 24, 4
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 4, 1, 1, 16

    SET_PTR_ARG 0, P_DRES2
    SET_PTR_ARG 8, P_DRES1_LN2
    SET_PTR_ARG 16, P_DRES1
    PUSH_ARG 24, 12
    LAUNCH f_residual_add, 1, 1, 64, 8

    ; attention projection backward
    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_PROJ_W
    SET_PTR_ARG 16, P_DATTN
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mba, 4, 3, 1, 24

    SET_PTR_ARG 0, P_ATTN
    SET_PTR_ARG 8, P_DRES1
    SET_PTR_ARG 16, P_D_PROJ_W
    PUSH_ARG 40, 4
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 4, 4, 1, 24

    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_D_PROJ_B
    PUSH_ARG 24, 4
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 4, 1, 1, 16

    ; attention backward
    SET_PTR_ARG 0, P_DATTN
    SET_PTR_ARG 8, P_DATTN_H
    PUSH_ARG 32, 2
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_tob, 3, 2, 2, 24

    SET_PTR_ARG 0, P_DATTN_H
    SET_PTR_ARG 8, P_V
    SET_PTR_ARG 16, P_DPROBS
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsvbs, 2, 3, 3, 24

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_DATTN_H
    SET_PTR_ARG 16, P_DV
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bsvbv, 2, 3, 2, 24

    SET_PTR_ARG 0, P_PROBS
    SET_PTR_ARG 8, P_DPROBS
    SET_PTR_ARG 16, P_DMASKED
    PUSH_ARG 32, 3
    PUSH_ARG 24, 6
    LAUNCH f_smb, 6, 1, 1, 16

    SET_PTR_ARG 0, P_DMASKED
    SET_PTR_ARG 8, P_DSCORES
    mov eax, 0x3f3504f3
    PUSH_ARG 32, rax
    PUSH_ARG 24, 2
    PUSH_ARG 16, 3
    LAUNCH f_cmsb, 2, 3, 3, 24

    SET_PTR_ARG 0, P_DSCORES
    SET_PTR_ARG 8, P_K
    SET_PTR_ARG 16, P_DQ
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqkbq, 2, 3, 2, 24

    SET_PTR_ARG 0, P_DSCORES
    SET_PTR_ARG 8, P_Q
    SET_PTR_ARG 16, P_DK
    PUSH_ARG 40, 2
    PUSH_ARG 32, 2
    PUSH_ARG 24, 3
    LAUNCH f_bqkbk, 2, 3, 2, 24

    SET_PTR_ARG 0, P_DQ
    SET_PTR_ARG 8, P_DK
    SET_PTR_ARG 16, P_DV
    SET_PTR_ARG 24, P_DQKV
    PUSH_ARG 48, 2
    PUSH_ARG 40, 2
    PUSH_ARG 32, 3
    LAUNCH f_qkvb, 2, 3, 2, 24

    ; qkv projection and ln1 backward
    SET_PTR_ARG 0, P_DQKV
    SET_PTR_ARG 8, P_QKV_W
    SET_PTR_ARG 16, P_DLN1
    PUSH_ARG 40, 12
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mba, 4, 3, 1, 24

    SET_PTR_ARG 0, P_LN1
    SET_PTR_ARG 8, P_DQKV
    SET_PTR_ARG 16, P_D_QKV_W
    PUSH_ARG 40, 12
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_mbb, 12, 4, 1, 24

    SET_PTR_ARG 0, P_DQKV
    SET_PTR_ARG 8, P_D_QKV_B
    PUSH_ARG 24, 12
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 12, 1, 1, 16

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_LN1_W
    SET_PTR_ARG 16, P_DLN1
    SET_PTR_ARG 24, P_DX_LN1
    mov eax, 0x3727c5ac
    PUSH_ARG 48, rax
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_lnbx, 3, 1, 1, 24

    SET_PTR_ARG 0, P_X
    SET_PTR_ARG 8, P_DLN1
    SET_PTR_ARG 16, P_D_LN1_W
    mov eax, 0x3727c5ac
    PUSH_ARG 40, rax
    PUSH_ARG 32, 4
    PUSH_ARG 24, 3
    LAUNCH f_lnwg, 4, 1, 1, 24

    SET_PTR_ARG 0, P_DLN1
    SET_PTR_ARG 8, P_D_LN1_B
    PUSH_ARG 24, 4
    PUSH_ARG 16, 3
    LAUNCH f_rbg, 4, 1, 1, 16

    SET_PTR_ARG 0, P_DRES1
    SET_PTR_ARG 8, P_DX_LN1
    SET_PTR_ARG 16, P_DX_TOTAL
    PUSH_ARG 24, 12
    LAUNCH f_residual_add, 1, 1, 64, 8

    ; add input embedding gradients into d_wte/d_wpe
    SET_PTR_ARG 0, P_DX_TOTAL
    SET_PTR_ARG 8, P_TOKENS
    SET_PTR_ARG 16, P_D_WTE
    SET_PTR_ARG 24, P_D_WPE
    PUSH_ARG 40, 4
    PUSH_ARG 32, 3
    LAUNCH f_emb_bwd, 3, 1, 4, 16

    ; AdamW updates for embeddings and block parameters
    ADAMW_UPDATE P_WTE, P_D_WTE, P_WTE_M, P_WTE_V, 24
    ADAMW_UPDATE P_WPE, P_D_WPE, P_WPE_M, P_WPE_V, 12
    ADAMW_UPDATE P_LN1_W, P_D_LN1_W, P_LN1_W_M, P_LN1_W_V, 4
    ADAMW_UPDATE P_LN1_B, P_D_LN1_B, P_LN1_B_M, P_LN1_B_V, 4
    ADAMW_UPDATE P_QKV_W, P_D_QKV_W, P_QKV_W_M, P_QKV_W_V, 48
    ADAMW_UPDATE P_QKV_B, P_D_QKV_B, P_QKV_B_M, P_QKV_B_V, 12
    ADAMW_UPDATE P_PROJ_W, P_D_PROJ_W, P_PROJ_W_M, P_PROJ_W_V, 16
    ADAMW_UPDATE P_PROJ_B, P_D_PROJ_B, P_PROJ_B_M, P_PROJ_B_V, 4
    ADAMW_UPDATE P_LN2_W, P_D_LN2_W, P_LN2_W_M, P_LN2_W_V, 4
    ADAMW_UPDATE P_LN2_B, P_D_LN2_B, P_LN2_B_M, P_LN2_B_V, 4
    ADAMW_UPDATE P_FC_W, P_D_FC_W, P_FC_W_M, P_FC_W_V, 20
    ADAMW_UPDATE P_FC_B, P_D_FC_B, P_FC_B_M, P_FC_B_V, 5
    ADAMW_UPDATE P_MLP_W, P_D_MLP_W, P_MLP_W_M, P_MLP_W_V, 20
    ADAMW_UPDATE P_MLP_B, P_D_MLP_B, P_MLP_B_M, P_MLP_B_V, 4

    DUMP_DEV wte_out_file, P_WTE, 96
    DUMP_DEV wpe_out_file, P_WPE, 48
    DUMP_DEV ln1_w_out_file, P_LN1_W, 16
    DUMP_DEV ln1_b_out_file, P_LN1_B, 16
    DUMP_DEV qkv_w_out_file, P_QKV_W, 192
    DUMP_DEV qkv_b_out_file, P_QKV_B, 48
    DUMP_DEV proj_w_out_file, P_PROJ_W, 64
    DUMP_DEV proj_b_out_file, P_PROJ_B, 16
    DUMP_DEV ln2_w_out_file, P_LN2_W, 16
    DUMP_DEV ln2_b_out_file, P_LN2_B, 16
    DUMP_DEV fc_w_out_file, P_FC_W, 80
    DUMP_DEV fc_b_out_file, P_FC_B, 20
    DUMP_DEV mlp_w_out_file, P_MLP_W, 80
    DUMP_DEV mlp_b_out_file, P_MLP_B, 16

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit
