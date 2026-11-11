; Muon launch orchestration over fixed d_ptrs workspace slots:
; 0 param, 8 grad, 16 momentum, 24 factored second moment,
; 32/40 X ping-pong, 48 row sums, 56 scalar sum,
; 64/72/80 Gram temporaries, 88 product, 96 v_mean,
; 104 contributions, 112/120 scalar sums.
; The including translation unit provides SET_PTR_ARG, PUSH_ARG, LAUNCH,
; f_* function handles, and scalar bit cells named muon_*_bits.

%macro MUON_POLAR_ITER 8
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, %1
    SET_PTR_ARG 16, 64
    ; Gram kernels share their operands and retain increasing-order F32 FMA.
%if %8 = 1
    PUSH_ARG 40, %7
    PUSH_ARG 32, %7
    PUSH_ARG 24, %6
    LAUNCH f_gram_tall, ((%7 + 63) / 64), ((%7 + 63) / 64), 16, 16, 24
%else
    PUSH_ARG 40, %6
    PUSH_ARG 32, %7
    PUSH_ARG 24, %6
    LAUNCH f_gram, ((%6 + 63) / 64), ((%6 + 63) / 64), 16, 16, 24
%endif

    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 64
    SET_PTR_ARG 16, 72
    PUSH_ARG 40, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 32, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 24, (%8 * %7 + (1 - %8) * %6)
    LAUNCH f_matmul, (((%8 * %7 + (1 - %8) * %6) + 63) / 64), (((%8 * %7 + (1 - %8) * %6) + 63) / 64), 16, 16, 24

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
    LAUNCH f_matmul, ((%7 + 63) / 64), ((%6 + 63) / 64), 16, 16, 24
%else
    SET_PTR_ARG 0, 80
    SET_PTR_ARG 8, %1
    SET_PTR_ARG 16, 88
    PUSH_ARG 40, %6
    PUSH_ARG 32, %7
    PUSH_ARG 24, %6
    LAUNCH f_matmul, ((%7 + 63) / 64), ((%6 + 63) / 64), 16, 16, 24
%endif

    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 88
    SET_PTR_ARG 16, %2
    mov eax, %3
    PUSH_ARG 32, rax
    PUSH_ARG 24, (%6 * %7)
    LAUNCH f_polar_update, ((%6 * %7 + 63) / 64), 1, 64, 1, 16
%endmacro

; M, N, polar_tall, variance_tall
%macro MUON_RUN_STEP 4
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 32
    mov eax, [muon_momentum_bits]
    PUSH_ARG 32, rax
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_momentum, ((%1 * %2 + 63) / 64), 1, 64, 1, 16

    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 48
    PUSH_ARG 24, %2
    PUSH_ARG 16, %1
    LAUNCH f_row_square, ((%1 + 3) / 4), 1, 128, 1, 16
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 56
    PUSH_ARG 24, %1
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 32, 1, 16
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 56
    SET_PTR_ARG 16, 32
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_normalize, ((%1 * %2 + 63) / 64), 1, 64, 1, 8

    MUON_POLAR_ITER 32, 40, 0x4102813f, 0xc1b3ddc9, 0x417e0f71, %1, %2, %3
    MUON_POLAR_ITER 40, 32, 0x40815faf, 0xc033c54e, 0x3f00012b, %1, %2, %3
    MUON_POLAR_ITER 32, 40, 0x40791116, 0xc0317061, 0x3f018d77, %1, %2, %3
    MUON_POLAR_ITER 40, 32, 0x405249ca, 0xc0178f6f, 0x3eedd1aa, %1, %2, %3
    MUON_POLAR_ITER 32, 40, 0x40162dbc, 0xbfdada2a, 0x3ed8b253, %1, %2, %3

    SET_PTR_ARG 0, 40
    SET_PTR_ARG 8, 96
    PUSH_ARG 32, %4
    PUSH_ARG 24, %2
    PUSH_ARG 16, %1
%if %4 = 1
    LAUNCH f_variance_row, ((%1 + 3) / 4), 1, 128, 1, 24
%else
    ; Each lane owns a column: accesses across lanes are contiguous.
    LAUNCH f_variance, ((%2 + 63) / 64), 1, 64, 1, 24
%endif
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 112
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 32, 1, 16
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 104
    mov eax, [muon_beta2_bits]
    PUSH_ARG 40, rax
    PUSH_ARG 32, (%4 * %2 + (1 - %4) * %1)
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    LAUNCH f_variance_update, (((%4 * %1 + (1 - %4) * %2) + 63) / 64), 1, 64, 1, 24
    SET_PTR_ARG 0, 104
    SET_PTR_ARG 8, 120
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 32, 1, 16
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
    mov eax, [muon_weight_decay_bits]
    PUSH_ARG 32, rax
    mov eax, [muon_lr_bits]
    PUSH_ARG 24, rax
    PUSH_ARG 16, (%1 * %2)
    LAUNCH f_cautious, ((%1 * %2 + 63) / 64), 1, 64, 1, 24
%endmacro
