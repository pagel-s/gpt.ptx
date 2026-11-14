; Muon launch orchestration over fixed d_ptrs workspace slots:
; 0 param, 8 grad, 16 momentum, 24 factored second moment,
; 32/40 X ping-pong, 48 row sums, 56 scalar sum,
; 64/72/80 Gram temporaries, 88 product, 96 v_mean,
; 104 contributions, 112/120 scalar sums.
; The including translation unit provides SET_PTR_ARG, PUSH_ARG, LAUNCH,
; f_* function handles, and scalar bit cells named muon_*_bits.

; A slot, B slot, output slot, base slot, M, K, N, alpha bits, beta bits.
; The product epilogue preserves mul(beta, product) then fma(alpha, base, product).
%macro MUON_PRODUCT 9
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, %2
    SET_PTR_ARG 16, %3
    SET_PTR_ARG 24, %4
    mov eax, %9
    PUSH_ARG 64, rax
    mov eax, %8
    PUSH_ARG 56, rax
    PUSH_ARG 48, %7
    PUSH_ARG 40, %6
    PUSH_ARG 32, %5
%if %5 >= 256 && %7 >= 256 && (%5 % 32) = 0 && (%6 % 128) = 0 && (%7 % 64) = 0 && (%5 = %7 || %6 != 384)
    SET_PTR_ARG 16, 88
%if %5 = %7 && %5 >= 384 && (%5 % 64) = 0
    LAUNCH f_matmul_square_split4, (%7 / 64), ((%5 / 64) * 4), 16, 8, 40
%elif %5 != %7 && %5 >= 384 && %7 >= 384 && (%7 % 128) = 0
    LAUNCH f_matmul_wide_split4, (%7 / 128), ((%5 / 32) * 4), 16, 8, 40
%else
    LAUNCH f_matmul_split4, (%7 / 64), ((%5 / 32) * 4), 16, 8, 40
%endif
    SET_PTR_ARG 0, 88
    SET_PTR_ARG 8, %3
    SET_PTR_ARG 16, %4
    PUSH_ARG 24, (%5 * %7)
    mov eax, %8
    PUSH_ARG 32, rax
    mov eax, %9
    PUSH_ARG 40, rax
    LAUNCH f_polynomial_reduce4, (((%5 * %7) + 255) / 256), 1, 256, 1, 24
%elif %1 = 64 && %2 = 64 && %5 = %6 && %6 = %7 && (%5 % 32) = 0
    ; Only the Gram-square polynomial input is guaranteed symmetric.
    PUSH_ARG 72, 1
    LAUNCH f_matmul_async32, (%7 / 32), (%5 / 32), 16, 8, 48
%elif %5 = %7 && %5 >= 512 && %5 < 640 && (%5 % 64) = 0 && (%6 % 32) = 0
    ; Smaller square grids need the additional CTAs of the 32-row tile.
    LAUNCH f_matmul64, (%7 / 64), (%5 / 32), 16, 8, 40
%elif %5 >= 448 && %7 >= 448 && (%5 % 64) = 0 && (%6 % 32) = 0 && (%7 % 64) = 0
    ; K16 staging leaves room for enough 64x64 tiles on rectangular products.
    LAUNCH f_matmul_square64, (%7 / 64), (%5 / 64), 16, 8, 40
%elif %5 != %7 && %5 >= 384 && %7 >= 384 && (%5 % 32) = 0 && (%6 % 32) = 0 && (%7 % 128) = 0
    LAUNCH f_matmul128, (%7 / 128), (%5 / 32), 16, 8, 40
%elif %5 >= 256 && %7 >= 256 && (%5 % 32) = 0 && (%6 % 32) = 0 && (%7 % 64) = 0
    LAUNCH f_matmul64, (%7 / 64), (%5 / 32), 16, 8, 40
%elif (%5 % 32) = 0 && (%6 % 32) = 0 && (%7 % 32) = 0
    PUSH_ARG 72, 0
    LAUNCH f_matmul_async32, (%7 / 32), (%5 / 32), 16, 8, 48
%else
    LAUNCH f_matmul, ((%7 + 31) / 32), ((%5 + 31) / 32), 16, 8, 40
%endif
%endmacro


; Even tile counts fold a rectangle into the symmetric triangle using integers.
; Odd tile counts retain the compact general triangular enumeration.
%macro MUON_GRAM_COMPACT 2
%ifidni %1, f_gram_split4_tail
%if (%2 % 2) = 0
    LAUNCH %1, (%2 + 1), (%2 * 2), 16, 8, 24
%else
    LAUNCH %1, (%2 * (%2 + 1) / 2), 4, 16, 8, 24
%endif
%else
    LAUNCH %1, (%2 * (%2 + 1) / 2), 4, 16, 8, 24
%endif
%endmacro

%macro MUON_POLAR_ITER 8
%if %8 = 1 && %7 >= 384 && (%7 % 64) = 0 && %6 >= 128 && (%6 % 32) = 0
    ; Larger tall matrices reuse each staged operand across a 32x32 tile.
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 64
    PUSH_ARG 24, %7
    PUSH_ARG 16, %6
%if %7 >= 576
    ; Larger grids benefit from the smaller per-warp K16 staging allocation.
    LAUNCH f_gram_reduce32_k16, ((%7 / 32) * ((%7 / 32) + 1) / 2), 1, 128, 1, 16
%else
    LAUNCH f_gram_reduce32, ((%7 / 32) * ((%7 / 32) + 1) / 2), 1, 128, 1, 16
%endif
%elif %8 = 1 && %7 < 384 && %7 >= 64 && (%7 % 64) = 0 && %6 >= 128 && (%6 % 32) = 0
    ; Warp-local partitions preserve the existing split4 Gram arithmetic.
    ; Small tall Grams use 16x16 output tiles to keep enough CTAs active.
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 64
    PUSH_ARG 24, %7
    PUSH_ARG 16, %6
    LAUNCH f_gram_reduce16, ((%7 / 16) * ((%7 / 16) + 1) / 2), 1, 128, 1, 16
%else
%if (%8 * %7 + (1 - %8) * %6) >= 64 && ((%8 * %7 + (1 - %8) * %6) % 64) = 0 && ((%8 * %6 + (1 - %8) * %7) % 32) = 0 && (%8 * %6 + (1 - %8) * %7) >= 128
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 88
    PUSH_ARG 32, %8
    PUSH_ARG 24, %7
    PUSH_ARG 16, %6
%if ((%8 * %6 + (1 - %8) * %7) % 128) != 0 || (%8 * %7 + (1 - %8) * %6) <= 128 || ((%8 * %7 + (1 - %8) * %6) <= 384 && %8 = 0)
    MUON_GRAM_COMPACT f_gram_split4_tail, (((%8 * %7 + (1 - %8) * %6) + 31) / 32)
%else
%if %8 = 0 && %6 != %7 && (%6 = 576 || %6 = 640 || %6 = 768 || %6 = 832 || %6 = 960)
    ; K16 removes shared-memory occupancy cliffs on these rectangular Grams.
    MUON_GRAM_COMPACT f_gram_split4_k16, (((%8 * %7 + (1 - %8) * %6) + 63) / 64)
%else
    MUON_GRAM_COMPACT f_gram_split4, (((%8 * %7 + (1 - %8) * %6) + 63) / 64)
%endif
%endif
    SET_PTR_ARG 0, 88
    SET_PTR_ARG 8, 64
    PUSH_ARG 16, ((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6))
    LAUNCH f_gram_reduce4, ((((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6)) + 255) / 256), 1, 256, 1, 8
%else
    SET_PTR_ARG 0, %1
    SET_PTR_ARG 8, 64
    PUSH_ARG 32, %8
    PUSH_ARG 24, %7
    PUSH_ARG 16, %6
    LAUNCH f_gram, (((%8 * %7 + (1 - %8) * %6) + 31) / 32), (((%8 * %7 + (1 - %8) * %6) + 31) / 32), 16, 8, 24
%endif

%endif

%if (%8 * %7 + (1 - %8) * %6) >= 704 && (%8 * %7 + (1 - %8) * %6) <= 960 && ((%8 * %7 + (1 - %8) * %6) % 128) = 64
    ; Symmetric input permits a fused four-part reduction and polynomial.
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 80
    PUSH_ARG 16, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 24, (%8 * %7 + (1 - %8) * %6)
    mov eax, %4
    PUSH_ARG 32, rax
    mov eax, %5
    PUSH_ARG 40, rax
    LAUNCH f_gram_square_poly, (((%8 * %7 + (1 - %8) * %6) / 32) * (((%8 * %7 + (1 - %8) * %6) / 32) + 1) / 2), 1, 128, 1, 32
%elif (%8 * %7 + (1 - %8) * %6) >= 192 && ((%8 * %7 + (1 - %8) * %6) % 64) = 0
    ; The Gram is symmetric, so G*G equals the existing split-K G*transpose(G).
    ; Reuse the four-part scratch after the first Gram has been reduced.
    SET_PTR_ARG 0, 64
    SET_PTR_ARG 8, 88
    PUSH_ARG 32, 0
    PUSH_ARG 24, (%8 * %7 + (1 - %8) * %6)
    PUSH_ARG 16, (%8 * %7 + (1 - %8) * %6)
%if ((%8 * %7 + (1 - %8) * %6) % 128) != 0 || (%8 * %7 + (1 - %8) * %6) <= 384
    MUON_GRAM_COMPACT f_gram_split4_tail, ((%8 * %7 + (1 - %8) * %6) / 32)
%else
%if (%8 * %7 + (1 - %8) * %6) = 640
    MUON_GRAM_COMPACT f_gram_split4_k16, ((%8 * %7 + (1 - %8) * %6) / 64)
%else
    MUON_GRAM_COMPACT f_gram_split4, ((%8 * %7 + (1 - %8) * %6) / 64)
%endif
%endif
    SET_PTR_ARG 0, 88
    SET_PTR_ARG 8, 80
    SET_PTR_ARG 16, 64
    PUSH_ARG 24, ((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6))
    mov eax, %4
    PUSH_ARG 32, rax
    mov eax, %5
    PUSH_ARG 40, rax
    LAUNCH f_polynomial_reduce4, ((((%8 * %7 + (1 - %8) * %6) * (%8 * %7 + (1 - %8) * %6)) + 255) / 256), 1, 256, 1, 24
%else
    MUON_PRODUCT 64, 64, 80, 64, (%8 * %7 + (1 - %8) * %6), (%8 * %7 + (1 - %8) * %6), (%8 * %7 + (1 - %8) * %6), %4, %5
%endif
%if %8 = 1
    MUON_PRODUCT %1, 80, %2, %1, %6, %7, %7, %3, 0x3f800000
%else
    MUON_PRODUCT 80, %1, %2, %1, %6, %6, %7, %3, 0x3f800000
%endif
%endmacro

; M, N, polar_tall, variance_tall
%macro MUON_RUN_STEP 4
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    SET_PTR_ARG 16, 32
%ifdef MUON_FUSED_POINTWISE
    SET_PTR_ARG 24, 48
%ifdef MUON_STEP_GRAPH
    lea rax, [d_muon_step_schedule]
    mov [kernel_args + 56], rax
    mov rax, [d_muon_group_schedule]
%else
    mov eax, [muon_momentum_bits]
%endif
    PUSH_ARG 48, rax
    PUSH_ARG 40, %2
    PUSH_ARG 32, %1
    LAUNCH f_momentum_row, ((%1 + 3) / 4), 1, 128, 1, 24
%else
    mov eax, [muon_momentum_bits]
    PUSH_ARG 32, rax
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_momentum, ((%1 * %2 + 63) / 64), 1, 64, 1, 16
%endif

%ifdef MUON_POLAR_GRAPHS
    ; Normalization, the five polynomials and raw variance use only persistent
    ; scratch and shape constants. Momentum, second moments and schedule values
    ; remain outside this graph. Replay stays on the null stream.
%if %1 = GATE_DIM0 && %2 = GATE_DIM1
    lea rdi, [muon_polar_graphs + 0 * 8]
%elif %1 = %2
    lea rdi, [muon_polar_graphs + 1 * 8]
%elif %3 = 0
    lea rdi, [muon_polar_graphs + 2 * 8]
%else
    lea rdi, [muon_polar_graphs + 3 * 8]
%endif
    call cuda_graph_region_begin
    test eax, eax
    jz %%polar_done
%%polar_launches:
%endif
%ifndef MUON_FUSED_POINTWISE
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 48
    PUSH_ARG 24, %2
    PUSH_ARG 16, %1
    LAUNCH f_row_square, ((%1 + 3) / 4), 1, 128, 1, 16
%endif
    SET_PTR_ARG 0, 48
    SET_PTR_ARG 8, 56
    PUSH_ARG 24, %1
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 32, 1, 16
    SET_PTR_ARG 0, 32
    SET_PTR_ARG 8, 56
    SET_PTR_ARG 16, 32
    PUSH_ARG 24, (%1 * %2)
    LAUNCH f_normalize, ((%1 * %2 + 255) / 256), 1, 256, 1, 8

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
%elif %1 >= 128 && %2 >= 32
    LAUNCH f_variance_columns, ((%2 + 31) / 32), 1, 32, 8, 24
%else
    ; Each lane owns a column: accesses across lanes are contiguous.
    LAUNCH f_variance, ((%2 + 63) / 64), 1, 64, 1, 24
%endif
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 112
    PUSH_ARG 24, (%4 * %1 + (1 - %4) * %2)
    PUSH_ARG 16, 1
    LAUNCH f_reduce, 1, 1, 32, 1, 16
%ifdef MUON_POLAR_GRAPHS
    call cuda_graph_region_end
    test eax, eax
    jnz %%polar_launches             ; capture unsupported: execute once directly
%%polar_done:
%endif
    SET_PTR_ARG 0, 96
    SET_PTR_ARG 8, 24
    SET_PTR_ARG 16, 104
%ifdef MUON_STEP_GRAPH
    mov rax, [d_muon_group_schedule]
%else
    mov eax, [muon_beta2_bits]
%endif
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
%ifdef MUON_FUSED_POINTWISE
    SET_PTR_ARG 64, 0
    mov eax, [muon_weight_decay_bits]
    PUSH_ARG 80, rax
%ifdef MUON_STEP_GRAPH
    mov rax, [d_muon_group_schedule]
%else
    mov eax, [muon_lr_bits]
%endif
    PUSH_ARG 72, rax
%endif
    PUSH_ARG 56, (%4 * %2 + (1 - %4) * %1)
    PUSH_ARG 48, %4
    PUSH_ARG 40, %2
    PUSH_ARG 32, %1
%ifdef MUON_FUSED_POINTWISE
    LAUNCH f_apply_cautious, ((%1 * %2 + 255) / 256), 1, 256, 1, 48
%else
    LAUNCH f_apply_variance, ((%1 * %2 + 63) / 64), 1, 64, 1, 32
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 40
    mov eax, [muon_weight_decay_bits]
    PUSH_ARG 32, rax
    mov eax, [muon_lr_bits]
    PUSH_ARG 24, rax
    PUSH_ARG 16, (%1 * %2)
    LAUNCH f_cautious, ((%1 * %2 + 63) / 64), 1, 64, 1, 24
%endif
%endmacro
