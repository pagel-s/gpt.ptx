%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close

; Standalone tensor-core (wmma) bf16 matmul check: C[M,N] = A[M,K] @ B[N,K]^T.
; M=32 K=64 N=48 (multiples of the 16x16x16 wmma tile). Grid = (N/16, M/16)
; warps, block = (32,1,1). A/B are packed bf16 (uint16), C is fp32.

%define MMA_M 32
%define MMA_K 64
%define MMA_N 48
%define A_BYTES (MMA_M * MMA_K * 2)
%define B_BYTES (MMA_N * MMA_K * 2)
%define C_BYTES (MMA_M * MMA_N * 4)
%define DC_BYTES (MMA_M * MMA_N * 2)
%define DA_BYTES (MMA_M * MMA_K * 4)
%define DB_BYTES (MMA_N * MMA_K * 4)

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    mma_name db "matmul_transb_mma", 0
    strip_name db "matmul_transb_mma_strip", 0
    bwd_a_name db "matmul_transb_mma_backward_a", 0
    bwd_b_name db "matmul_transb_mma_backward_b", 0
    bwd_a_tiled_name db "matmul_transb_mma_backward_a_tiled", 0
    bwd_b_tiled_name db "matmul_transb_mma_backward_b_tiled", 0
    a_in incbin "tests/golden/mma_A_bf16.bin"
    b_in incbin "tests/golden/mma_B_bf16.bin"
    dc_in incbin "tests/golden/mma_dC_bf16.bin"
    out_file db "tests/golden/mma_gpu.bin", 0
    strip_out_file db "tests/golden/mma_strip_gpu.bin", 0
    bwd_a_out_file db "tests/golden/mma_bwd_a_gpu.bin", 0
    bwd_b_out_file db "tests/golden/mma_bwd_b_gpu.bin", 0
    bwd_a_tiled_out_file db "tests/golden/mma_bwd_a_tiled_gpu.bin", 0
    bwd_b_tiled_out_file db "tests/golden/mma_bwd_b_tiled_gpu.bin", 0
    tiled_name db "matmul_transb_mma_tiled", 0
    tiled_out_file db "tests/golden/mma_tiled_gpu.bin", 0

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    fd resq 1
    d_a resq 1
    d_b resq 1
    d_c resq 1
    dim_m resd 1
    dim_k resd 1
    dim_n resd 1
    d_dc resq 1
    d_da resq 1
    d_db resq 1
    h_out resb C_BYTES
    h_bwd resb DB_BYTES

section .text
global _start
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
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [mma_name]
    call cuda_module_get_function

    lea rdi, [d_a]
    mov rsi, A_BYTES
    call cuda_mem_alloc
    mov rdi, [d_a]
    lea rsi, [a_in]
    mov rdx, A_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_b]
    mov rsi, B_BYTES
    call cuda_mem_alloc
    mov rdi, [d_b]
    lea rsi, [b_in]
    mov rdx, B_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_c]
    mov rsi, C_BYTES
    call cuda_mem_alloc

    mov dword [dim_m], MMA_M
    mov dword [dim_k], MMA_K
    mov dword [dim_n], MMA_N
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 5 * 8], rax

    mov rdi, [cu_func]
    mov rsi, (MMA_N + 15) / 16      ; grid.x = N tiles
    mov rdx, (MMA_M + 15) / 16      ; grid.y = M tiles
    mov rcx, 1
    mov r8, 32                      ; block.x = one warp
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

    lea rdi, [h_out]
    mov rsi, [d_c]
    mov rdx, C_BYTES
    call cuda_memcpy_dtoh
    mov rdi, out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, C_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- smem-tiled kernel: same inputs + args, 64x64 block tiles ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [tiled_name]
    call cuda_module_get_function
    mov rdi, [cu_func]
    mov rsi, (MMA_N + 63) / 64      ; grid.x = 64-col tiles
    mov rdx, (MMA_M + 63) / 64      ; grid.y = 64-row tiles
    mov rcx, 1
    mov r8, 128                     ; block.x = 4 warps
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
    lea rdi, [h_out]
    mov rsi, [d_c]
    mov rdx, C_BYTES
    call cuda_memcpy_dtoh
    mov rdi, tiled_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, C_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- strip kernel: same inputs, 16x64 output tiles, verify separately ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [strip_name]
    call cuda_module_get_function
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func]
    mov rsi, (MMA_N + 63) / 64       ; grid.x = N/64 (4 col-tiles per warp)
    mov rdx, (MMA_M + 15) / 16       ; grid.y = M tiles
    mov rcx, 1
    mov r8, 32                       ; one warp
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
    lea rdi, [h_out]
    mov rsi, [d_c]
    mov rdx, C_BYTES
    call cuda_memcpy_dtoh
    mov rdi, strip_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_out]
    mov rdx, C_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- backward_a: dA[M,K] = dC[M,N] @ B[N,K] (params dC,B,dA,M,N,K) ---
    lea rdi, [d_dc]
    mov rsi, DC_BYTES
    call cuda_mem_alloc
    mov rdi, [d_dc]
    lea rsi, [dc_in]
    mov rdx, DC_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_da]
    mov rsi, DA_BYTES
    call cuda_mem_alloc
    lea rdi, [d_db]
    mov rsi, DB_BYTES
    call cuda_mem_alloc
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bwd_a_name]
    call cuda_module_get_function
    lea rax, [d_dc]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_da]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func]
    mov rsi, (MMA_K + 15) / 16       ; grid.x = K tiles
    mov rdx, (MMA_M + 15) / 16       ; grid.y = M tiles
    mov rcx, 1
    mov r8, 32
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
    lea rdi, [h_bwd]
    mov rsi, [d_da]
    mov rdx, DA_BYTES
    call cuda_memcpy_dtoh
    mov rdi, bwd_a_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_bwd]
    mov rdx, DA_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- backward_a tiled: same contract, 64x64 output tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bwd_a_tiled_name]
    call cuda_module_get_function
    mov rdi, [cu_func]
    mov rsi, (MMA_K + 63) / 64       ; grid.x = K/64
    mov rdx, (MMA_M + 63) / 64       ; grid.y = M/64
    mov rcx, 1
    mov r8, 128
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
    lea rdi, [h_bwd]
    mov rsi, [d_da]
    mov rdx, DA_BYTES
    call cuda_memcpy_dtoh
    mov rdi, bwd_a_tiled_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_bwd]
    mov rdx, DA_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- backward_b: dB[N,K] = dC^T[N,M] @ A[M,K] (params A,dC,dB,M,N,K) ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bwd_b_name]
    call cuda_module_get_function
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_dc]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_db]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dim_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dim_n]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dim_k]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func]
    mov rsi, (MMA_K + 15) / 16       ; grid.x = K tiles
    mov rdx, (MMA_N + 15) / 16       ; grid.y = N tiles
    mov rcx, 1
    mov r8, 32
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
    lea rdi, [h_bwd]
    mov rsi, [d_db]
    mov rdx, DB_BYTES
    call cuda_memcpy_dtoh
    mov rdi, bwd_b_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_bwd]
    mov rdx, DB_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    ; --- backward_b tiled: same contract, 64x64 output tile ---
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [bwd_b_tiled_name]
    call cuda_module_get_function
    mov rdi, [cu_func]
    mov rsi, (MMA_K + 63) / 64       ; grid.x = K/64
    mov rdx, (MMA_N + 63) / 64       ; grid.y = N/64
    mov rcx, 1
    mov r8, 128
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
    lea rdi, [h_bwd]
    mov rsi, [d_db]
    mov rdx, DB_BYTES
    call cuda_memcpy_dtoh
    mov rdi, bwd_b_tiled_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [h_bwd]
    mov rdx, DB_BYTES
    call sys_write
    mov rdi, [fd]
    call sys_close

    mov rdi, 0
    call sys_exit
