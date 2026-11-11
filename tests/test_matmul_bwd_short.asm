%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; Short-context backward tiles must reproduce the scalar
; matmul_transb_backward_a / _b bit-for-bit. The compare is a device-to-host
; memcmp inside this test, not a tolerance check: these kernels feed the LM-head
; weight gradient, which the seq512 byte-identity gate hashes.
;
; Correctness dims sit off the 16/32 tile boundaries with short staging and
; reduction tails. BM/BK/BN override the subsequent benchmark shape.

%ifndef MM
%define MM 37
%endif
%ifndef KK
%define KK 45
%endif
%ifndef NN
%define NN 70
%endif
%define DC_BYTES (MM * NN * 4)
%define B_BYTES  (NN * KK * 4)
%define A_BYTES  (MM * KK * 4)
%define DA_BYTES (MM * KK * 4)
%define DB_BYTES (NN * KK * 4)
%define OUT_BYTES DB_BYTES

%ifndef BM
%define BM 128
%endif
%ifndef BK
%define BK 512
%endif
%ifndef BN
%define BN 512
%endif
%ifndef TILE
%define TILE 32
%endif
%if TILE == 16
%define TILE_NAME "16"
%elif TILE == 64
%define TILE_NAME "64"
%else
%define TILE_NAME "32"
%endif
%define BDC_BYTES (BM * BN * 4)
%define BB_BYTES  (BN * BK * 4)
%define BA_BYTES  (BM * BK * 4)
%define BOUT_BYTES (BN * BK * 4)
%define ITERS 100

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    naive_a_name db "matmul_transb_backward_a", 0
    tiled_a_name db "matmul_transb_backward_a_tile", TILE_NAME, 0
    naive_b_name db "matmul_transb_backward_b", 0
    tiled_b_name db "matmul_transb_backward_b_tile", TILE_NAME, 0
    dc_in incbin "tests/golden/mtbbwd_dC.bin"
    b_in  incbin "tests/golden/mtbbwd_B.bin"
    a_in  incbin "tests/golden/mtbbwd_A.bin"
    msg_a_ok db "backward_a tile", TILE_NAME, ": bit-identical", 10
    msg_a_ok_len equ $ - msg_a_ok
    msg_b_ok db "backward_b tile", TILE_NAME, ": bit-identical", 10
    msg_b_ok_len equ $ - msg_b_ok
    msg_mismatch db "MISMATCH at dword index "
    msg_mismatch_len equ $ - msg_mismatch
    msg_naive_a db "backward_a scalar ns: "
    msg_naive_a_len equ $ - msg_naive_a
    msg_tiled_a db "backward_a tile", TILE_NAME, " ns: "
    msg_tiled_a_len equ $ - msg_tiled_a
    msg_naive_b db "backward_b scalar ns: "
    msg_naive_b_len equ $ - msg_naive_b
    msg_tiled_b db "backward_b tile", TILE_NAME, " ns: "
    msg_tiled_b_len equ $ - msg_tiled_b

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    ts0 resq 2
    ts1 resq 2
    d_dc resq 1
    d_b resq 1
    d_a resq 1
    d_out resq 1
    p_m resd 1
    p_k resd 1
    p_n resd 1
    h_ref resb OUT_BYTES
    h_out resb OUT_BYTES

section .text
global _start

%macro BIND 1
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [%1]
    call cuda_module_get_function
%endmacro

%macro LAUNCH 2
    mov rdi, [cu_func]
    mov rsi, %1
    mov rdx, %2
    mov rcx, 1
    mov r8, 16
    mov r9, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endmacro

; FETCH dest, bytes
%macro FETCH 2
    lea rdi, [%1]
    mov rsi, [d_out]
    mov rdx, %2
    call cuda_memcpy_dtoh
%endmacro

%macro ALLOC_ZERO 2
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
    mov rdi, [%1]
    xor rsi, rsi
    mov rdx, %2
    call cuda_mem_set_d8
%endmacro

%macro UPLOAD 3
    lea rdi, [%1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [%1]
    lea rsi, [%2]
    mov rdx, %3
    call cuda_memcpy_htod
%endmacro

%macro BIND_ARGS 3
    lea rax, [%1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [%2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [%3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_n]
    mov [kernel_args + 5 * 8], rax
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

    ; ---- correctness
    UPLOAD d_dc, dc_in, DC_BYTES
    UPLOAD d_b, b_in, B_BYTES
    UPLOAD d_a, a_in, A_BYTES
    lea rdi, [d_out]
    mov rsi, OUT_BYTES
    call cuda_mem_alloc

    mov dword [p_m], MM
    mov dword [p_k], KK
    mov dword [p_n], NN

    ; dA = dC @ B ; grid x over K, grid y over M
    BIND_ARGS d_dc, d_b, d_out
    BIND naive_a_name
    LAUNCH (KK + 15) / 16, (MM + 15) / 16
    FETCH h_ref, DA_BYTES
    BIND tiled_a_name
    LAUNCH (KK + TILE - 1) / TILE, (MM + TILE - 1) / TILE
    FETCH h_out, DA_BYTES
    mov rcx, DA_BYTES / 4
    call compare
    lea rdi, [msg_a_ok]
    mov rsi, msg_a_ok_len
    call sys_print

    ; dB = dC^T @ A ; grid x over K, grid y over N
    BIND_ARGS d_a, d_dc, d_out
    BIND naive_b_name
    LAUNCH (KK + 15) / 16, (NN + 15) / 16
    FETCH h_ref, DB_BYTES
    BIND tiled_b_name
    LAUNCH (KK + TILE - 1) / TILE, (NN + TILE - 1) / TILE
    FETCH h_out, DB_BYTES
    mov rcx, DB_BYTES / 4
    call compare
    lea rdi, [msg_b_ok]
    mov rsi, msg_b_ok_len
    call sys_print

    mov rdi, [d_dc]
    call cuda_mem_free
    mov rdi, [d_b]
    call cuda_mem_free
    mov rdi, [d_a]
    call cuda_mem_free
    mov rdi, [d_out]
    call cuda_mem_free

    ; ---- benchmark at an LM-head shape
    ALLOC_ZERO d_dc, BDC_BYTES
    ALLOC_ZERO d_b, BB_BYTES
    ALLOC_ZERO d_a, BA_BYTES
    ALLOC_ZERO d_out, BOUT_BYTES
    mov dword [p_m], BM
    mov dword [p_k], BK
    mov dword [p_n], BN

    BIND_ARGS d_dc, d_b, d_out
    BIND naive_a_name
    mov r14, (BK + 15) / 16
    mov r15, (BM + 15) / 16
    call bench_kernel
    lea rdi, [msg_naive_a]
    mov rsi, msg_naive_a_len
    call print_elapsed
    BIND tiled_a_name
    mov r14, (BK + TILE - 1) / TILE
    mov r15, (BM + TILE - 1) / TILE
    call bench_kernel
    lea rdi, [msg_tiled_a]
    mov rsi, msg_tiled_a_len
    call print_elapsed

    BIND_ARGS d_a, d_dc, d_out
    BIND naive_b_name
    mov r14, (BK + 15) / 16
    mov r15, (BN + 15) / 16
    call bench_kernel
    lea rdi, [msg_naive_b]
    mov rsi, msg_naive_b_len
    call print_elapsed
    BIND tiled_b_name
    mov r14, (BK + TILE - 1) / TILE
    mov r15, (BN + TILE - 1) / TILE
    call bench_kernel
    lea rdi, [msg_tiled_b]
    mov rsi, msg_tiled_b_len
    call print_elapsed

    xor rdi, rdi
    call sys_exit

; compare: rcx = dword count; h_ref vs h_out
compare:
    xor rdx, rdx
.loop:
    cmp rdx, rcx
    jae .ok
    mov eax, [h_ref + rdx * 4]
    cmp eax, [h_out + rdx * 4]
    jne .bad
    inc rdx
    jmp .loop
.ok:
    ret
.bad:
    push rdx
    lea rdi, [msg_mismatch]
    mov rsi, msg_mismatch_len
    call sys_print
    pop rdi
    call print_uint
    mov rdi, 1
    call sys_exit

; bench_kernel: r14 = grid.x, r15 = grid.y
bench_kernel:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, 16
    mov r9, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov r13, ITERS
.loop:
    mov rdi, [cu_func]
    mov rsi, r14
    mov rdx, r15
    mov rcx, 1
    mov r8, 16
    mov r9, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    dec r13
    jnz .loop
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ret

; print_elapsed: rdi = label, rsi = label length
print_elapsed:
    call sys_print
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, 1000000000
    mov rdx, [ts1 + 8]
    sub rdx, [ts0 + 8]
    add rax, rdx
    xor rdx, rdx
    mov rcx, ITERS
    div rcx
    mov rdi, rax
    call print_uint
    ret
