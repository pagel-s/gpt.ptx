%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_clock_gettime
extern print_uint

; matmul_transb_small_f32 and matmul_transb_tiled128 must reproduce matmul_transb bit-for-bit, exactly as
; matmul_transb_small_f32 does. Compared here by device-to-host memcmp against the
; naive kernel, then all three are timed at a d24 layer shape.
;
; Correctness dims sit off the 16/64/128 tile boundaries so the staging tails and
; the bounded k tail are exercised.

%define MM 37
%define KK 70
%define NN 45
%define A_BYTES (MM * KK * 4)
%define B_BYTES (NN * KK * 4)
%define C_BYTES (MM * NN * 4)

%ifndef BM
%define BM 128
%endif
%ifndef BK
%define BK 512
%endif
%ifndef BN
%define BN 512
%endif
%define BA_BYTES (BM * BK * 4)
%define BB_BYTES (BN * BK * 4)
%define BC_BYTES (BM * BN * 4)
%define ITERS 200

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    naive_name db "matmul_transb", 0
    small16_name db "matmul_transb_small16_f32", 0
    small_name db "matmul_transb_small_f32", 0
    t128_name db "matmul_transb_tiled128", 0
    a_in incbin "tests/golden/mtb64_A.bin"
    b_in incbin "tests/golden/mtb64_B.bin"
    msg_small_ok db "matmul_transb_small_f32:  bit-identical", 10
    msg_small_ok_len equ $ - msg_small_ok
    msg_t128_ok db "matmul_transb_tiled128: bit-identical", 10
    msg_t128_ok_len equ $ - msg_t128_ok
    msg_mismatch db "MISMATCH at dword index "
    msg_mismatch_len equ $ - msg_mismatch
    msg_naive db "matmul_transb          selected MxKxN ns: "
    msg_naive_len equ $ - msg_naive
    msg_small db "matmul_transb_small_f32  selected MxKxN ns: "
    msg_small_len equ $ - msg_small
    msg_t128 db "matmul_transb_tiled128 selected MxKxN ns: "
    msg_t128_len equ $ - msg_t128

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    block_y resq 1
    kernel_args resq 16
    ts0 resq 2
    ts1 resq 2
    d_a resq 1
    d_b resq 1
    d_c resq 1
    p_m resd 1
    p_k resd 1
    p_n resd 1
    h_ref resb C_BYTES
    h_out resb C_BYTES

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
    mov r9, [block_y]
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

%macro FETCH 1
    lea rdi, [%1]
    mov rsi, [d_c]
    mov rdx, C_BYTES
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

    UPLOAD d_a, a_in, A_BYTES
    UPLOAD d_b, b_in, B_BYTES
    lea rdi, [d_c]
    mov rsi, C_BYTES
    call cuda_mem_alloc

    mov dword [p_m], MM
    mov dword [p_k], 64
    mov dword [p_n], NN
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [p_m]
    mov [kernel_args + 3 * 8], rax
    lea rax, [p_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [p_n]
    mov [kernel_args + 5 * 8], rax

validate_shape:
    mov qword [block_y], 16
    BIND naive_name
    LAUNCH (NN + 15) / 16, (MM + 15) / 16
    FETCH h_ref

    mov qword [block_y], 8
    BIND small_name
    LAUNCH (NN + 31) / 32, (MM + 31) / 32
    FETCH h_out
    mov rcx, C_BYTES / 4
    call compare
    lea rdi, [msg_small_ok]
    mov rsi, msg_small_ok_len
    call sys_print

    mov qword [block_y], 8
    BIND small16_name
    LAUNCH (NN + 31) / 32, (MM + 15) / 16
    FETCH h_out
    mov rcx, C_BYTES / 4
    call compare

    mov qword [block_y], 16
    BIND t128_name
    LAUNCH (NN + 127) / 128, (MM + 127) / 128
    FETCH h_out
    mov rcx, C_BYTES / 4
    call compare
    lea rdi, [msg_t128_ok]
    mov rsi, msg_t128_ok_len
    call sys_print

    cmp dword [p_k], KK
    je .validated
    mov dword [p_k], KK
    jmp validate_shape
.validated:
    mov rdi, [d_a]
    call cuda_mem_free
    mov rdi, [d_b]
    call cuda_mem_free
    mov rdi, [d_c]
    call cuda_mem_free

    ; ---- benchmark
    ALLOC_ZERO d_a, BA_BYTES
    ALLOC_ZERO d_b, BB_BYTES
    ALLOC_ZERO d_c, BC_BYTES
    mov dword [p_m], BM
    mov dword [p_k], BK
    mov dword [p_n], BN
    lea rax, [d_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_c]
    mov [kernel_args + 2 * 8], rax

    mov qword [block_y], 16
    BIND naive_name
    mov r14, (BN + 15) / 16
    mov r15, (BM + 31) / 32
    call bench_kernel
    lea rdi, [msg_naive]
    mov rsi, msg_naive_len
    call print_elapsed

    mov qword [block_y], 8
    BIND small_name
    mov r14, (BN + 31) / 32
    mov r15, (BM + 15) / 16
    call bench_kernel
    lea rdi, [msg_small]
    mov rsi, msg_small_len
    call print_elapsed

    mov qword [block_y], 16
    BIND t128_name
    mov r14, (BN + 127) / 128
    mov r15, (BM + 127) / 128
    call bench_kernel
    lea rdi, [msg_t128]
    mov rsi, msg_t128_len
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
    mov r9, [block_y]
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
    mov r9, [block_y]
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
