; test_ipc_bw.asm -- does cuMemcpyPeer engage P2P on an IPC-mapped peer pointer (the
; multi-PROCESS DP case)? cuMemcpyDtoD on IPC memory host-stages at 0.3GB/s; cuMemcpyPeer
; single-process hits 48GB/s (NVLink). This times BOTH on the SAME IPC-mapped pointer so we
; know whether the DP all-reduce fix is just swapping cuMemcpyDtoD -> cuMemcpyPeer.
; argv: <rank> <world>. Launcher pre-truncates SHM_PATH. Run 2 procs on the pair under test.

%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_mem_alloc
extern cuda_memcpy_dtod
extern cuda_memcpy_peer
extern cuda_ctx_synchronize
extern cuda_ipc_get_mem_handle
extern cuda_ipc_open_mem_handle
extern sys_open
extern sys_mmap
extern sys_clock_gettime
extern sys_print
extern print_uint
extern sys_exit

%define BUF_BYTES (256 * 1024 * 1024)     ; 256MB
%define ITERS 20                           ; 5120 MB per method
%define HANDLES_OFF 128
%define TOTAL_BYTES (HANDLES_OFF + 8 * 64)

section .rodata
    shm_path db "/dev/shm/ipc_bw_shm.bin", 0
    msg_dtod db "rank ", 0
    msg_dtod_len equ $ - msg_dtod
    msg_a db " DtoD_MBps=", 0
    msg_a_len equ $ - msg_a
    msg_b db " Peer_MBps=", 0
    msg_b_len equ $ - msg_b
    msg_nl db 10

section .bss
    align 16
    dev resq 1
    ctx resq 1
    d_buf resq 1
    d_recv resq 1
    shm_ptr resq 1
    my_rank resq 1
    world resq 1
    peer resq 1
    my_handle resb 64
    peer_ptr resq 1
    ts0 resq 2
    ts1 resq 2
    ns_dtod resq 1

section .text
global _start

atoi:
    xor rax, rax
    xor rcx, rcx
.n:
    mov cl, [rdi]
    test cl, cl
    je .d
    cmp cl, '0'
    jb .d
    cmp cl, '9'
    ja .d
    imul rax, rax, 10
    sub cl, '0'
    add rax, rcx
    inc rdi
    jmp .n
.d:
    ret

_start:
    mov rdi, [rsp + 16]
    call atoi
    mov [my_rank], rax
    mov rdi, [rsp + 24]
    call atoi
    mov [world], rax
    mov rax, [my_rank]
    inc rax
    xor rdx, rdx
    div qword [world]
    mov [peer], rdx

    xor rdi, rdi
    call cuda_init
    lea rdi, [dev]
    mov rsi, [my_rank]
    call cuda_device_get
    lea rdi, [ctx]
    xor rsi, rsi
    mov rdx, [dev]
    call cuda_ctx_create
    lea rdi, [d_buf]
    mov rsi, BUF_BYTES
    call cuda_mem_alloc
    lea rdi, [d_recv]
    mov rsi, BUF_BYTES
    call cuda_mem_alloc

    ; export d_buf handle -> shm[HANDLES_OFF + rank*64]
    lea rdi, [my_handle]
    mov rsi, [d_buf]
    call cuda_ipc_get_mem_handle
    lea rdi, [shm_path]
    mov rsi, 2
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .die
    mov r15, rax
    xor rdi, rdi
    mov rsi, TOTAL_BYTES
    mov rdx, 3
    mov rcx, 1
    mov r8, r15
    xor r9, r9
    call sys_mmap
    cmp rax, -4096
    ja .die
    mov [shm_ptr], rax
    mov rdi, rax
    add rdi, HANDLES_OFF
    mov rbx, [my_rank]
    shl rbx, 6
    add rdi, rbx
    lea rsi, [my_handle]
    xor rcx, rcx
.cph:
    mov rax, [rsi + rcx*8]
    mov [rdi + rcx*8], rax
    inc rcx
    cmp rcx, 8
    jl .cph
    ; barrier 1
    mov rax, [shm_ptr]
    lock add qword [rax], 1
.b1:
    mov rcx, [rax]
    cmp rcx, [world]
    jl .b1w
    jmp .b1d
.b1w:
    pause
    jmp .b1
.b1d:
    ; open peer handle -> peer_ptr
    lea rdi, [peer_ptr]
    mov rsi, [shm_ptr]
    add rsi, HANDLES_OFF
    mov rbx, [peer]
    shl rbx, 6
    add rsi, rbx
    mov rdx, 1                     ; LAZY_ENABLE_PEER_ACCESS
    call cuda_ipc_open_mem_handle

    ; --- method A: cuMemcpyDtoD (current DP path) ---
    mov rdi, [d_recv]
    mov rsi, [peer_ptr]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtod          ; warm
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    xor r14, r14
.la:
    mov rdi, [d_recv]
    mov rsi, [peer_ptr]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtod
    inc r14
    cmp r14, ITERS
    jl .la
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, rax, 1000000000
    mov rbx, [ts1 + 8]
    sub rbx, [ts0 + 8]
    add rax, rbx
    mov [ns_dtod], rax

    ; --- method B: cuMemcpyPeer on the SAME ipc pointer (dst/src ctx = my ctx) ---
    mov rdi, [d_recv]
    mov rsi, [ctx]
    mov rdx, [peer_ptr]
    mov rcx, [ctx]
    mov r8, BUF_BYTES
    call cuda_memcpy_peer          ; warm
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    xor r14, r14
.lb:
    mov rdi, [d_recv]
    mov rsi, [ctx]
    mov rdx, [peer_ptr]
    mov rcx, [ctx]
    mov r8, BUF_BYTES
    call cuda_memcpy_peer
    inc r14
    cmp r14, ITERS
    jl .lb
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, rax, 1000000000
    mov rbx, [ts1 + 8]
    sub rbx, [ts0 + 8]
    add rax, rbx
    mov r13, rax                   ; ns_peer

    ; print: rank <r> DtoD_MBps=<> Peer_MBps=<>   (MBps = ITERS*256*1e9 / ns = 5120e9/ns)
    lea rdi, [msg_dtod]
    mov rsi, msg_dtod_len
    call sys_print
    mov rdi, [my_rank]
    call print_uint
    lea rdi, [msg_a]
    mov rsi, msg_a_len
    call sys_print
    mov rax, 5120
    imul rax, rax, 1000000000
    xor rdx, rdx
    div qword [ns_dtod]
    mov rdi, rax
    call print_uint
    lea rdi, [msg_b]
    mov rsi, msg_b_len
    call sys_print
    mov rax, 5120
    imul rax, rax, 1000000000
    xor rdx, rdx
    div r13
    mov rdi, rax
    call print_uint
    lea rdi, [msg_nl]
    mov rsi, 1
    call sys_print
    xor rdi, rdi
    call sys_exit
.die:
    mov rdi, 1
    call sys_exit
