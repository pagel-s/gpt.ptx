; test_ipc_allreduce.asm — de-risk CUDA IPC P2P for the DP all-reduce (device-to-device,
; NO host round-trip, NO NCCL). N processes (one per GPU): each allocs d_buf, fills it
; rank-uniquely, exports a 64-byte cuIpcGetMemHandle into a shared mmap; barrier; then
; opens its PEER's handle (cuIpcOpenMemHandle, LAZY_ENABLE_PEER_ACCESS) and cuMemcpyDtoD's
; the peer's d_buf into a local recv buffer -> verifies it holds the PEER's fill value.
; Proves the IPC handshake + the 64-byte by-value handle ABI + P2P DtoD read all work.
;
; argv: <rank> <world>. Shared file (launcher pre-truncates) at SHM_PATH. WORLD>=2.

%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_mem_alloc
extern cuda_memcpy_htod
extern cuda_memcpy_dtoh
extern cuda_memcpy_dtod
extern cuda_ipc_get_mem_handle
extern cuda_ipc_open_mem_handle
extern cuda_ipc_close_mem_handle
extern sys_open
extern sys_mmap
extern sys_print
extern print_uint
extern sys_exit

%define N_ELEMS   1024
%define BUF_BYTES (N_ELEMS * 4)
%define MAX_WORLD 8
%define BAR1_OFF  0
%define BAR2_OFF  8
%define HANDLES_OFF 128          ; 64-byte IPC handle per rank
%define TOTAL_BYTES (HANDLES_OFF + MAX_WORLD * 64)

section .rodata
    shm_path db "/dev/shm/ipc_allreduce_shm.bin", 0
    msg_pass db "IPC PASS rank ", 0
    msg_pass_len equ $ - msg_pass
    msg_fail db "IPC FAIL rank ", 0
    msg_fail_len equ $ - msg_fail
    msg_got  db " peer[0]=", 0
    msg_got_len equ $ - msg_got
    msg_exp  db " expected=", 0
    msg_exp_len equ $ - msg_exp
    msg_nl   db 10
    c_1000 dd 1000.0

section .bss
    align 8
    dev      resq 1
    ctx      resq 1
    d_buf    resq 1
    d_recv   resq 1
    shm_ptr  resq 1
    my_rank  resq 1
    world    resq 1
    peer     resq 1
    my_handle resb 64
    peer_ptr resq 1
    h_buf    resd N_ELEMS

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
    ; peer = (rank + 1) mod world
    mov rax, [my_rank]
    inc rax
    xor rdx, rdx
    div qword [world]
    mov [peer], rdx

    xor rdi, rdi
    call cuda_init
    lea rdi, [dev]
    mov rsi, [my_rank]           ; each rank uses device=rank (all P2P GPUs visible to all procs)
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

    ; h_buf[i] = (rank+1)*1000 + i
    mov rax, [my_rank]
    inc rax
    cvtsi2ss xmm1, rax
    mulss xmm1, [c_1000]
    xor rcx, rcx
.fill:
    cmp rcx, N_ELEMS
    jge .filled
    cvtsi2ss xmm0, ecx
    addss xmm0, xmm1
    movss [h_buf + rcx*4], xmm0
    inc rcx
    jmp .fill
.filled:
    mov rdi, [d_buf]
    lea rsi, [h_buf]
    mov rdx, BUF_BYTES
    call cuda_memcpy_htod

    ; export d_buf's IPC handle -> my_handle -> shm slot
    lea rdi, [my_handle]
    mov rsi, [d_buf]
    call cuda_ipc_get_mem_handle

    lea rdi, [shm_path]
    mov rsi, 2                   ; O_RDWR
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .fail
    mov r15, rax
    xor rdi, rdi
    mov rsi, TOTAL_BYTES
    mov rdx, 3                   ; PROT_READ|WRITE
    mov rcx, 1                   ; MAP_SHARED
    mov r8, r15
    xor r9, r9
    call sys_mmap
    cmp rax, -4096
    ja .fail
    mov [shm_ptr], rax
    ; copy my_handle (64B) -> shm[HANDLES_OFF + rank*64]
    mov rdi, rax
    add rdi, HANDLES_OFF
    mov rbx, [my_rank]
    shl rbx, 6                   ; *64
    add rdi, rbx
    lea rsi, [my_handle]
    xor rcx, rcx
.cph:
    mov rax, [rsi + rcx*8]
    mov [rdi + rcx*8], rax
    inc rcx
    cmp rcx, 8
    jl .cph

    ; BARRIER 1 (all handles published)
    mov rax, [shm_ptr]
    lock add qword [rax + BAR1_OFF], 1
.b1:
    mov rcx, [rax + BAR1_OFF]
    cmp rcx, [world]
    jl .b1w
    jmp .b1d
.b1w:
    pause
    jmp .b1
.b1d:

    ; open peer's handle -> peer_ptr (LAZY_ENABLE_PEER_ACCESS=1), DtoD copy peer d_buf -> d_recv
    lea rdi, [peer_ptr]
    mov rsi, [shm_ptr]
    add rsi, HANDLES_OFF
    mov rbx, [peer]
    shl rbx, 6
    add rsi, rbx                 ; &shm handle[peer]
    mov rdx, 1                   ; CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    call cuda_ipc_open_mem_handle
    mov rdi, [d_recv]
    mov rsi, [peer_ptr]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtod        ; d_recv <- peer d_buf (device-to-device, P2P)
    mov rdi, [peer_ptr]
    call cuda_ipc_close_mem_handle

    ; verify d_recv[0] == (peer+1)*1000
    lea rdi, [h_buf]
    mov rsi, [d_recv]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtoh
    mov rax, [peer]
    inc rax
    imul rax, 1000
    mov r14, rax                 ; expected
    movss xmm0, [h_buf]
    cvtss2si r13, xmm0
    ; BARRIER 2 (all done reading before teardown)
    mov rax, [shm_ptr]
    lock add qword [rax + BAR2_OFF], 1
.b2:
    mov rcx, [rax + BAR2_OFF]
    cmp rcx, [world]
    jl .b2w
    jmp .b2d
.b2w:
    pause
    jmp .b2
.b2d:
    cmp r13, r14
    jne .fail

    lea rdi, [msg_pass]
    mov rsi, msg_pass_len
    call sys_print
    mov rdi, [my_rank]
    call print_uint
    lea rdi, [msg_got]
    mov rsi, msg_got_len
    call sys_print
    mov rdi, r13
    call print_uint
    call nl
    xor rdi, rdi
    call sys_exit
.fail:
    lea rdi, [msg_fail]
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, [my_rank]
    call print_uint
    lea rdi, [msg_got]
    mov rsi, msg_got_len
    call sys_print
    mov rdi, r13
    call print_uint
    lea rdi, [msg_exp]
    mov rsi, msg_exp_len
    call sys_print
    mov rdi, r14
    call print_uint
    call nl
    mov rdi, 1
    call sys_exit
nl:
    lea rdi, [msg_nl]
    mov rsi, 1
    call sys_print
    ret
