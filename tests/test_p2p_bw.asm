; test_p2p_bw.asm -- decisive P2P bandwidth probe: single process, two device contexts,
; explicit cuCtxEnablePeerAccess + cuMemcpyPeer (the STANDARD fast path). Times 20x 512MB
; device-0 -> device-1 copies. If this is fast (~10s of GB/s) but the DP IPC+cuMemcpyDtoD
; path is 0.3GB/s, the fix is the copy API; if this is ALSO 0.3GB/s, P2P is walled here
; (IOMMU/ACS) and the all-reduce must instead cut bytes (bf16) / overlap.
; Run with CUDA_VISIBLE_DEVICES=<a>,<b> (device 0,1 = the two GPUs under test).

%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_ctx_set_current
extern cuda_device_can_access_peer
extern cuda_ctx_enable_peer_access
extern cuda_mem_alloc
extern cuda_memcpy_peer
extern cuda_ctx_synchronize
extern sys_clock_gettime
extern sys_print
extern print_uint
extern sys_exit

%define BUF_BYTES (512 * 1024 * 1024)     ; 512MB
%define ITERS 20                          ; total moved = 10240 MB

section .rodata
    msg_can  db "canAccessPeer(dev0,dev1)=", 0
    msg_can_len equ $ - msg_can
    msg_ms   db " total_ms=", 0
    msg_ms_len equ $ - msg_ms
    msg_mbps db " MB_per_s=", 0
    msg_mbps_len equ $ - msg_mbps
    msg_nl   db 10

section .bss
    align 16
    dev0 resq 1
    dev1 resq 1
    ctx0 resq 1
    ctx1 resq 1
    buf0 resq 1
    buf1 resq 1
    can  resd 1
    ts0  resq 2
    ts1  resq 2

section .text
global _start
_start:
    xor rdi, rdi
    call cuda_init
    lea rdi, [dev0]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [dev1]
    mov rsi, 1
    call cuda_device_get
    lea rdi, [ctx0]
    xor rsi, rsi
    mov rdx, [dev0]
    call cuda_ctx_create
    lea rdi, [ctx1]
    xor rsi, rsi
    mov rdx, [dev1]
    call cuda_ctx_create
    ; canAccessPeer(dev0, dev1)
    lea rdi, [can]
    mov rsi, [dev0]
    mov rdx, [dev1]
    call cuda_device_can_access_peer
    ; enable both directions
    mov rdi, [ctx1]
    call cuda_ctx_set_current
    mov rdi, [ctx0]
    xor rsi, rsi
    call cuda_ctx_enable_peer_access
    mov rdi, [ctx0]
    call cuda_ctx_set_current
    mov rdi, [ctx1]
    xor rsi, rsi
    call cuda_ctx_enable_peer_access
    ; buf0 on ctx0
    mov rdi, [ctx0]
    call cuda_ctx_set_current
    lea rdi, [buf0]
    mov rsi, BUF_BYTES
    call cuda_mem_alloc
    ; buf1 on ctx1
    mov rdi, [ctx1]
    call cuda_ctx_set_current
    lea rdi, [buf1]
    mov rsi, BUF_BYTES
    call cuda_mem_alloc
    ; warm-up copy (materialise lazy peer mapping)
    mov rdi, [buf1]
    mov rsi, [ctx1]
    mov rdx, [buf0]
    mov rcx, [ctx0]
    mov r8, BUF_BYTES
    call cuda_memcpy_peer
    ; timed loop
    mov rdi, 1                 ; CLOCK_MONOTONIC
    lea rsi, [ts0]
    call sys_clock_gettime
    xor r15, r15
.loop:
    mov rdi, [buf1]
    mov rsi, [ctx1]
    mov rdx, [buf0]
    mov rcx, [ctx0]
    mov r8, BUF_BYTES
    call cuda_memcpy_peer
    inc r15
    cmp r15, ITERS
    jl .loop
    ; force completion of all queued peer copies before stopping the clock
    mov rdi, [ctx0]
    call cuda_ctx_set_current
    call cuda_ctx_synchronize
    mov rdi, [ctx1]
    call cuda_ctx_set_current
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    ; total_ns = (sec1-sec0)*1e9 + (nsec1-nsec0)
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, rax, 1000000000
    mov rbx, [ts1 + 8]
    sub rbx, [ts0 + 8]
    add rax, rbx
    mov r14, rax              ; r14 = total_ns
    ; print canAccessPeer
    lea rdi, [msg_can]
    mov rsi, msg_can_len
    call sys_print
    mov edi, [can]
    call print_uint
    ; total_ms = total_ns / 1e6
    lea rdi, [msg_ms]
    mov rsi, msg_ms_len
    call sys_print
    mov rax, r14
    xor rdx, rdx
    mov rbx, 1000000
    div rbx
    mov rdi, rax
    call print_uint
    ; MB/s = ITERS*512 MB / (total_ns/1e9) = 10240*1e9 / total_ns
    lea rdi, [msg_mbps]
    mov rsi, msg_mbps_len
    call sys_print
    mov rax, 10240
    imul rax, rax, 1000000000
    xor rdx, rdx
    div r14
    mov rdi, rax
    call print_uint
    lea rdi, [msg_nl]
    mov rsi, 1
    call sys_print
    xor rdi, rdi
    call sys_exit
