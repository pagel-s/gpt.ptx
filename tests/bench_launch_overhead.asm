; Measures per-launch HOST overhead on this GPU/driver, to quantify the launch-bound
; problem locally (WSL2 nsys is unreliable). Launches a zero-work kernel (launch_noop)
; N times two ways:
;   (a) batched  -- N launches, ONE final cuCtxSynchronize (launches pipeline)
;   (b) synced   -- N launches, a cuCtxSynchronize after EACH (host<->GPU round trip)
; per-launch = elapsed / N. The batched number is the floor cost of issuing a launch;
; the (synced - batched) gap is the tax our runtime pays wherever it syncs per launch.
; Multiply the batched per-launch by the real step's launch count to estimate the
; host overhead the launch-reduction work removes.
%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_module_load_data
extern cuda_module_get_function
extern cuda_launch_kernel
extern cuda_ctx_synchronize
extern sys_exit
extern sys_clock_gettime
extern sys_print
extern print_uint

%define ITERS 200000

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    noop_name db "launch_noop", 0
    msg_hdr db "--- launch overhead: launch_noop grid(1,1,1) block(1,1,1), N=200000 ---", 10
    msg_hdr_len equ $ - msg_hdr
    msg_batched db "batched_total_ns (one final sync):  "
    msg_batched_len equ $ - msg_batched
    msg_synced db "synced_total_ns  (sync after each): "
    msg_synced_len equ $ - msg_synced

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 4
    ts0 resq 2
    ts1 resq 2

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
    lea rdx, [noop_name]
    call cuda_module_get_function

    lea rdi, [msg_hdr]
    mov rsi, msg_hdr_len
    call sys_print

    ; --- (a) batched: N launches, one final sync ---
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.loop_batched:
    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    dec rbx
    jnz .loop_batched
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    lea rdi, [msg_batched]
    mov rsi, msg_batched_len
    call print_elapsed

    ; --- (b) synced: N launches, sync after each ---
    call cuda_ctx_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, ITERS
.loop_synced:
    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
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
    dec rbx
    jnz .loop_synced
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    lea rdi, [msg_synced]
    mov rsi, msg_synced_len
    call print_elapsed

    xor rdi, rdi
    call sys_exit

; prints [rdi label / rsi len] then elapsed ns (ts1 - ts0); print_uint appends newline
print_elapsed:
    call sys_print
    mov rax, [ts1]
    sub rax, [ts0]
    imul rax, 1000000000
    mov rcx, [ts1 + 8]
    sub rcx, [ts0 + 8]
    add rax, rcx
    mov rdi, rax
    call print_uint
    ret
