; Measures the CUDA-graph launch-bound fix on this GPU AND proves replay correctness.
; (a) individual -- 200000 cuLaunchKernel calls (launch_noop) on a stream, one sync
; (b) graph      -- capture 1000 launches once, 200 cuGraphLaunch replays (200x1000)
; (c) correctness -- capture 1000 graph_probe_inc nodes (dst[0]+=1), replay 50 times,
;                    read back dst[0]; must be 1000*50 = 50000, proving each replay
;                    re-executed every captured node WITH its args (the device pointer).
%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_module_load_data
extern cuda_module_get_function
extern cuda_mem_alloc
extern cuda_mem_set_d8
extern cuda_memcpy_dtoh
extern cuda_launch_kernel
extern cuda_stream_create
extern cuda_stream_begin_capture
extern cuda_stream_end_capture
extern cuda_graph_instantiate
extern cuda_graph_launch
extern cuda_stream_synchronize
extern sys_exit
extern sys_clock_gettime
extern sys_print
extern print_uint

%define IND_ITERS     200000
%define GRAPH_NODES   1000
%define GRAPH_REPLAYS 200
%define INC_NODES     1000
%define INC_REPLAYS   50

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    noop_name db "launch_noop", 0
    inc_name db "graph_probe_inc", 0
    msg_hdr db "--- CUDA graph vs individual launches: launch_noop, 200000 kernels ---", 10
    msg_hdr_len equ $ - msg_hdr
    msg_ind db "individual_total_ns (200000 cuLaunchKernel): "
    msg_ind_len equ $ - msg_ind
    msg_graph db "graph_total_ns (200 replays x 1000 nodes):   "
    msg_graph_len equ $ - msg_graph
    msg_probe db "graph_replay_probe (expect 50000): "
    msg_probe_len equ $ - msg_probe

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    cu_func_inc resq 1
    cu_stream resq 1
    cu_graph resq 1
    cu_graph_exec resq 1
    cu_inc_graph resq 1
    cu_inc_exec resq 1
    cu_probe resq 1
    host_probe resq 1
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
    lea rdi, [cu_func_inc]
    mov rsi, [cu_module]
    lea rdx, [inc_name]
    call cuda_module_get_function

    lea rdi, [cu_stream]
    mov rsi, 1                   ; CU_STREAM_NON_BLOCKING
    call cuda_stream_create

    lea rdi, [msg_hdr]
    mov rsi, msg_hdr_len
    call sys_print

    ; --- (a) individual: IND_ITERS launches on the stream, one final sync ---
    mov rdi, [cu_stream]
    call cuda_stream_synchronize
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, IND_ITERS
.loop_ind:
    call launch_noop_on_stream
    dec rbx
    jnz .loop_ind
    mov rdi, [cu_stream]
    call cuda_stream_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    lea rdi, [msg_ind]
    mov rsi, msg_ind_len
    call print_elapsed

    ; --- capture GRAPH_NODES noop launches into a graph ---
    mov rdi, [cu_stream]
    xor rsi, rsi
    call cuda_stream_begin_capture
    mov rbx, GRAPH_NODES
.loop_cap:
    call launch_noop_on_stream
    dec rbx
    jnz .loop_cap
    mov rdi, [cu_stream]
    lea rsi, [cu_graph]
    call cuda_stream_end_capture
    lea rdi, [cu_graph_exec]
    mov rsi, [cu_graph]
    xor rdx, rdx
    call cuda_graph_instantiate
    mov rdi, [cu_graph_exec]
    mov rsi, [cu_stream]
    call cuda_graph_launch
    mov rdi, [cu_stream]
    call cuda_stream_synchronize

    ; --- (b) graph: GRAPH_REPLAYS replays, one final sync ---
    mov rdi, 1
    lea rsi, [ts0]
    call sys_clock_gettime
    mov rbx, GRAPH_REPLAYS
.loop_graph:
    mov rdi, [cu_graph_exec]
    mov rsi, [cu_stream]
    call cuda_graph_launch
    dec rbx
    jnz .loop_graph
    mov rdi, [cu_stream]
    call cuda_stream_synchronize
    mov rdi, 1
    lea rsi, [ts1]
    call sys_clock_gettime
    lea rdi, [msg_graph]
    mov rsi, msg_graph_len
    call print_elapsed

    ; --- (c) correctness: capture INC_NODES graph_probe_inc nodes, replay, verify ---
    lea rdi, [cu_probe]
    mov rsi, 4
    call cuda_mem_alloc
    mov rdi, [cu_probe]          ; dst
    xor rsi, rsi                 ; 0
    mov rdx, 4
    call cuda_mem_set_d8
    lea rax, [cu_probe]
    mov [kernel_args + 0 * 8], rax

    mov rdi, [cu_stream]
    xor rsi, rsi
    call cuda_stream_begin_capture
    mov rbx, INC_NODES
.loop_inc_cap:
    call launch_inc_on_stream
    dec rbx
    jnz .loop_inc_cap
    mov rdi, [cu_stream]
    lea rsi, [cu_inc_graph]
    call cuda_stream_end_capture
    lea rdi, [cu_inc_exec]
    mov rsi, [cu_inc_graph]
    xor rdx, rdx
    call cuda_graph_instantiate

    mov rbx, INC_REPLAYS
.loop_inc_replay:
    mov rdi, [cu_inc_exec]
    mov rsi, [cu_stream]
    call cuda_graph_launch
    dec rbx
    jnz .loop_inc_replay
    mov rdi, [cu_stream]
    call cuda_stream_synchronize

    lea rdi, [host_probe]
    mov rsi, [cu_probe]
    mov rdx, 4
    call cuda_memcpy_dtoh
    lea rdi, [msg_probe]
    mov rsi, msg_probe_len
    call sys_print
    movss xmm0, [host_probe]
    cvttss2si eax, xmm0
    mov rdi, rax
    call print_uint

    xor rdi, rdi
    call sys_exit

; launch_noop on [cu_stream], grid(1,1,1) block(1,1,1), no args
launch_noop_on_stream:
    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push qword [cu_stream]
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    ret

; graph_probe_inc(dst=kernel_args[0]) on [cu_stream], grid(1,1,1) block(1,1,1)
launch_inc_on_stream:
    mov rdi, [cu_func_inc]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 1
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push qword [cu_stream]
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    ret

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
