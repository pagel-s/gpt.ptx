; Measures the CUDA-graph launch-bound fix on this GPU: executing the SAME number of
; kernels (launch_noop) two ways --
;   (a) individual -- 200000 cuLaunchKernel calls on a stream, one final sync
;   (b) graph      -- capture 1000 launches into a graph once, then 200 cuGraphLaunch
;                     replays (200 x 1000 = 200000 kernel executions, 200 host calls)
; Graph replay skips the per-launch host issue AND (in the real runtime) the per-launch
; arg setup, replaying the whole recorded sequence from one call. The (a)/(b) ratio is
; the ceiling of what stream-capture buys against launch-bound, measured locally.
%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_module_load_data
extern cuda_module_get_function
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

%define IND_ITERS   200000
%define GRAPH_NODES 1000
%define GRAPH_REPLAYS 200

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    noop_name db "launch_noop", 0
    msg_hdr db "--- CUDA graph vs individual launches: launch_noop, 200000 kernels ---", 10
    msg_hdr_len equ $ - msg_hdr
    msg_ind db "individual_total_ns (200000 cuLaunchKernel): "
    msg_ind_len equ $ - msg_ind
    msg_graph db "graph_total_ns (200 replays x 1000 nodes):   "
    msg_graph_len equ $ - msg_graph

section .bss
    cu_device resq 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    cu_stream resq 1
    cu_graph resq 1
    cu_graph_exec resq 1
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

    ; non-blocking stream (flags=1) so capture doesn't touch the null stream
    lea rdi, [cu_stream]
    mov rsi, 1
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

    ; --- capture GRAPH_NODES launches into a graph ---
    mov rdi, [cu_stream]
    xor rsi, rsi                 ; CU_STREAM_CAPTURE_MODE_GLOBAL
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
    xor rdx, rdx                 ; flags = 0
    call cuda_graph_instantiate

    ; warmup replay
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
    push 0                       ; extra (arg 11)
    lea rax, [kernel_args]
    push rax                     ; kernelParams (arg 10)
    push qword [cu_stream]       ; hStream (arg 9)
    push 0                       ; sharedMem (arg 8)
    push 1                       ; blockZ (arg 7)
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
