%include "sys.inc"

extern cuInit
extern cuDeviceGet
extern cuCtxCreate_v2
extern cuModuleLoadData
extern cuModuleGetFunction
extern cuMemAlloc_v2
extern cuMemHostRegister_v2
extern cuIpcGetMemHandle
extern cuIpcOpenMemHandle_v2
extern cuIpcCloseMemHandle
extern cuMemsetD8_v2
extern cuMemGetInfo_v2
extern cuMemcpyHtoD_v2
extern cuMemcpyDtoH_v2
extern cuMemcpyDtoD_v2
extern cuMemcpyDtoDAsync_v2
extern cuLaunchKernel
extern cuCtxSynchronize
extern cuMemFree_v2
extern cuModuleUnload
extern cuCtxDestroy_v2
extern cuStreamCreate
extern cuStreamBeginCapture_v2
extern cuStreamEndCapture
extern cuGraphInstantiateWithFlags
extern cuGraphLaunch
extern cuGraphDestroy
extern cuGraphExecDestroy
extern cuStreamDestroy_v2
extern cuStreamSynchronize
extern cuFuncSetAttribute
extern cuDeviceCanAccessPeer
extern cuCtxEnablePeerAccess
extern cuMemcpyPeer
extern cuCtxSetCurrent

extern sys_print
extern print_uint

global cuda_init
global cuda_device_get
global cuda_ctx_create
global cuda_module_load_data
global cuda_module_get_function
global cuda_mem_alloc
global cuda_mem_alloc_optional
global cuda_mem_host_register
global cuda_ipc_get_mem_handle
global cuda_ipc_open_mem_handle
global cuda_ipc_close_mem_handle
global cuda_mem_set_d8
global cuda_mem_get_info
global cuda_memcpy_htod
global cuda_memcpy_dtoh
global cuda_memcpy_dtod
global cuda_launch_kernel
global cuda_ctx_synchronize
global cuda_mem_free
global cuda_module_unload
global cuda_ctx_destroy
global cuda_launch_count
global cuda_report_launches
global cuda_sync_count
global cuda_report_syncs
global cuda_stream_create
global cuda_stream_begin_capture
global cuda_stream_end_capture
global cuda_graph_instantiate
global cuda_graph_launch
global cuda_stream_synchronize
global cuda_func_set_attribute
global cuda_device_can_access_peer
global cuda_ctx_enable_peer_access
global cuda_memcpy_peer
global cuda_ctx_set_current
global cuda_graph_region_begin
global cuda_graph_region_end
global cuda_graph_region_destroy
global cuda_graph_walk_begin
global cuda_graph_walk_end
global cuda_cache_enable

section .data
    cuda_msg_launches db "LAUNCHES "
    cuda_msg_launches_len equ $ - cuda_msg_launches
    cuda_msg_syncs db "SYNCS "
    cuda_msg_syncs_len equ $ - cuda_msg_syncs
    err_cuInit db "cuInit failed: ", 0
    len_cuInit equ $ - err_cuInit
    err_cuDeviceGet db "cuDeviceGet failed: ", 0
    len_cuDeviceGet equ $ - err_cuDeviceGet
    err_cuCtxCreate db "cuCtxCreate failed: ", 0
    len_cuCtxCreate equ $ - err_cuCtxCreate
    err_cuModuleLoadData db "cuModuleLoadData failed: ", 0
    len_cuModuleLoadData equ $ - err_cuModuleLoadData
    err_cuModuleGetFunction db "cuModuleGetFunction failed: ", 0
    len_cuModuleGetFunction equ $ - err_cuModuleGetFunction
    err_cuMemAlloc db "cuMemAlloc failed: ", 0
    len_cuMemAlloc equ $ - err_cuMemAlloc
    err_cuMemHostRegister db "cuMemHostRegister failed: ", 0
    len_cuMemHostRegister equ $ - err_cuMemHostRegister
    err_cuIpcGet db "cuIpcGetMemHandle failed: ", 0
    len_cuIpcGet equ $ - err_cuIpcGet
    err_cuIpcOpen db "cuIpcOpenMemHandle failed: ", 0
    len_cuIpcOpen equ $ - err_cuIpcOpen
    err_cuIpcClose db "cuIpcCloseMemHandle failed: ", 0
    len_cuIpcClose equ $ - err_cuIpcClose
    err_cuMemsetD8 db "cuMemsetD8 failed: ", 0
    len_cuMemsetD8 equ $ - err_cuMemsetD8
    err_cuMemGetInfo db "cuMemGetInfo failed: ", 0
    len_cuMemGetInfo equ $ - err_cuMemGetInfo
    err_cuMemcpyHtoD db "cuMemcpyHtoD failed: ", 0
    len_cuMemcpyHtoD equ $ - err_cuMemcpyHtoD
    err_cuMemcpyDtoH db "cuMemcpyDtoH failed: ", 0
    len_cuMemcpyDtoH equ $ - err_cuMemcpyDtoH
    err_cuMemcpyDtoD db "cuMemcpyDtoD failed: ", 0
    len_cuMemcpyDtoD equ $ - err_cuMemcpyDtoD
    err_cuCanAccess db "cuDeviceCanAccessPeer failed: ", 0
    len_cuCanAccess equ $ - err_cuCanAccess
    err_cuEnablePeer db "cuCtxEnablePeerAccess failed: ", 0
    len_cuEnablePeer equ $ - err_cuEnablePeer
    err_cuMemcpyPeer db "cuMemcpyPeer failed: ", 0
    len_cuMemcpyPeer equ $ - err_cuMemcpyPeer
    err_cuSetCurrent db "cuCtxSetCurrent failed: ", 0
    len_cuSetCurrent equ $ - err_cuSetCurrent
    err_cuLaunchKernel db "cuLaunchKernel failed: ", 0
    len_cuLaunchKernel equ $ - err_cuLaunchKernel
    err_cuCtxSynchronize db "cuCtxSynchronize failed: ", 0
    len_cuCtxSynchronize equ $ - err_cuCtxSynchronize
    err_cuMemFree db "cuMemFree failed: ", 0
    len_cuMemFree equ $ - err_cuMemFree
    err_cuModuleUnload db "cuModuleUnload failed: ", 0
    len_cuModuleUnload equ $ - err_cuModuleUnload
    err_cuCtxDestroy db "cuCtxDestroy failed: ", 0
    len_cuCtxDestroy equ $ - err_cuCtxDestroy
    err_cuGraph db "cuda graph/stream op failed: ", 0
    len_cuGraph equ $ - err_cuGraph
    err_call_site db "  caller return addr: ", 0
    len_call_site equ $ - err_call_site
    err_call_args db "  args rdi/rsi/rdx: ", 0
    len_call_args equ $ - err_call_args

section .bss
    cuda_launch_count resq 1
    cuda_sync_count resq 1
    cuda_fail_site resq 1
    cuda_fail_args resq 3
    ; Temporary capture state for the single host submission thread. Graph
    ; executable handles belong to callers and never outlive their workspaces.
    cuda_capture_stream resq 1
    cuda_capture_slot resq 1
    cuda_capture_graph resq 1
    cuda_capture_failed resd 1
    cuda_graph_walk_replayed resd 1
    alignb 8
    cuda_cache_context resq 1
    cuda_cache_free_bytes resq 1
    cuda_cache_entries resq 1
    ; ptr, allocation bytes, free flag. Active blocks remain ordinary live
    ; allocations; only returned blocks contribute to the bounded cache budget.
    cuda_cache_blocks resq 256 * 3

section .text

%macro CUDA_FAILURE 2
    mov rcx, [rsp]              ; return address = the call site in the runtime
    mov [cuda_fail_site], rcx
    push rax
    mov rdi, %1
    mov rsi, %2
    call sys_print
    pop rdi
    call print_uint
    mov rdi, err_call_site
    mov rsi, len_call_site
    call sys_print
    mov rdi, [cuda_fail_site]
    call print_uint
    mov rdi, err_call_args
    mov rsi, len_call_args
    call sys_print
    mov rdi, [cuda_fail_args + 0]
    call print_uint
    mov rdi, [cuda_fail_args + 8]
    call print_uint
    mov rdi, [cuda_fail_args + 16]
    call print_uint
    mov rdi, 1
    mov rax, SYS_EXIT
    syscall
%endmacro

%macro CUDA_CALL 3
    ; Stash the arguments: the driver call clobbers them, and on failure they are
    ; the only thing that says WHICH copy/alloc broke. Three stores against a
    ; driver call is free.
    mov [cuda_fail_args + 0], rdi
    mov [cuda_fail_args + 8], rsi
    mov [cuda_fail_args + 16], rdx
    ; We are already 16-byte aligned assuming standard SysV ABI entry (with push rbp)
    ; But just to be absolutely safe across all calls, we'll enforce 16-byte alignment
    push rbp
    mov rbp, rsp
    and rsp, -16
    call %1
    mov rsp, rbp
    pop rbp
    cmp eax, 0
    jne %%fail
    ret
%%fail:
    CUDA_FAILURE %2, %3
%endmacro

cuda_init:
    CUDA_CALL cuInit, err_cuInit, len_cuInit

cuda_device_get:
    CUDA_CALL cuDeviceGet, err_cuDeviceGet, len_cuDeviceGet

cuda_ctx_create:
    CUDA_CALL cuCtxCreate_v2, err_cuCtxCreate, len_cuCtxCreate

cuda_module_load_data:
    CUDA_CALL cuModuleLoadData, err_cuModuleLoadData, len_cuModuleLoadData

cuda_module_get_function:
    CUDA_CALL cuModuleGetFunction, err_cuModuleGetFunction, len_cuModuleGetFunction

cuda_mem_alloc:
    cmp qword [cuda_cache_context], 0
    jne cuda_mem_alloc_cached
cuda_mem_alloc_raw:
    CUDA_CALL cuMemAlloc_v2, err_cuMemAlloc, len_cuMemAlloc

; cuda_mem_host_register(void* p=rdi, size_t bytes=rsi, unsigned flags=rdx)
; pins a host region so cuMemcpyH2D/D2H run at full PCIe bandwidth (not the slow
; pageable path). Used to pin the DP all-reduce shared-mmap staging.
cuda_mem_host_register:
    CUDA_CALL cuMemHostRegister_v2, err_cuMemHostRegister, len_cuMemHostRegister

; cuda_ipc_get_mem_handle(CUipcMemHandle* pHandle=rdi, CUdeviceptr dptr=rsi)
; writes a 64-byte shareable handle for dptr into *pHandle (share across processes).
cuda_ipc_get_mem_handle:
    CUDA_CALL cuIpcGetMemHandle, err_cuIpcGet, len_cuIpcGet

; cuda_ipc_close_mem_handle(CUdeviceptr dptr=rdi) -- unmaps a peer handle opened below.
cuda_ipc_close_mem_handle:
    CUDA_CALL cuIpcCloseMemHandle, err_cuIpcClose, len_cuIpcClose

; cuda_ctx_sync_force() -- a REAL cuCtxSynchronize even in RACE builds (which %define
; cuda_ctx_synchronize to a no-op). Needed to fence cross-device IPC P2P reads: a peer
; must not read this rank's d_reduced until its kernels finish, and this rank must finish
; reading the peer's memory before anyone reallocs it.
global cuda_ctx_sync_force
cuda_ctx_sync_force:
    CUDA_CALL cuCtxSynchronize, err_cuCtxSynchronize, len_cuCtxSynchronize

; cuda_ipc_open_mem_handle(CUdeviceptr* pdptr=rdi, const CUipcMemHandle* handle_src=rsi, uint flags=rdx)
; opens a peer's 64-byte handle -> a locally-usable devptr (over P2P). The C API takes the
; handle BY VALUE (64B, SysV MEMORY class -> passed on the stack); pdptr and Flags are the two
; INTEGER args -> rdi, rsi. We copy the handle to the stack arg area and marshal accordingly.
cuda_ipc_open_mem_handle:
    push rbp
    mov rbp, rsp
    mov r10, rdi                 ; pdptr
    mov r11, rsi                 ; handle_src
    mov r8, rdx                  ; flags
    sub rsp, 64
    and rsp, -16                 ; 16-aligned arg area for the 64-byte by-value handle
    xor r9, r9
.copy_handle:
    mov rax, [r11 + r9*8]
    mov [rsp + r9*8], rax
    inc r9
    cmp r9, 8
    jl .copy_handle
    mov rdi, r10                 ; arg0 pdptr
    mov rsi, r8                  ; arg2 Flags (arg1 handle is the stack MEMORY arg at [rsp])
    call cuIpcOpenMemHandle_v2
    mov rsp, rbp
    pop rbp
    cmp eax, 0
    jne .ipc_open_fail
    ret
.ipc_open_fail:
    push rax
    mov rdi, err_cuIpcOpen
    mov rsi, len_cuIpcOpen
    call sys_print
    pop rdi
    call print_uint
    mov rdi, 1
    mov rax, SYS_EXIT
    syscall

; cuda_mem_set_d8(CUdeviceptr dst=rdi, unsigned char uc=rsi, size_t N=rdx)
cuda_mem_set_d8:
    CUDA_CALL cuMemsetD8_v2, err_cuMemsetD8, len_cuMemsetD8

cuda_mem_get_info:
    CUDA_CALL cuMemGetInfo_v2, err_cuMemGetInfo, len_cuMemGetInfo

cuda_memcpy_htod:
    CUDA_CALL cuMemcpyHtoD_v2, err_cuMemcpyHtoD, len_cuMemcpyHtoD

cuda_memcpy_dtoh:
    CUDA_CALL cuMemcpyDtoH_v2, err_cuMemcpyDtoH, len_cuMemcpyDtoH

; cuda_memcpy_dtod(CUdeviceptr dst=rdi, CUdeviceptr src=rsi, size_t N=rdx)
cuda_memcpy_dtod:
    cmp dword [cuda_graph_walk_replayed], 0
    jne cuda_graph_walk_call_done
    cmp qword [cuda_capture_stream], 0
    jne cuda_graph_capture_dtod
    CUDA_CALL cuMemcpyDtoD_v2, err_cuMemcpyDtoD, len_cuMemcpyDtoD

; cuda_device_can_access_peer(int* canAccess=rdi, CUdevice dev=rsi, CUdevice peer=rdx)
cuda_device_can_access_peer:
    CUDA_CALL cuDeviceCanAccessPeer, err_cuCanAccess, len_cuCanAccess

; cuda_ctx_enable_peer_access(CUcontext peerCtx=rdi, unsigned Flags=rsi) -- enable the CURRENT
; context to access peerCtx's memory over P2P. (704 = already-enabled; callers treat as OK.)
cuda_ctx_enable_peer_access:
    CUDA_CALL cuCtxEnablePeerAccess, err_cuEnablePeer, len_cuEnablePeer

; cuda_memcpy_peer(dst=rdi, dstCtx=rsi, src=rdx, srcCtx=rcx, size_t N=r8) -- explicit cross-device
; P2P copy (the fast path when peer access is enabled; bypasses host staging).
cuda_memcpy_peer:
    CUDA_CALL cuMemcpyPeer, err_cuMemcpyPeer, len_cuMemcpyPeer

; cuda_ctx_set_current(CUcontext ctx=rdi)
cuda_ctx_set_current:
    CUDA_CALL cuCtxSetCurrent, err_cuSetCurrent, len_cuSetCurrent

cuda_launch_kernel:
    cmp dword [cuda_graph_walk_replayed], 0
    jne cuda_graph_walk_call_done
    inc qword [cuda_launch_count]
    ; cuLaunchKernel takes 11 arguments!
    ; SysV ABI passes first 6 in RDI, RSI, RDX, RCX, R8, R9
    ; Remaining 5 are passed on the stack.
    ; This wrapper function receives them identically, but we need to ensure stack alignment
    ; before the call. The arguments on the stack must remain accessible at the correct offsets!
    ; Since we need to call cuLaunchKernel with the same stack arguments, we shouldn't touch them.
    ; So we'll just jump to cuLaunchKernel if we don't do stack alignment.
    ; Wait, we MUST do stack alignment, AND we want to check error codes!
    ; Let's re-push the stack arguments (5 arguments = 40 bytes).
    push rbp
    mov rbp, rsp
    
    ; Stack layout at entry:
    ; [rbp+8]  return address
    ; [rbp+16] arg 7 (sharedMemBytes)
    ; [rbp+24] arg 8 (hStream)
    ; [rbp+32] arg 9 (kernelParams)
    ; [rbp+40] arg 10 (extra)
    ; [rbp+48] arg 11 ? No, cuLaunchKernel has 11 arguments:
    ; 1. f, 2. gridDimX, 3. gridDimY, 4. gridDimZ, 5. blockDimX, 6. blockDimY
    ; 7. blockDimZ, 8. sharedMemBytes, 9. hStream, 10. kernelParams, 11. extra
    
    ; We need to allocate 5*8 = 40 bytes on the new stack, plus align it to 16 bytes.
    ; 40 bytes is not 16-byte aligned. We need 48 bytes.
    sub rsp, 48
    and rsp, -16
    
    ; Copy args from old stack to new stack
    mov rax, [rbp+16]
    mov [rsp], rax
    mov rax, [rbp+24]
    mov [rsp+8], rax
    mov rax, [rbp+32]
    ; During an optional fixed-region capture, route null-stream launches to
    ; the temporary nonblocking stream. No work executes there: the completed
    ; graph is submitted on the null stream, preserving surrounding ordering.
    cmp qword [cuda_capture_stream], 0
    je .launch_stream_ready
    mov rax, [cuda_capture_stream]
.launch_stream_ready:
    mov [rsp+16], rax
    mov rax, [rbp+40]
    mov [rsp+24], rax
    mov rax, [rbp+48]
    mov [rsp+32], rax
    
    call cuLaunchKernel
    
    mov rsp, rbp
    pop rbp
    
    cmp eax, 0
    jne .fail
    ret
.fail:
    cmp qword [cuda_capture_stream], 0
    je .launch_fatal
    cmp eax, 900                    ; CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
    je .capture_invalidated
    cmp eax, 901                    ; CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
    jne .launch_fatal
.capture_invalidated:
    ; EndCapture must still run after invalidation. The caller will then issue
    ; the entire region normally. Other errors, including asynchronous device
    ; failures, must not disappear behind a successful direct launch retry.
    mov dword [cuda_capture_failed], 1
    xor eax, eax
    ret
.launch_fatal:
    push rax
    mov rdi, err_cuLaunchKernel
    mov rsi, len_cuLaunchKernel
    call sys_print
    pop rdi
    call print_uint
    mov rdi, 1
    mov rax, SYS_EXIT
    syscall

cuda_report_launches:
    ; print "LAUNCHES <n>\n" -- host-side count of cuLaunchKernel calls this run
    mov rdi, cuda_msg_launches
    mov rsi, cuda_msg_launches_len
    call sys_print
    mov rdi, [cuda_launch_count]
    call print_uint
    ret

cuda_report_syncs:
    ; print "SYNCS <n>\n" -- host-side count of cuCtxSynchronize calls this run
    mov rdi, cuda_msg_syncs
    mov rsi, cuda_msg_syncs_len
    call sys_print
    mov rdi, [cuda_sync_count]
    call print_uint
    ret

cuda_ctx_synchronize:
    inc qword [cuda_sync_count]
%ifdef D24_SKIP_KERNEL_SYNC
    ; EXPERIMENT: every launch/copy goes on the null stream, which serializes them,
    ; and cuMemcpyDtoH is a blocking call -- so an explicit cuCtxSynchronize between
    ; kernels is redundant for correctness. Skip it to measure the sync overhead that
    ; dominates the launch-bound step. (Execution errors then surface late, at the
    ; next blocking copy; fine for a measurement build, gate off for debugging.)
    xor eax, eax
    ret
%endif
    CUDA_CALL cuCtxSynchronize, err_cuCtxSynchronize, len_cuCtxSynchronize

cuda_mem_free:
    cmp qword [cuda_cache_context], 0
    jne cuda_mem_free_cached
cuda_mem_free_raw:
%ifdef CUDA_LEAK_FREE
    ; MEASUREMENT ONLY (never ship): cuMemFree is a context-wide sync point.
    ; nsys says it costs 18.0s of host time per seq2048 step over 1,782 calls,
    ; 3.28s of it with the GPU idle. Leaking bounds what a caching allocator
    ; could recover, and shows whether the working set even fits without frees.
    xor eax, eax
    ret
%else
    CUDA_CALL cuMemFree_v2, err_cuMemFree, len_cuMemFree
%endif

cuda_module_unload:
    CUDA_CALL cuModuleUnload, err_cuModuleUnload, len_cuModuleUnload

cuda_ctx_destroy:
    cmp rdi, [cuda_cache_context]
    jne .destroy
    ; cuCtxDestroy releases both live and cached storage. The next context must
    ; never see stale pointers from this invocation.
    mov qword [cuda_cache_context], 0
    mov qword [cuda_cache_entries], 0
    mov qword [cuda_cache_free_bytes], 0
.destroy:
    CUDA_CALL cuCtxDestroy_v2, err_cuCtxDestroy, len_cuCtxDestroy

; --- CUDA graph / stream-capture driver API (the launch-bound fix: record a launch
; --- sequence once, replay it per step with a single host call). All CUresult-returning.
; cuda_stream_create(CUstream *phStream=rdi, uint flags=rsi)
cuda_stream_create:
    CUDA_CALL cuStreamCreate, err_cuGraph, len_cuGraph

; cuda_stream_begin_capture(CUstream hStream=rdi, CUstreamCaptureMode mode=rsi)
cuda_stream_begin_capture:
    CUDA_CALL cuStreamBeginCapture_v2, err_cuGraph, len_cuGraph

; cuda_stream_end_capture(CUstream hStream=rdi, CUgraph *phGraph=rsi)
cuda_stream_end_capture:
    CUDA_CALL cuStreamEndCapture, err_cuGraph, len_cuGraph

; cuda_graph_instantiate(CUgraphExec *phExec=rdi, CUgraph hGraph=rsi, uint64 flags=rdx)
cuda_graph_instantiate:
    CUDA_CALL cuGraphInstantiateWithFlags, err_cuGraph, len_cuGraph

; cuda_graph_launch(CUgraphExec hExec=rdi, CUstream hStream=rsi)
cuda_graph_launch:
    CUDA_CALL cuGraphLaunch, err_cuGraph, len_cuGraph

; cuda_stream_synchronize(CUstream hStream=rdi)
cuda_stream_synchronize:
    CUDA_CALL cuStreamSynchronize, err_cuGraph, len_cuGraph

; cuda_func_set_attribute(CUfunction f=rdi, CUfunction_attribute a=rsi, int v=rdx)
cuda_func_set_attribute:
    CUDA_CALL cuFuncSetAttribute, err_cuGraph, len_cuGraph

; Optional graph regions. These APIs are for a single host thread and regions
; containing only ordered null-stream kernel launches over persistent pointers.
; The caller owns one zero-initialized CUgraphExec slot per fixed launch shape.
; A slot of -1 selects the ordinary launch path after an unsupported capture.
;
; begin(slot=rdi) -> eax=0 if replayed, eax=1 to execute the region's launch code.
; end() -> eax=1 if capture failed and the region must be executed again, directly.
;          eax=0 if it was either executed directly or successfully replayed.
; No dynamic optimizer parameters may be captured by these helpers.
%macro CUDA_OPTIONAL_CALL 1
    push rbp
    mov rbp, rsp
    and rsp, -16
    call %1
    mov rsp, rbp
    pop rbp
%endmacro

; Optional graph operations may surface earlier asynchronous CUDA failures.
; Preserve their result/arguments and fall back only for explicit resource or
; unsupported-capture errors. Destruction has no successful fallback.
%macro CUDA_GRAPH_OPTIONAL_CALL 1
    mov [cuda_fail_args + 0], rdi
    mov [cuda_fail_args + 8], rsi
    mov [cuda_fail_args + 16], rdx
    CUDA_OPTIONAL_CALL %1
%endmacro

; Optional persistent caches may use ordinary recomputation on allocation
; pressure. They bypass idle-block tracking, since they are held for the full
; training invocation. Other CUDA failures keep the checked diagnostic path.
cuda_mem_alloc_optional:
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi
    mov qword [r12], 0
    CUDA_OPTIONAL_CALL cuMemAlloc_v2
    test eax, eax
    jz .done
    cmp eax, 2                       ; CUDA_ERROR_OUT_OF_MEMORY
    jne .checked_failure
    call cuda_cache_release_idle
    mov rdi, r12
    mov rsi, r13
    CUDA_OPTIONAL_CALL cuMemAlloc_v2
    test eax, eax
    jz .done
    cmp eax, 2
    jne .checked_failure
    mov qword [r12], 0               ; all cache use sites retain replay fallback
    jmp .done
.checked_failure:
    mov rdi, r12
    mov rsi, r13
    pop r13
    pop r12
    jmp cuda_mem_alloc_failed
.done:
    pop r13
    pop r12
    ret

; Preserve the original non-OOM result, including asynchronous CUDA errors.
; Retrying an unrelated failure can succeed and silently discard that error.
; Callers restore their stack first so the diagnostic identifies their caller.
cuda_mem_alloc_failed:
    mov [cuda_fail_args + 0], rdi
    mov [cuda_fail_args + 8], rsi
    mov qword [cuda_fail_args + 16], 0
    CUDA_FAILURE err_cuMemAlloc, len_cuMemAlloc

; A fixed device region may retain its ordinary host pointer-binding and
; accounting walk on replay. begin submits the complete recorded work; wrapper
; calls in the host walk become no-ops until end. Captured arguments and copy
; extents must be fixed, and all external inputs must already be published.
cuda_graph_walk_begin:
    call cuda_graph_region_begin
    test eax, eax
    setz byte [cuda_graph_walk_replayed]
    ret

cuda_graph_walk_end:
    mov dword [cuda_graph_walk_replayed], 0
    jmp cuda_graph_region_end

cuda_graph_walk_call_done:
    xor eax, eax
    ret

; A captured device copy belongs to the same stream as the captured kernels.
; Normal copies keep the existing checked synchronous driver entry.
cuda_graph_capture_dtod:
    mov rcx, [cuda_capture_stream]
    CUDA_GRAPH_OPTIONAL_CALL cuMemcpyDtoDAsync_v2
    test eax, eax
    jz cuda_graph_walk_call_done
    cmp eax, 900                     ; CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
    je .invalidated
    cmp eax, 901                     ; CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
    jne .fatal
.invalidated:
    mov dword [cuda_capture_failed], 1
    jmp cuda_graph_walk_call_done
.fatal:
    CUDA_FAILURE err_cuMemcpyDtoD, len_cuMemcpyDtoD

cuda_graph_region_begin:
    mov rax, [rdi]
    cmp rax, -1
    je .direct
    test rax, rax
    jz .capture
    mov rdi, rax
    xor esi, esi
    call cuda_graph_launch
    xor eax, eax
    ret
.capture:
    mov [cuda_capture_slot], rdi
    mov dword [cuda_capture_failed], 0
    mov qword [cuda_capture_graph], 0
    lea rdi, [cuda_capture_stream]
    mov esi, 1                       ; CU_STREAM_NON_BLOCKING: capture only
    CUDA_GRAPH_OPTIONAL_CALL cuStreamCreate
    test eax, eax
    jz .stream_created
    cmp eax, 2                       ; CUDA_ERROR_OUT_OF_MEMORY
    je .disable
    cmp eax, 801                     ; CUDA_ERROR_NOT_SUPPORTED
    jne cuda_graph_region_failed
    jmp .disable
.stream_created:
    mov rdi, [cuda_capture_stream]
    xor esi, esi                     ; CU_STREAM_CAPTURE_MODE_GLOBAL
    CUDA_GRAPH_OPTIONAL_CALL cuStreamBeginCapture_v2
    test eax, eax
    jz .direct
    cmp eax, 801                     ; CUDA_ERROR_NOT_SUPPORTED
    je .capture_unsupported
    cmp eax, 900                     ; CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
    jne cuda_graph_region_failed
.capture_unsupported:
    mov rdi, [cuda_capture_stream]
    CUDA_GRAPH_OPTIONAL_CALL cuStreamDestroy_v2
    test eax, eax
    jnz cuda_graph_region_failed
.disable:
    mov qword [cuda_capture_stream], 0
    mov rax, [cuda_capture_slot]
    mov qword [rax], -1
.direct:
    mov eax, 1
    ret

cuda_graph_region_end:
    cmp qword [cuda_capture_stream], 0
    je .done
    mov rdi, [cuda_capture_stream]
    lea rsi, [cuda_capture_graph]
    CUDA_GRAPH_OPTIONAL_CALL cuStreamEndCapture
    test eax, eax
    jz .capture_ended
    cmp eax, 900                     ; CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
    je .capture_invalidated
    cmp eax, 901                     ; CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
    jne cuda_graph_region_failed
.capture_invalidated:
    mov qword [cuda_capture_graph], 0 ; no graph ownership on a failed capture
    mov dword [cuda_capture_failed], 1
.capture_ended:
    mov rdi, [cuda_capture_stream]
    mov qword [cuda_capture_stream], 0
    CUDA_GRAPH_OPTIONAL_CALL cuStreamDestroy_v2
    test eax, eax
    jnz cuda_graph_region_failed
    cmp dword [cuda_capture_failed], 0
    jne .discard
    cmp qword [cuda_capture_graph], 0
    je .disable
    mov rdi, [cuda_capture_slot]
    mov rsi, [cuda_capture_graph]
    xor edx, edx
    CUDA_GRAPH_OPTIONAL_CALL cuGraphInstantiateWithFlags
    test eax, eax
    jz .instantiate_done
    cmp eax, 2                       ; CUDA_ERROR_OUT_OF_MEMORY
    je .instantiate_unavailable
    cmp eax, 801                     ; CUDA_ERROR_NOT_SUPPORTED
    jne cuda_graph_region_failed
.instantiate_unavailable:
    mov dword [cuda_capture_failed], 1
.instantiate_done:
.discard:
    mov rdi, [cuda_capture_graph]
    test rdi, rdi
    jz .disable
    CUDA_GRAPH_OPTIONAL_CALL cuGraphDestroy
    test eax, eax
    jnz cuda_graph_region_failed
    mov qword [cuda_capture_graph], 0
    cmp dword [cuda_capture_failed], 0
    jne .disable
    mov rax, [cuda_capture_slot]
    mov rdi, [rax]
    xor esi, esi
    call cuda_graph_launch
.done:
    xor eax, eax
    ret
.disable:
    mov rax, [cuda_capture_slot]
    mov qword [rax], -1
    mov eax, 1                       ; captured launches have not executed yet
    ret

cuda_graph_region_failed:
    CUDA_FAILURE err_cuGraph, len_cuGraph

cuda_graph_region_destroy:
    mov rax, [rdi]
    mov qword [rdi], 0
    test rax, rax
    jle .done
    mov rdi, rax
    CUDA_CALL cuGraphExecDestroy, err_cuGraph, len_cuGraph
.done:
    xor eax, eax
    ret

; Enable bounded reuse for this invocation's single context and null-stream
; submission thread. Returning a block to the cache does not wait for the GPU:
; every later use is ordered behind its earlier kernels in the same stream.
; Keep at most 64 MiB of idle blocks, each at most 16 MiB. Larger requests retain
; their ordinary lifetimes. On allocation pressure all idle blocks are released
; before retrying, so the cache cannot cause an otherwise avoidable OOM.
cuda_cache_enable:
    mov [cuda_cache_context], rdi
    ret

cuda_mem_alloc_cached:
    push r12
    push r13
    push r14
    mov r12, rdi                     ; output pointer
    mov r13, rsi                     ; requested bytes
    xor r14d, r14d
.find:
    cmp r14, [cuda_cache_entries]
    jae .allocate
    lea rax, [r14 + r14 * 2]
    lea r10, [cuda_cache_blocks + rax * 8]
    cmp qword [r10 + 16], 1
    jne .next
    cmp [r10 + 8], r13               ; exact-size reuse preserves allocation bounds
    jne .next
    mov rax, [r10]
    mov [r12], rax
    mov qword [r10 + 16], 0
    sub [cuda_cache_free_bytes], r13
    xor eax, eax
    jmp .done
.next:
    inc r14
    jmp .find
.allocate:
    mov rdi, r12
    mov rsi, r13
    CUDA_OPTIONAL_CALL cuMemAlloc_v2
    test eax, eax
    jz .track
    cmp eax, 2                       ; CUDA_ERROR_OUT_OF_MEMORY
    jne .checked_failure
    call cuda_cache_release_idle
    mov rdi, r12
    mov rsi, r13
    call cuda_mem_alloc_raw           ; checked retry reports any genuine failure
.track:
    cmp r13, 16 * 1024 * 1024
    ja .success
    xor r14d, r14d
.empty:
    cmp r14, [cuda_cache_entries]
    jae .append
    lea rax, [r14 + r14 * 2]
    cmp qword [cuda_cache_blocks + rax * 8], 0
    je .record
    inc r14
    jmp .empty
.append:
    cmp r14, 256
    jae .success                     ; untracked blocks use normal cuda_mem_free
    inc qword [cuda_cache_entries]
.record:
    lea rax, [r14 + r14 * 2]
    lea r10, [cuda_cache_blocks + rax * 8]
    mov rax, [r12]
    mov [r10], rax
    mov [r10 + 8], r13
    mov qword [r10 + 16], 0
.success:
    xor eax, eax
.done:
    pop r14
    pop r13
    pop r12
    ret
.checked_failure:
    mov rdi, r12
    mov rsi, r13
    pop r14
    pop r13
    pop r12
    jmp cuda_mem_alloc_failed

cuda_mem_free_cached:
    test rdi, rdi
    jz cuda_mem_free_raw
    xor ecx, ecx
.find:
    cmp rcx, [cuda_cache_entries]
    jae cuda_mem_free_raw
    lea rax, [rcx + rcx * 2]
    lea r10, [cuda_cache_blocks + rax * 8]
    cmp [r10], rdi
    je .found
    inc rcx
    jmp .find
.found:
    ; Do not turn an invalid double-free into two owners of the same block.
    cmp qword [r10 + 16], 0
    jne .double_free
    mov rax, [cuda_cache_free_bytes]
    add rax, [r10 + 8]
    cmp rax, 64 * 1024 * 1024
    ja .uncache
    mov [cuda_cache_free_bytes], rax
    mov qword [r10 + 16], 1
    xor eax, eax
    ret
.double_free:
    mov rax, [r10 + 8]
    sub [cuda_cache_free_bytes], rax
.uncache:
    mov qword [r10], 0
    mov qword [r10 + 16], 0
    jmp cuda_mem_free_raw

cuda_cache_release_idle:
    push r12
    xor r12d, r12d
.next:
    cmp r12, [cuda_cache_entries]
    jae .done
    lea rax, [r12 + r12 * 2]
    lea r10, [cuda_cache_blocks + rax * 8]
    cmp qword [r10 + 16], 1
    jne .advance
    mov rdi, [r10]
    mov qword [r10], 0
    mov qword [r10 + 16], 0
    call cuda_mem_free_raw
.advance:
    inc r12
    jmp .next
.done:
    mov qword [cuda_cache_free_bytes], 0
    pop r12
    ret
