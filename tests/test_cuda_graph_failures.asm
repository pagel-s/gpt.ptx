; CPU-only graph ownership and driver-error regression tests.
; Link with asm/cuda.asm and asm/sys.asm, without libcuda.
; FAULT_STAGE: 0=success, 1=create, 2=begin, 3=kernel, 4=end,
; 5=stream destroy, 6=instantiate, 7=graph destroy, 8=graph launch,
; 9=exec destroy, 10=captured copy. ERROR_CODE is returned once at that stage.
; Recoverable cases must exit 0 after exactly four kernel executions;
; fatal cases must exit 1 and print the injected CUDA error (never exit 99).
%include "sys.inc"
%ifndef FAULT_STAGE
%define FAULT_STAGE 0
%endif
%ifndef ERROR_CODE
%define ERROR_CODE 700
%endif

extern sys_exit
extern cuda_graph_region_begin
extern cuda_graph_region_end
extern cuda_graph_region_destroy
extern cuda_launch_kernel
extern cuda_memcpy_dtod
extern cuda_graph_walk_begin
extern cuda_graph_walk_end

section .bss
    slot resq 1
    active resq 1
    invalidated resq 1
    captured resq 1
    executed resq 1
    live_stream resq 1
    live_graph resq 1
    live_exec resq 1
    fault_seen resq 1
    iterations resq 1

section .text
global _start
_start:
    mov qword [iterations], 2
.region:
    lea rdi, [slot]
%ifdef WALK_REGION
    call cuda_graph_walk_begin
%else
    call cuda_graph_region_begin
    test eax, eax
    jz .submitted
%endif
.launches:
    call launch
%ifdef WALK_REGION
    mov edi, 4096
    mov esi, 8192
    mov edx, 64
    call cuda_memcpy_dtod
    call cuda_graph_walk_end
%else
    call launch
    call cuda_graph_region_end
%endif
    test eax, eax
    jnz .launches
.submitted:
    dec qword [iterations]
    jnz .region
    lea rdi, [slot]
    call cuda_graph_region_destroy
    cmp qword [slot], 0
    jne fail
    cmp qword [executed], 4
    jne fail
    cmp qword [active], 0
    jne fail
    cmp qword [live_stream], 0
    jne fail
    cmp qword [live_graph], 0
    jne fail
    cmp qword [live_exec], 0
    jne fail
%if FAULT_STAGE != 0
    cmp qword [fault_seen], 1
    jne fail
%endif
    xor edi, edi
    call sys_exit
fail:
    mov edi, 99
    call sys_exit

launch:
    push qword 0                    ; extra
    push qword 1234                 ; kernelParams (never dereferenced)
    push qword 0                    ; null stream, redirected during capture
    push qword 0                    ; shared memory
    push qword 1                    ; blockDimZ
    mov edi, 2222                   ; function (never dereferenced)
    mov esi, 1
    mov edx, 1
    mov ecx, 1
    mov r8d, 32
    mov r9d, 1
    call cuda_launch_kernel
    add rsp, 40
    ret

; Model a one-shot driver result, clobbering all caller-saved registers.
%macro INJECT 1
%if FAULT_STAGE = %1
    cmp qword [fault_seen], 0
    jne %%continue
    mov qword [fault_seen], 1
    mov eax, ERROR_CODE
    jmp clobber
%%continue:
%endif
%endmacro

global cuStreamCreate
cuStreamCreate:
    mov qword [rdi], 31337           ; failed output is deliberately unspecified
    INJECT 1
    mov qword [rdi], 100
    inc qword [live_stream]
    xor eax, eax
    jmp clobber

global cuStreamBeginCapture_v2
cuStreamBeginCapture_v2:
    cmp rdi, 100
    jne fail
    INJECT 2
    mov qword [active], 1
    mov qword [captured], 0
    xor eax, eax
    jmp clobber

global cuLaunchKernel
cuLaunchKernel:
    cmp qword [rsp + 8], 1
    jne fail
    cmp qword [rsp + 32], 1234
    jne fail
    cmp qword [active], 0
    je .direct
    cmp qword [rsp + 24], 100
    jne fail
%if FAULT_STAGE = 3
    cmp qword [fault_seen], 0
    jne .already_faulted
    mov qword [invalidated], 1
    INJECT 3
.already_faulted:
%endif
    cmp qword [invalidated], 0
    jne .invalid
    inc qword [captured]
    xor eax, eax
    jmp clobber
.invalid:
    mov eax, 901
    jmp clobber
.direct:
    cmp qword [rsp + 24], 0
    jne fail
    inc qword [executed]
    xor eax, eax
    jmp clobber

; The walk form preserves host traversal and suppresses both kernel and
; copy submissions on replay. Count both kinds of graph node as device work.
global cuMemcpyDtoDAsync_v2
cuMemcpyDtoDAsync_v2:
    cmp qword [active], 1
    jne fail
    cmp rcx, 100
    jne fail
    cmp rdi, 4096
    jne fail
    cmp rsi, 8192
    jne fail
    cmp rdx, 64
    jne fail
%if FAULT_STAGE = 10
    cmp qword [fault_seen], 0
    jne .already_faulted
    mov qword [invalidated], 1
    INJECT 10
.already_faulted:
%endif
    cmp qword [invalidated], 0
    jne .invalid
    inc qword [captured]
    xor eax, eax
    jmp clobber
.invalid:
    mov eax, 901
    jmp clobber

global cuMemcpyDtoD_v2
cuMemcpyDtoD_v2:
    cmp qword [active], 0
    jne fail
    inc qword [executed]
    xor eax, eax
    jmp clobber

global cuStreamEndCapture
cuStreamEndCapture:
    cmp rdi, 100
    jne fail
    mov qword [active], 0
    mov qword [rsi], 0
    INJECT 4
    cmp qword [invalidated], 0
    jne .invalid
    mov qword [rsi], 200
    inc qword [live_graph]
    xor eax, eax
    jmp clobber
.invalid:
    mov eax, 901
    jmp clobber

global cuStreamDestroy_v2
cuStreamDestroy_v2:
    cmp rdi, 100
    jne fail
    dec qword [live_stream]
    INJECT 5
    xor eax, eax
    jmp clobber

global cuGraphInstantiateWithFlags
cuGraphInstantiateWithFlags:
    cmp rsi, 200
    jne fail
    mov qword [rdi], 31337           ; failed output is deliberately unspecified
    INJECT 6
    mov qword [rdi], 300
    inc qword [live_exec]
    xor eax, eax
    jmp clobber

global cuGraphDestroy
cuGraphDestroy:
    cmp rdi, 200
    jne fail
    dec qword [live_graph]
    INJECT 7
    xor eax, eax
    jmp clobber

global cuGraphLaunch
cuGraphLaunch:
    cmp rdi, 300
    jne fail
    test rsi, rsi
    jnz fail
    INJECT 8
    mov rax, [captured]
    add [executed], rax
    xor eax, eax
    jmp clobber

global cuGraphExecDestroy
cuGraphExecDestroy:
    cmp rdi, 300
    jne fail
    dec qword [live_exec]
    INJECT 9
    xor eax, eax
    jmp clobber

clobber:
    mov edi, 111
    mov esi, 222
    mov edx, 333
    mov ecx, 444
    mov r8d, 555
    mov r9d, 666
    mov r10d, 777
    mov r11d, 888
    ret

; Satisfy unused driver references without a CUDA context or GPU.
%macro MOCK_SUCCESS 1
global %1
%1:
    xor eax, eax
    ret
%endmacro
MOCK_SUCCESS cuInit
MOCK_SUCCESS cuDeviceGet
MOCK_SUCCESS cuCtxCreate_v2
MOCK_SUCCESS cuModuleLoadData
MOCK_SUCCESS cuModuleGetFunction
MOCK_SUCCESS cuMemAlloc_v2
MOCK_SUCCESS cuMemHostRegister_v2
MOCK_SUCCESS cuIpcGetMemHandle
MOCK_SUCCESS cuIpcOpenMemHandle_v2
MOCK_SUCCESS cuIpcCloseMemHandle
MOCK_SUCCESS cuMemsetD8_v2
MOCK_SUCCESS cuMemGetInfo_v2
MOCK_SUCCESS cuMemcpyHtoD_v2
MOCK_SUCCESS cuMemcpyDtoH_v2
MOCK_SUCCESS cuCtxSynchronize
MOCK_SUCCESS cuMemFree_v2
MOCK_SUCCESS cuModuleUnload
MOCK_SUCCESS cuCtxDestroy_v2
MOCK_SUCCESS cuStreamSynchronize
MOCK_SUCCESS cuFuncSetAttribute
MOCK_SUCCESS cuDeviceCanAccessPeer
MOCK_SUCCESS cuCtxEnablePeerAccess
MOCK_SUCCESS cuMemcpyPeer
MOCK_SUCCESS cuCtxSetCurrent
section .note.GNU-stack noalloc noexec nowrite progbits
