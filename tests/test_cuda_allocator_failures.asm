; CPU-only deterministic driver fault injection for asm/cuda.asm.
; Assemble with -DTEST_CASE=0..11; link with asm/cuda.asm and asm/sys.asm,
; without libcuda. Cases 0,1,2,3,9,11 must terminate with CUDA error status 1.
; Other cases must exit 0. Every cuMemAlloc invocation prints ALLOC.
; Cases 1..3 reproduce swallowed non-OOM errors on the old implementation.
%include "sys.inc"
%ifndef TEST_CASE
%define TEST_CASE 1
%endif

extern sys_exit
extern sys_print
extern cuda_mem_alloc
extern cuda_mem_alloc_optional
extern cuda_cache_enable
extern cuda_mem_free
extern cuda_ctx_destroy

section .data
    alloc_msg db "ALLOC", 10
    alloc_msg_len equ $ - alloc_msg
section .bss
    allocation resq 1
    alloc_calls resq 1
    free_calls resq 1
section .text
global _start
_start:
%if TEST_CASE == 1 || TEST_CASE == 4 || TEST_CASE == 6 || TEST_CASE == 8 || TEST_CASE == 9 || TEST_CASE == 11
    mov edi, 123
    call cuda_cache_enable
%endif
%if TEST_CASE == 4
    ; Create an idle block that the OOM recovery must release before retrying.
    lea rdi, [allocation]
    mov esi, 32
    call cuda_mem_alloc
    mov rdi, [allocation]
    call cuda_mem_free
%endif
    mov qword [allocation], -1
    lea rdi, [allocation]
    mov esi, 64
%if TEST_CASE == 2 || TEST_CASE == 3 || TEST_CASE == 5 || TEST_CASE == 7 || TEST_CASE == 10
    call cuda_mem_alloc_optional
%else
    call cuda_mem_alloc
%endif
%if TEST_CASE == 5
    cmp eax, 2
    jne fail
    cmp qword [allocation], 0
    jne fail
%else
    test eax, eax
    jnz fail
    cmp qword [allocation], 4096
    jne fail
%endif
%if TEST_CASE == 4
    cmp qword [alloc_calls], 3
    jne fail
    cmp qword [free_calls], 1
    jne fail
%elif TEST_CASE == 5 || TEST_CASE == 6 || TEST_CASE == 7
    cmp qword [alloc_calls], 2
    jne fail
%elif TEST_CASE == 8
    cmp qword [alloc_calls], 1
    jne fail
    mov rdi, [allocation]
    call cuda_mem_free
    lea rdi, [allocation]
    mov esi, 64
    call cuda_mem_alloc
    cmp qword [allocation], 4096
    jne fail
    cmp qword [alloc_calls], 1
    jne fail
    cmp qword [free_calls], 0
    jne fail
    mov edi, 123
    call cuda_ctx_destroy
%endif
    xor edi, edi
    call sys_exit
fail:
    mov edi, 99
    call sys_exit

global cuMemAlloc_v2
cuMemAlloc_v2:
    push rdi
    push rsi
    lea rdi, [alloc_msg]
    mov esi, alloc_msg_len
    call sys_print
    pop rsi
    pop rdi
    inc qword [alloc_calls]
%if TEST_CASE == 0 || TEST_CASE == 1 || TEST_CASE == 2
    cmp qword [alloc_calls], 1
    je .non_oom
%elif TEST_CASE == 3 || TEST_CASE == 11
    cmp qword [alloc_calls], 1
    je .oom
    cmp qword [alloc_calls], 2
    je .non_oom
%elif TEST_CASE == 4
    cmp qword [alloc_calls], 2
    je .oom
%elif TEST_CASE == 6 || TEST_CASE == 7
    cmp qword [alloc_calls], 1
    je .oom
%elif TEST_CASE == 5 || TEST_CASE == 9
    jmp .oom
%endif
    mov qword [rdi], 4096
    xor eax, eax
    jmp .clobber
.oom:
    mov qword [rdi], 42              ; failed calls need not preserve the output
    mov eax, 2
    jmp .clobber
.non_oom:
    mov eax, 700                     ; CUDA_ERROR_ILLEGAL_ADDRESS
.clobber:
    mov edi, 111
    mov esi, 222
    mov edx, 333
    mov ecx, 444
    mov r8d, 555
    mov r9d, 666
    mov r10d, 777
    mov r11d, 888
    ret

global cuMemFree_v2
cuMemFree_v2:
    inc qword [free_calls]
    xor eax, eax
    ret

; Satisfy the unused driver API references. No CUDA context or GPU is needed.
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
MOCK_SUCCESS cuMemHostRegister_v2
MOCK_SUCCESS cuIpcGetMemHandle
MOCK_SUCCESS cuIpcOpenMemHandle_v2
MOCK_SUCCESS cuIpcCloseMemHandle
MOCK_SUCCESS cuMemsetD8_v2
MOCK_SUCCESS cuMemGetInfo_v2
MOCK_SUCCESS cuMemcpyHtoD_v2
MOCK_SUCCESS cuMemcpyDtoH_v2
MOCK_SUCCESS cuMemcpyDtoD_v2
MOCK_SUCCESS cuMemcpyDtoDAsync_v2
MOCK_SUCCESS cuLaunchKernel
MOCK_SUCCESS cuCtxSynchronize
MOCK_SUCCESS cuModuleUnload
MOCK_SUCCESS cuCtxDestroy_v2
MOCK_SUCCESS cuStreamCreate
MOCK_SUCCESS cuStreamBeginCapture_v2
MOCK_SUCCESS cuStreamEndCapture
MOCK_SUCCESS cuGraphInstantiateWithFlags
MOCK_SUCCESS cuGraphLaunch
MOCK_SUCCESS cuGraphDestroy
MOCK_SUCCESS cuGraphExecDestroy
MOCK_SUCCESS cuStreamDestroy_v2
MOCK_SUCCESS cuStreamSynchronize
MOCK_SUCCESS cuFuncSetAttribute
MOCK_SUCCESS cuDeviceCanAccessPeer
MOCK_SUCCESS cuCtxEnablePeerAccess
MOCK_SUCCESS cuMemcpyPeer
MOCK_SUCCESS cuCtxSetCurrent
section .note.GNU-stack noalloc noexec nowrite progbits
