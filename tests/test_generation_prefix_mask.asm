%include "sys.inc"
%include "cuda.inc"
extern sys_exit, sys_print
%define ROWS 4
%define HEADS 2
%define VALUES (HEADS * ROWS * ROWS)
%define GUARDED (VALUES + 8)
section .data
    ptx incbin "ptx/kernels.ptx"
    db 0
    name32 db "generation_prefix_mask_f32", 0
    name16 db "generation_prefix_mask_bf16", 0
    passed db "GENERATION PREFIX MASK VERIFIED: f32/bf16, every prefix, causal/window preservation and bounds.", 10
    passed_len equ $ - passed
    failed db "generation prefix mask mismatch", 10
    failed_len equ $ - failed
    rows dd ROWS
    heads dd HEADS
    prefix dd 0
    kind dq 0
    stride dq 4
    input32:
%assign h 0
%rep HEADS
%assign q 0
%rep ROWS
%assign k 0
%rep ROWS
%if k > q || q-k > 1
    dd 0xff800000
%else
    dd 0x3f000000 + (h*ROWS*ROWS+q*ROWS+k)*4096
%endif
%assign k k+1
%endrep
%assign q q+1
%endrep
%assign h h+1
%endrep
    times 8 dd 0x12345678
    input16:
%assign h 0
%rep HEADS
%assign q 0
%rep ROWS
%assign k 0
%rep ROWS
%if k > q || q-k > 1
    dw 0xff80
%else
    dw 0x3f00 + h*ROWS*ROWS+q*ROWS+k
%endif
%assign k k+1
%endrep
%assign q q+1
%endrep
%assign h h+1
%endrep
    times 8 dw 0x1234
section .bss
    device resq 1
    ctx resq 1
    module resq 1
    function resq 1
    scores resq 1
    args resq 4
    host resb GUARDED*4
section .text
global _start
_start:
    xor edi, edi
    call cuda_init
    lea rdi, [device]
    xor esi, esi
    call cuda_device_get
    lea rdi, [ctx]
    xor esi, esi
    mov edx, [device]
    call cuda_ctx_create
    lea rdi, [module]
    lea rsi, [ptx]
    call cuda_module_load_data
    lea rdi, [scores]
    mov esi, GUARDED*4
    call cuda_mem_alloc
.kind:
    lea rdi, [function]
    mov rsi, [module]
    lea rdx, [name32]
    cmp qword [kind], 0
    je .bind
    lea rdx, [name16]
    mov qword [stride], 2
.bind:
    call cuda_module_get_function
    mov dword [prefix], 0
.prefix:
    mov rdi, [scores]
    lea rsi, [input32]
    cmp qword [kind], 0
    je .upload
    lea rsi, [input16]
.upload:
    mov rdx, [stride]
    imul rdx, GUARDED
    call cuda_memcpy_htod
    lea rax, [scores]
    mov [args], rax
    lea rax, [rows]
    mov [args+8], rax
    lea rax, [heads]
    mov [args+16], rax
    lea rax, [prefix]
    mov [args+24], rax
    mov rdi, [function]
    mov esi, 1
    mov edx, 1
    mov ecx, 1
    mov r8d, 256
    mov r9d, 1
    push 0
    lea rax, [args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    lea rdi, [host]
    mov rsi, [scores]
    mov rdx, [stride]
    imul rdx, GUARDED
    call cuda_memcpy_dtoh
    xor r12d, r12d
.check:
    mov r13, r12
    imul r13, [stride]
    mov eax, [input32+r13]
    cmp qword [kind], 0
    je .input_ready
    movzx eax, word [input16+r13]
.input_ready:
    cmp r12, VALUES
    jae .compare
    mov r14, r12
    and r14, ROWS-1                  ; key column
    mov r15, r12
    shr r15, 2
    and r15, ROWS-1                  ; query row
    cmp r15d, [prefix]
    jb .padded_query
    cmp r14d, [prefix]
    jae .compare
    jmp .negative_infinity
.padded_query:
    cmp r14, r15
    jne .negative_infinity
    xor eax, eax
    jmp .compare
.negative_infinity:
    mov eax, 0xff800000
    cmp qword [kind], 0
    je .compare
    mov eax, 0xff80
.compare:
    cmp qword [kind], 0
    jne .compare16
    cmp eax, [host+r13]
    jne .fail
    jmp .next
.compare16:
    cmp ax, [host+r13]
    jne .fail
.next:
    inc r12
    cmp r12, GUARDED
    jb .check
    inc dword [prefix]
    cmp dword [prefix], ROWS
    jbe .prefix
    inc qword [kind]
    cmp qword [kind], 2
    jb .kind
    mov rdi, [scores]
    call cuda_mem_free
    mov rdi, [module]
    call cuda_module_unload
    mov rdi, [ctx]
    call cuda_ctx_destroy
    lea rdi, [passed]
    mov esi, passed_len
    call sys_print
    xor edi, edi
    call sys_exit
.fail:
    lea rdi, [failed]
    mov esi, failed_len
    call sys_print
    mov edi, 1
    call sys_exit
