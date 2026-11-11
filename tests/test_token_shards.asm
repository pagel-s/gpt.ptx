; CPU-only driver exercising the exact token_shards.inc used by the trainer.
; Usage: test_token_shards MANIFEST START TOKEN_COUNT > flat_i32.bin
bits 64
default rel
%include "token_shards.inc"
global _start
section .bss
    manifest resb 4144
    state resb TS_STATE_BYTES
    probe resb 1
section .text
_start:
    cmp qword [rsp], 4
    jne fail
    ; Arithmetic regression: adding two large valid cursors must not overflow.
    mov rdi, 9223372036854775800
    mov rsi, rdi
    mov rdx, 9223372036854775807
    call token_shards_next_cursor
    mov rdx, 9223372036854775793
    cmp rax, rdx
    jne fail
    mov rdi, [rsp + 24]
    call parse_uint
    mov r12, rax                      ; start
    mov rdi, [rsp + 32]
    call parse_uint
    cmp rax, 1048576                   ; bound test-driver mmap; library is streaming
    ja fail
    mov r13, rax                      ; count
    mov rdi, [rsp + 16]
    xor esi, esi
    xor edx, edx
.open:
    mov eax, 2
    syscall
    cmp rax, -4
    je .open
    test rax, rax
    js fail
    mov r14, rax
    lea rsi, [manifest]
    mov edx, 4144
.read:
    mov rdi, r14
    xor eax, eax
    syscall
    cmp rax, -4
    je .read
    test rax, rax
    jle fail
    add rsi, rax
    sub rdx, rax
    jnz .read
.probe:
    mov rdi, r14
    lea rsi, [probe]
    mov edx, 1
    xor eax, eax
    syscall
    cmp rax, -4
    je .probe
    test rax, rax
    jnz fail
    mov rdi, r14
    mov eax, 3
    syscall
    mov rax, 'D24DLMF2'
    cmp [manifest], rax
    jne fail
    lea rdi, [state]
    lea rsi, [manifest + 48]
    mov rdx, [manifest + 40]
    mov rcx, [manifest + 8]
    call token_shards_open
    test rax, rax
    jnz fail
    xor edi, edi
    lea rsi, [r13 * 4 + 4096]
    mov edx, 3                        ; PROT_READ | PROT_WRITE
    mov r10d, 34                      ; MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, 9
    syscall
    cmp rax, -4095
    jae fail
    mov r15, rax
    lea rdi, [state]
    mov rsi, r15
    mov rdx, r13
    mov rcx, r12
    call token_shards_read
    test rax, rax
    jnz fail
    mov edi, 1
    mov rsi, r15
    lea rdx, [r13 * 4]
    call token_shards_write_all
    test rax, rax
    jnz fail
    lea rdi, [state]
    call token_shards_close
    test rax, rax
    jnz fail
    xor edi, edi
    jmp exit
parse_uint:
    xor eax, eax
    cmp byte [rdi], 0
    je fail
.digit:
    movzx ecx, byte [rdi]
    test ecx, ecx
    jz .done
    sub ecx, '0'
    cmp ecx, 9
    ja fail
    mov rdx, 922337203685477580
    cmp rax, rdx
    ja fail
    imul rax, 10
    add rax, rcx
    js fail
    inc rdi
    jmp .digit
.done:
    ret
fail:
    mov edi, 1
exit:
    mov eax, 231
    syscall
TOKEN_SHARDS_IMPLEMENTATION
section .note.GNU-stack noalloc noexec nowrite progbits
