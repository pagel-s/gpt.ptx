; Native SHA-256 known-answer/streaming harness: hash stdin, emit 32 raw bytes.
; External test runners compare against independent standard implementations.
default rel
global _start
section .bss
input_bytes resb 65536
output_digest resb 32
section .text
_start:
    cld
    call training_sha256_init
.read:
    xor eax, eax
    xor edi, edi
    lea rsi, [input_bytes]
    mov edx, 65536
    syscall
    cmp rax, -4
    je .read
    test rax, rax
    js .fail
    jz .finish
    mov rdx, rax
    call training_sha256_update
    jmp .read
.finish:
    lea rdi, [output_digest]
    call training_sha256_final
    mov eax, 1
    mov edi, 1
    lea rsi, [output_digest]
    mov edx, 32
    syscall
    cmp eax, 32
    jne .fail
    xor edi, edi
    jmp .exit
.fail:
    mov edi, 1
.exit:
    mov eax, 60
    syscall
%include "training_sha256.inc"
