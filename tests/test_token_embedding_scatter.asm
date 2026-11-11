bits 64
default rel
%include "token_embedding_scatter.inc"
global _start
section .data
    ids dd 7, 2, 7
    row_values dd 1.0, 2.0, 4.0
section .bss
    source resd 3 * 192
    destination resd 256 * 192
section .text
_start:
    mov r12d, 128
.width:
    cld
    lea rdi, [destination]
    xor eax, eax
    mov ecx, 256 * 192
    rep stosd
    xor r13d, r13d
.source_row:
    mov eax, [row_values + r13 * 4]
    mov rdi, r13
    imul rdi, r12
    lea rdi, [source + rdi * 4]
    mov rcx, r12
    rep stosd
    inc r13
    cmp r13, 3
    jb .source_row
    call scatter
    test eax, eax
    jnz fail
    call check_expected
    ; A second microbatch adds to existing rows instead of overwriting them.
    call scatter
    test eax, eax
    jnz fail
    xor r13d, r13d
.check_twice:
    mov rax, r13
    xor edx, edx
    div r12
    xor ecx, ecx
    cmp rax, 7
    jne .try_row2
    mov ecx, 0x41200000                ; 10.0 = 2 * (1+4), duplicate-ID scatter
    jmp .compare_twice
.try_row2:
    cmp rax, 2
    jne .compare_twice
    mov ecx, 0x40800000                ; 4.0 = 2 *2
.compare_twice:
    cmp ecx, [destination + r13 * 4]
    jne fail
    inc r13
    mov rax, r12
    imul rax, 256
    cmp r13, rax
    jb .check_twice
    cmp r12, 192
    je .invalid_tests
    mov r12d, 192
    jmp .width
.invalid_tests:
    mov dword [ids + 8], 256
    call scatter
    cmp eax, -22
    jne fail
    mov dword [ids + 8], -1
    call scatter
    cmp eax, -22
    jne fail
    ; Invalid IDs are rejected before any partial update to earlier valid IDs.
    mov rax, 7 * 192
    cmp dword [destination + rax * 4], 0x41200000
    jne fail
    lea rdi, [destination]
    lea rsi, [source]
    lea rdx, [ids]
    xor ecx, ecx                       ; empty microbatch leaves state unchanged
    mov r8d, 192
    mov r9d, 256
    call token_embedding_scatter
    test eax, eax
    jnz fail
    xor edi, edi
    jmp exit
scatter:
    lea rdi, [destination]
    lea rsi, [source]
    lea rdx, [ids]
    mov ecx, 3
    mov r8, r12
    mov r9d, 256
    jmp token_embedding_scatter
check_expected:
    xor r13d, r13d
.element:
    mov rax, r13
    xor edx, edx
    div r12
    xor ecx, ecx
    cmp rax, 7
    jne .row2
    mov ecx, 0x40a00000                ; 5.0 = 1+4
    jmp .compare
.row2:
    cmp rax, 2
    jne .compare
    mov ecx, 0x40000000                ; 2.0
.compare:
    cmp ecx, [destination + r13 * 4]
    jne fail
    inc r13
    mov rax, r12
    imul rax, 256
    cmp r13, rax
    jb .element
    ret
fail:
    mov edi, 1
exit:
    mov eax, 231
    syscall
TOKEN_EMBEDDING_SCATTER_IMPLEMENTATION
section .note.GNU-stack noalloc noexec nowrite progbits
