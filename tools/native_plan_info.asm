; Exact signed-i64 table inspection and optimizer-step files, without Python/libc.
bits 64
default rel

section .rodata
    operations dq op_rows, op_value, op_uniform, op_max, op_extent, op_smoke, op_step
    op_rows db "rows", 0
    op_value db "value", 0
    op_uniform db "uniform", 0
    op_max db "max", 0
    op_extent db "extent", 0
    op_smoke db "smoke", 0
    op_step db "step", 0
    error_msg db "native_plan_info: invalid arguments, missing/ragged table, mixed values, or integer overflow", 10
    error_len equ $ - error_msg

section .bss
    argp resq 1
    argc resq 1
    operation resq 1
    row_fields resq 1
    row_bytes resq 1
    row_count resq 1
    mapped resq 1
    number_buffer resb 32
    step_value resq 1

section .text
global _start

_start:
    mov [argp], rsp
    mov rax, [rsp]
    mov [argc], rax
    cmp rax, 4
    jb fail
    xor ebx, ebx
.operation:
    cmp ebx, 7
    jae fail
    mov rdi, [rsp + 16]
    lea rax, [operations]
    mov rsi, [rax + rbx * 8]
    call equal
    test eax, eax
    jnz .selected
    inc ebx
    jmp .operation
.selected:
    mov [operation], rbx
    cmp ebx, 6
    je write_step
    mov rdi, [rsp + 32]
    call decimal
    test rax, rax
    jz fail
    mov [row_fields], rax
    imul rax, 8
    jo fail
    mov [row_bytes], rax
    mov eax, 2
    mov rdi, [rsp + 24]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    mov eax, 8
    xor esi, esi
    mov edx, 2
    syscall
    test rax, rax
    jle fail
    mov r13, rax
    xor edx, edx
    div qword [row_bytes]
    test rdx, rdx
    jnz fail
    mov [row_count], rax
    cmp qword [operation], 0
    je .rows
    mov eax, 9
    xor edi, edi
    mov rsi, r13
    mov edx, 1
    mov r10d, 2
    mov r8, r12
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae fail
    mov [mapped], rax
    mov eax, 3
    mov rdi, r12
    syscall
    mov rbx, [argp]
    mov rdi, [rbx + 40]
    cmp qword [argc], 5
    jb fail
    call decimal
    mov r14, rax
    mov rax, [operation]
    cmp rax, 1
    je value
    cmp rax, 5
    je smoke
    cmp r14, [row_fields]
    jae fail
    cmp rax, 4
    je extent
    cmp qword [argc], 5
    jne fail
    imul r14, 8
    mov rsi, [mapped]
    add rsi, r14
    mov rax, [rsi]
    mov rcx, 1
.scan:
    cmp rcx, [row_count]
    jae print_integer
    add rsi, [row_bytes]
    cmp qword [operation], 2
    jne .maximum
    cmp rax, [rsi]
    jne fail
    jmp .next
.maximum:
    cmp rax, [rsi]
    cmovl rax, [rsi]
.next:
    inc rcx
    jmp .scan
.rows:
    cmp qword [argc], 4
    jne fail
    mov rax, [row_count]
    jmp print_integer

value:
    cmp qword [argc], 6
    jne fail
    cmp r14, [row_count]
    jae fail
    mov rdi, [rbx + 48]
    call decimal
    cmp rax, [row_fields]
    jae fail
    imul r14, [row_bytes]
    add r14, [mapped]
    mov rax, [r14 + rax * 8]
    jmp print_integer

extent:
    cmp qword [argc], 6
    jne fail
    mov rdi, [rbx + 48]
    call decimal
    cmp rax, [row_fields]
    jae fail
    imul r15, rax, 8
    imul r14, 8
    mov rsi, [mapped]
    xor ecx, ecx
    xor eax, eax
.scan:
    cmp rcx, [row_count]
    jae print_integer
    mov rdx, [rsi + r14]
    test rdx, rdx
    js fail
    mov rdi, [rsi + r15]
    test rdi, rdi
    js fail
    add rdx, rdi
    jo fail
    cmp rax, rdx
    cmovl rax, rdx
    add rsi, [row_bytes]
    inc rcx
    jmp .scan

smoke:
    cmp qword [argc], 5
    jne fail
    mov rsi, [mapped]
    xor ecx, ecx
    mov rax, -1
.scan:
    cmp rcx, [row_count]
    jae .done
    cmp rcx, r14
    ja .done
    cmp qword [rsi], 0
    cmove rax, rcx
    add rsi, [row_bytes]
    inc rcx
    jmp .scan
.done:
    test rax, rax
    js fail
    jmp print_integer

write_step:
    cmp qword [argc], 4
    jne fail
    mov rdi, [rsp + 32]
    call decimal
    test rax, rax
    jz fail
    mov [step_value], rax
    mov rdi, [rsp + 24]
    mov eax, 2
    mov esi, 577
    mov edx, 420
    syscall
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    mov eax, 1
    lea rsi, [step_value]
    mov edx, 8
    syscall
    cmp rax, 8
    jne fail
    mov eax, 3
    mov rdi, r12
    syscall
    test rax, rax
    js fail
    jmp success

equal:
    mov al, [rdi]
    cmp al, [rsi]
    jne .no
    test al, al
    jz .yes
    inc rdi
    inc rsi
    jmp equal
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

decimal:
    xor eax, eax
    cmp byte [rdi], 0
    je fail
.digit:
    movzx edx, byte [rdi]
    test dl, dl
    jz .done
    sub edx, '0'
    cmp edx, 9
    ja fail
    imul rax, 10
    jo fail
    add rax, rdx
    jo fail
    inc rdi
    jmp .digit
.done:
    ret

print_integer:
    lea rsi, [number_buffer + 31]
    mov byte [rsi], 10
    mov ecx, 1
    xor r9d, r9d
    test rax, rax
    jns .positive
    mov r9d, 1
    neg rax
.positive:
    mov r8d, 10
.digit:
    xor edx, edx
    div r8
    add dl, '0'
    dec rsi
    mov [rsi], dl
    inc ecx
    test rax, rax
    jnz .digit
    test r9d, r9d
    jz .write
    dec rsi
    mov byte [rsi], '-'
    inc ecx
.write:
    mov edx, ecx
    mov eax, 1
    mov edi, 1
    syscall
success:
    mov eax, 231
    xor edi, edi
    syscall
fail:
    mov eax, 1
    mov edi, 2
    lea rsi, [error_msg]
    mov edx, error_len
    syscall
    mov eax, 231
    mov edi, 2
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
