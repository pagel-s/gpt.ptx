; Deterministic dense embedding gradient: dst[ids[t],d] += src[t,d].
; The caller zeroes dst once per optimizer step; duplicate tokens accumulate
; in increasing token order across successive microbatch calls.
%ifndef TOKEN_EMBEDDING_SCATTER_INC
%define TOKEN_EMBEDDING_SCATTER_INC
%macro TOKEN_EMBEDDING_SCATTER_IMPLEMENTATION 0
; rdi=dst[vocab,dim] f32, rsi=src[rows,dim] f32, rdx=ids[rows] i32,
; rcx=rows, r8=dim, r9=vocab. Return0 or -22, preserve SysV callee-saved regs.
token_embedding_scatter:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov r15, rcx
    mov rbx, r8
    mov rbp, r9
    test rbx, rbx
    jle .invalid
    test rbp, rbp
    jle .invalid
    test r15, r15
    js .invalid
    jz .done
    ; Validate the entire ID vector before mutating any destination row.
    xor ecx, ecx
.validate:
    mov eax, [r14 + rcx * 4]
    cmp rax, rbp
    jae .invalid
    inc rcx
    cmp rcx, r15
    jb .validate
    xor r10d, r10d
.row:
    mov eax, [r14 + r10 * 4]
    imul rax, rbx
    lea rdi, [r12 + rax * 4]
    xor ecx, ecx
.column:
    movss xmm0, [r13 + rcx * 4]
    addss xmm0, [rdi + rcx * 4]
    movss [rdi + rcx * 4], xmm0
    inc rcx
    cmp rcx, rbx
    jb .column
    lea r13, [r13 + rbx * 4]
    inc r10
    cmp r10, r15
    jb .row
.done:
    xor eax, eax
    jmp .return
.invalid:
    mov eax, -22
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro
%endif
