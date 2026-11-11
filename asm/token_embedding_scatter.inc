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
    ; SSE2 is part of the x86-64 baseline. Preserve token order while adding
    ; independent columns together, with the original scalar tail below.
    mov r11, rbx
    and r11, -16
    ; Overlapping source/destination storage keeps sequential scalar behavior.
    mov rax, rbp
    imul rax, rbx
    lea rax, [r12 + rax * 4]
    cmp r13, rax
    jae .vector_ready
    mov rax, r15
    imul rax, rbx
    lea rax, [r13 + rax * 4]
    cmp r12, rax
    jae .vector_ready
    xor r11d, r11d
.vector_ready:
    xor r10d, r10d
.row:
    mov eax, [r14 + r10 * 4]
    imul rax, rbx
    lea rdi, [r12 + rax * 4]
    xor ecx, ecx
.vector:
    cmp rcx, r11
    jae .column
    movups xmm0, [r13 + rcx * 4]
    movups xmm1, [r13 + rcx * 4 + 16]
    movups xmm2, [r13 + rcx * 4 + 32]
    movups xmm3, [r13 + rcx * 4 + 48]
    movups xmm4, [rdi + rcx * 4]
    movups xmm5, [rdi + rcx * 4 + 16]
    movups xmm6, [rdi + rcx * 4 + 32]
    movups xmm7, [rdi + rcx * 4 + 48]
    addps xmm0, xmm4
    addps xmm1, xmm5
    addps xmm2, xmm6
    addps xmm3, xmm7
    movups [rdi + rcx * 4], xmm0
    movups [rdi + rcx * 4 + 16], xmm1
    movups [rdi + rcx * 4 + 32], xmm2
    movups [rdi + rcx * 4 + 48], xmm3
    add rcx, 16
    jmp .vector
.column:
    cmp rcx, rbx
    jae .row_done
    movss xmm0, [r13 + rcx * 4]
    addss xmm0, [rdi + rcx * 4]
    movss [rdi + rcx * 4], xmm0
    inc rcx
    cmp rcx, rbx
    jb .column
.row_done:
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
