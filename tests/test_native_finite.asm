bits 64
default rel
%include "native_finite.inc"
global _start
section .rodata
    ; Raw IEEE-754 values, followed by expected scalar loss validity (0 or -22).
    loss_cases dd 0x00000000, 0, 0x80000000, 0, 0x00000001, 0
               dd 0x3f800000, 0, 0x7f7fffff, 0
               dd 0xbf800000, -22, 0x80000001, -22
               dd 0x7f800000, -22, 0xff800000, -22
               dd 0x7fc00000, -22, 0x7f800001, -22, 0xffc00000, -22
    loss_end:
    trace_cases dd 0, 0, 0x80000000, 0, 0x5effffff, 0
                dd 0x5f000000, -22, 0x5f000001, -22, 0xbf800000, -22
                dd 0x7f800000, -22, 0x7fc00000, -22
    trace_end:
    finite_logits dd 0, 0x80000000, 0xbf800000, 0x3f800000, 0x7f7fffff, 0xff7fffff
    invalid_logits dd 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffc00000
section .text
_start:
    lea r12, [loss_cases]
.loss:
    mov eax, [r12]
    call native_f32_loss_bits
    cmp eax, [r12 + 4]
    jne fail
    add r12, 8
    lea rax, [loss_end]
    cmp r12, rax
    jb .loss
    lea r12, [trace_cases]
.trace:
    mov eax, [r12]
    call native_f32_trace_bits
    cmp eax, [r12 + 4]
    jne fail
    add r12, 8
    lea rax, [trace_end]
    cmp r12, rax
    jb .trace
    lea rdi, [finite_logits]
    mov esi, 6
    call native_f32_logits
    test eax, eax
    jnz fail
    lea r12, [invalid_logits]
    mov r13d, 5
.invalid:
    mov rdi, r12
    mov esi, 1
    call native_f32_logits
    cmp eax, -22
    jne fail
    add r12, 4
    dec r13
    jnz .invalid
    lea rdi, [finite_logits]             ; invalid value after a valid prefix
    mov esi, 7
    call native_f32_logits
    cmp eax, -22
    jne fail
    xor edi, edi
    jmp exit
fail:
    mov edi, 1
exit:
    mov eax, 231
    syscall
NATIVE_FINITE_IMPLEMENTATION
section .note.GNU-stack noalloc noexec nowrite progbits
