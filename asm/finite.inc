; IEEE-754 binary32 validity guards shared by native runtime and CPU tests.
; Return eax=0 on success, -22 on invalid; preserve SysV callee-saved registers.
%ifndef FINITE_INC
%define FINITE_INC
%macro FINITE_IMPLEMENTATION 0
; eax=raw scalar f32 bits. Loss must be finite and >=0; either signed zero is OK.
f32_loss_bits:
    mov edx, eax
    and edx, 0x7fffffff
    cmp edx, 0x7f800000
    jae f32_invalid
    test eax, 0x80000000
    jz f32_valid
    test edx, edx
    jnz f32_invalid
    jmp f32_valid

; eax=raw bits AFTER multiplying loss by the trace scale. CVTTSS2SI requires
; 0 <= value < 2^63; otherwise print_uint would print its INT64_MIN sentinel.
f32_trace_bits:
    mov edx, eax
    and edx, 0x7fffffff
    cmp edx, 0x5f000000                 ; exactly 2^63 as binary32
    jae f32_invalid
    jmp f32_loss_bits

; rdi=logits, rsi=float count. Negative finite logits are valid; NaN/Inf are not.
f32_logits:
    test rsi, rsi
    jz f32_valid
.next:
    mov eax, [rdi]
    and eax, 0x7f800000
    cmp eax, 0x7f800000
    je f32_invalid
    add rdi, 4
    dec rsi
    jnz .next
f32_valid:
    xor eax, eax
    ret
f32_invalid:
    mov eax, -22
    ret
%endmacro
%endif
