; Build the sparse AdamW initial parameter image using only raw Linux syscalls.
; argv: OUTPUT ADAMW_PLAN WTE_SEED RESID_SEED X0_SEED [SEED], default seed=42.
; Kind 0/1 copy the complete WTE seed; 10/11 copy real lambda seeds; 12/13/14
; remain zero. Kind 9 uses xorshift64*: x ^= x>>12; x ^= x<<25; x ^= x>>27;
; state=x; word=x*2685821657736338717 modulo 2^64. In plan-row/value order,
; f32(int32((word>>40)-8388608)) * f32(0.02 / 16777216) yields [-0.01,0.01).
; Seeds are positive signed-i64 decimal integers. No model-parity claim is made
; for this deliberately small, reproducible value-embedding initialization.
bits 64
default rel

%define PLAN_BYTES 104
%define CHUNK_BYTES 65536

section .rodata
    usage db "usage: native_init OUTPUT ADAMW_PLAN WTE_SEED RESID_SEED X0_SEED [SEED]", 10
    usage_len equ $ - usage
    msg_input db "native_init: missing, empty, unaligned, or nonfinite seed input", 10
    msg_input_len equ $ - msg_input
    msg_plan db "native_init: invalid plan kind, dimensions, parameter bounds, or overlapping extents", 10
    msg_plan_len equ $ - msg_plan
    msg_alias db "native_init: output aliases a plan or seed input", 10
    msg_alias_len equ $ - msg_alias
    msg_output db "native_init: output write failed", 10
    msg_output_len equ $ - msg_output
    uniform_scale dd 0x30a3d70a ; f32(0.02 / 2^24)

section .bss
    align 8
    args resq 1
    input_fds resq 4         ; plan, WTE, residual lambdas, x0 lambdas
    input_sizes resq 4
    plan_ptr resq 1
    plan_rows resq 1
    image_bytes resq 1
    required_kinds resq 1
    rng_state resq 1
    output_fd resq 1
    io_fd resq 1
    io_in_offset resq 1
    io_out_offset resq 1
    io_remaining resq 1
    io_chunk resq 1
    output_stat resb 144
    input_stat resb 144
    chunk resb CHUNK_BYTES

section .text
global _start
_start:
    mov [args], rsp
    mov rax, [rsp]
    cmp rax, 6
    jb invalid_args
    cmp rax, 7
    ja invalid_args
    mov qword [rng_state], 42
    cmp rax, 7
    jne .open_inputs
    mov rdi, [rsp + 56]
    call decimal
    test rax, rax
    jz invalid_args
    mov [rng_state], rax
.open_inputs:
    xor r12d, r12d
.open:
    mov rbx, [args]
    mov rdi, [rbx + 24 + r12 * 8]
    mov eax, 2
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js invalid_input
    mov [input_fds + r12 * 8], rax
    mov rdi, rax
    mov eax, 8
    xor esi, esi
    mov edx, 2
    syscall
    test rax, rax
    jle invalid_input
    test al, 3
    jnz invalid_input
    mov [input_sizes + r12 * 8], rax
    inc r12
    cmp r12, 4
    jb .open
    mov rax, [input_sizes]
    xor edx, edx
    mov ecx, PLAN_BYTES
    div rcx
    test rdx, rdx
    jnz invalid_plan
    cmp rax, 4096
    ja invalid_plan
    mov [plan_rows], rax
    mov eax, 9
    xor edi, edi
    mov rsi, [input_sizes]
    mov edx, 1
    mov r10d, 2
    mov r8, [input_fds]
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae invalid_input
    mov [plan_ptr], rax

    ; Validate every row and source before opening/truncating the destination.
    xor r12d, r12d
.plan:
    cmp r12, [plan_rows]
    jae .plan_valid
    imul r13, r12, PLAN_BYTES
    add r13, [plan_ptr]
    mov rax, [r13 + 5 * 8]
    test rax, rax
    js invalid_plan
    test al, 3
    jnz invalid_plan
    mov r14, rax              ; start byte offset
    mov rax, [r13 + 9 * 8]
    test rax, rax
    jle invalid_plan
    mov r15, rax              ; parameter values
    mov rcx, [r13 + 10 * 8]
    test rcx, rcx
    jle invalid_plan
    mov rdx, [r13 + 11 * 8]
    test rdx, rdx
    jle invalid_plan
    imul rcx, rdx
    jo invalid_plan
    cmp rcx, r15
    jne invalid_plan
    imul r15, 4
    jo invalid_plan
    mov rax, r14
    add rax, r15
    jo invalid_plan
    cmp rax, [image_bytes]
    jle .extent
    mov [image_bytes], rax
.extent:
    xor ecx, ecx
.overlap:
    cmp rcx, r12
    jae .kind
    imul rdx, rcx, PLAN_BYTES
    add rdx, [plan_ptr]
    mov rax, [rdx + 9 * 8]
    imul rax, 4
    add rax, [rdx + 5 * 8]
    cmp r14, rax
    jae .next_overlap
    mov rax, r14
    add rax, r15
    cmp [rdx + 5 * 8], rax
    jb invalid_plan
.next_overlap:
    inc rcx
    jmp .overlap
.kind:
    mov rax, [r13 + 3 * 8]
    cmp rax, 0
    je .wte
    cmp rax, 1
    je .head
    cmp rax, 9
    je .ve
    cmp rax, 10
    je .resid
    cmp rax, 11
    je .x0
    cmp rax, 12
    je .next_plan
    cmp rax, 13
    je .next_plan
    cmp rax, 14
    je .next_plan
    jmp invalid_plan
.wte:
    mov edx, 1
    jmp .head_source
.head:
    mov edx, 2
.head_source:
    cmp r15, [input_sizes + 8]
    jne invalid_input
    jmp .unique_kind
.resid:
    mov edx, 4
    cmp r15, [input_sizes + 16]
    jne invalid_input
    jmp .unique_kind
.x0:
    mov edx, 8
    cmp r15, [input_sizes + 24]
    jne invalid_input
.unique_kind:
    test [required_kinds], rdx
    jnz invalid_plan
    or [required_kinds], rdx
    jmp .next_plan
.ve:
    mov rdi, [r13 + 4 * 8]
    test rdi, rdi
    js invalid_plan
    xor ecx, ecx
.ve_unique:
    cmp rcx, r12
    jae .next_plan
    imul rdx, rcx, PLAN_BYTES
    add rdx, [plan_ptr]
    cmp qword [rdx + 3 * 8], 9
    jne .ve_next
    cmp rdi, [rdx + 4 * 8]
    je invalid_plan
.ve_next:
    inc rcx
    jmp .ve_unique
.next_plan:
    inc r12
    jmp .plan
.plan_valid:
    cmp qword [required_kinds], 15
    jne invalid_plan

    mov r12d, 1
.finite_seed:
    mov rax, [input_fds + r12 * 8]
    mov [io_fd], rax
    mov rax, [input_sizes + r12 * 8]
    mov [io_remaining], rax
    mov qword [io_in_offset], 0
.finite_chunk:
    cmp qword [io_remaining], 0
    je .finite_done
    call read_chunk
    xor ecx, ecx
.finite_values:
    cmp rcx, [io_chunk]
    jae .finite_chunk
    mov eax, [chunk + rcx]
    and eax, 0x7f800000
    cmp eax, 0x7f800000
    je invalid_input
    add rcx, 4
    jmp .finite_values
.finite_done:
    inc r12
    cmp r12, 4
    jb .finite_seed

    ; Open without O_TRUNC so inode aliases can be rejected without data loss.
    mov rbx, [args]
    mov rdi, [rbx + 16]
    mov eax, 2
    mov esi, 65
    mov edx, 420
    syscall
    test rax, rax
    js invalid_output
    mov [output_fd], rax
    mov rdi, rax
    mov eax, 5
    lea rsi, [output_stat]
    syscall
    test rax, rax
    js invalid_output
    xor r12d, r12d
.alias:
    mov rdi, [input_fds + r12 * 8]
    mov eax, 5
    lea rsi, [input_stat]
    syscall
    test rax, rax
    js invalid_input
    mov rax, [input_stat]
    cmp rax, [output_stat]
    jne .next_alias
    mov rax, [input_stat + 8]
    cmp rax, [output_stat + 8]
    je invalid_alias
.next_alias:
    inc r12
    cmp r12, 4
    jb .alias
    mov rdi, [output_fd]
    mov eax, 77
    xor esi, esi
    syscall
    test rax, rax
    js invalid_output
    mov rdi, [output_fd]
    mov eax, 77
    mov rsi, [image_bytes]
    syscall
    test rax, rax
    js invalid_output

    xor r12d, r12d
.initialize:
    cmp r12, [plan_rows]
    jae success
    imul r13, r12, PLAN_BYTES
    add r13, [plan_ptr]
    mov rax, [r13 + 5 * 8]
    mov [io_out_offset], rax
    mov rax, [r13 + 9 * 8]
    imul rax, 4
    mov [io_remaining], rax
    mov rax, [r13 + 3 * 8]
    cmp rax, 9
    je .random
    mov ecx, 1
    cmp rax, 1
    jbe .copy
    mov ecx, 2
    cmp rax, 10
    je .copy
    mov ecx, 3
    cmp rax, 11
    jne .next
.copy:
    mov rax, [input_fds + rcx * 8]
    mov [io_fd], rax
    mov qword [io_in_offset], 0
.copy_chunk:
    cmp qword [io_remaining], 0
    je .next
    call read_chunk
    call write_chunk
    jmp .copy_chunk
.random:
    cmp qword [io_remaining], 0
    je .next
    mov rax, [io_remaining]
    cmp rax, CHUNK_BYTES
    jbe .random_size
    mov eax, CHUNK_BYTES
.random_size:
    mov [io_chunk], rax
    sub [io_remaining], rax
    xor ecx, ecx
.random_value:
    cmp rcx, [io_chunk]
    jae .random_write
    mov rax, [rng_state]
    mov rdx, rax
    shr rdx, 12
    xor rax, rdx
    mov rdx, rax
    shl rdx, 25
    xor rax, rdx
    mov rdx, rax
    shr rdx, 27
    xor rax, rdx
    mov [rng_state], rax
    mov rdx, 2685821657736338717
    imul rax, rdx
    shr rax, 40
    sub eax, 8388608
    cvtsi2ss xmm0, eax
    mulss xmm0, [uniform_scale]
    movss [chunk + rcx], xmm0
    add rcx, 4
    jmp .random_value
.random_write:
    call write_chunk
    jmp .random
.next:
    inc r12
    jmp .initialize

; Read a complete aligned chunk with pread, retrying EINTR and short reads.
read_chunk:
    mov rdx, [io_remaining]
    cmp rdx, CHUNK_BYTES
    jbe .size
    mov edx, CHUNK_BYTES
.size:
    mov [io_chunk], rdx
    lea rsi, [chunk]
    mov r10, [io_in_offset]
.read:
    mov rdi, [io_fd]
    mov eax, 17
    syscall
    cmp rax, -4
    je .read
    test rax, rax
    jle invalid_input
    add rsi, rax
    add r10, rax
    sub rdx, rax
    jnz .read
    mov [io_in_offset], r10
    mov rax, [io_chunk]
    sub [io_remaining], rax
    ret

write_chunk:
    mov rdx, [io_chunk]
    lea rsi, [chunk]
    mov r10, [io_out_offset]
.write:
    mov rdi, [output_fd]
    mov eax, 18
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle invalid_output
    add rsi, rax
    add r10, rax
    sub rdx, rax
    jnz .write
    mov [io_out_offset], r10
    ret

decimal:
    xor eax, eax
    cmp byte [rdi], 0
    je invalid_args
.digit:
    movzx edx, byte [rdi]
    test dl, dl
    jz .done
    sub edx, '0'
    cmp edx, 9
    ja invalid_args
    imul rax, 10
    jo invalid_args
    add rax, rdx
    jo invalid_args
    inc rdi
    jmp .digit
.done:
    ret

success:
    mov rdi, [output_fd]
    mov eax, 3
    syscall
    test rax, rax
    js invalid_output
    xor edi, edi
    jmp exit
invalid_args:
    lea rsi, [usage]
    mov edx, usage_len
    jmp error
invalid_input:
    lea rsi, [msg_input]
    mov edx, msg_input_len
    jmp error
invalid_plan:
    lea rsi, [msg_plan]
    mov edx, msg_plan_len
    jmp error
invalid_alias:
    lea rsi, [msg_alias]
    mov edx, msg_alias_len
    jmp error
invalid_output:
    lea rsi, [msg_output]
    mov edx, msg_output_len
error:
    mov eax, 1
    mov edi, 2
    syscall
    mov edi, 2
exit:
    mov eax, 231
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
