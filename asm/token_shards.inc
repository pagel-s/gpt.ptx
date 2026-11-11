; Reusable Linux x86-64 syscall-only reader for concatenated flat LE-int32 shards.
; Include once for layout; emit TOKEN_SHARDS_IMPLEMENTATION once in .text.
; All functions preserve SysV callee-saved registers and return 0 or -errno.
; IDs outside [0,vocab) return -ERANGE; malformed sizes/arguments return -EINVAL.
%ifndef TOKEN_SHARDS_INC
%define TOKEN_SHARDS_INC
%define TS_MAX_SHARDS 16
%define TS_COUNT 0
%define TS_VOCAB 8
%define TS_TOTAL 16
%define TS_FDS 24
%define TS_CUM (TS_FDS + TS_MAX_SHARDS * 8)
%define TS_STATE_BYTES (TS_CUM + (TS_MAX_SHARDS + 1) * 8)

%macro TOKEN_SHARDS_IMPLEMENTATION 0
; rdi=zeroed state, rsi=256-byte NUL-padded paths, rdx=count, rcx=vocab.
; Shards stay open until token_shards_close. A failed open closes prior shards.
token_shards_open:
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
    mov qword [r12 + TS_COUNT], 0
    cmp r14, 1
    jb .invalid
    cmp r14, TS_MAX_SHARDS
    ja .invalid
    cmp r15, 1
    jb .invalid
    cmp r15, 0x7fffffff
    ja .invalid
    mov [r12 + TS_VOCAB], r15
    mov qword [r12 + TS_CUM], 0
    xor ebx, ebx
    xor ebp, ebp
.next:
    mov rax, rbx
    shl rax, 8
    lea rdi, [r13 + rax]
    cmp byte [rdi], 0
    je .invalid
    xor ecx, ecx
.path_end:
    cmp byte [rdi + rcx], 0
    je .path_ready
    inc ecx
    cmp ecx, 256
    jb .path_end
    jmp .invalid
.path_ready:
    xor esi, esi
    xor edx, edx
.open:
    mov eax, 2
    syscall
    cmp rax, -4
    je .open
    test rax, rax
    js .error
    mov [r12 + TS_FDS + rbx * 8], rax
    inc qword [r12 + TS_COUNT]
    mov rdi, rax
    xor esi, esi
    mov edx, 2                         ; SEEK_END
.size:
    mov eax, 8
    syscall
    cmp rax, -4
    je .size
    test rax, rax
    js .error
    jz .invalid
    test rax, 3
    jnz .invalid
    shr rax, 2
    add rbp, rax
    jc .invalid
    js .invalid
    mov [r12 + TS_CUM + rbx * 8 + 8], rbp
    inc rbx
    cmp rbx, r14
    jb .next
    mov [r12 + TS_TOTAL], rbp
    xor eax, eax
    jmp .return
.invalid:
    mov rax, -22
.error:
    push rax
    mov rdi, r12
    call token_shards_close
    pop rax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; rdi=state, rsi=destination, rdx=token count, rcx=global token offset.
; Reads across any number of shard/stream boundaries. Every consumed ID is
; validated; no modulo reduction of IDs. Offset itself wraps over the stream.
token_shards_read:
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
    cmp qword [r12 + TS_COUNT], 1
    jb .invalid
    cmp qword [r12 + TS_COUNT], TS_MAX_SHARDS
    ja .invalid
    cmp qword [r12 + TS_TOTAL], 0
    jle .invalid
    test r15, r15
    js .invalid
    test r14, r14
    js .invalid
    mov rax, r14
    shr rax, 61
    jnz .invalid
    lea rax, [r14 * 4]
    add rax, r13
    jc .invalid
    mov rax, r15
    xor edx, edx
    div qword [r12 + TS_TOTAL]
    mov r15, rdx
.next:
    test r14, r14
    jz .success
    xor r8d, r8d
.find:
    cmp r15, [r12 + TS_CUM + r8 * 8 + 8]
    jb .found
    inc r8
    cmp r8, [r12 + TS_COUNT]
    jb .find
    jmp .invalid
.found:
    mov rbx, [r12 + TS_CUM + r8 * 8 + 8]
    sub rbx, r15
    cmp rbx, r14
    cmova rbx, r14
    mov eax, 262144                    ; bound each contiguous pread to 1 MiB
    cmp rbx, rax
    cmova rbx, rax
    lea rbp, [rbx * 4]
    mov r10, r15
    sub r10, [r12 + TS_CUM + r8 * 8]
    shl r10, 2
    mov rsi, r13
.pread:
    mov rdi, [r12 + TS_FDS + r8 * 8]
    mov rdx, rbp
    mov eax, 17
    syscall
    cmp rax, -4
    je .pread
    test rax, rax
    js .return
    jz .short_eof
    add rsi, rax
    add r10, rax
    sub rbp, rax
    jnz .pread
    xor ecx, ecx
.validate:
    mov eax, [r13 + rcx * 4]
    cmp rax, [r12 + TS_VOCAB]
    jae .bad_token
    inc rcx
    cmp rcx, rbx
    jb .validate
    lea r13, [r13 + rbx * 4]
    sub r14, rbx
    add r15, rbx
    cmp r15, [r12 + TS_TOTAL]
    jb .next
    xor r15d, r15d
    jmp .next
.bad_token:
    mov rax, -34
    jmp .return
.short_eof:
    mov rax, -5                        ; file changed/truncated since opening
    jmp .return
.invalid:
    mov rax, -22
    jmp .return
.success:
    xor eax, eax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; rdi=current cursor, rsi=stride, rdx=total. No overflow even near INT64_MAX.
token_shards_next_cursor:
    mov r8, rdx
    mov rax, rdi
    xor edx, edx
    div r8
    mov rcx, rdx
    mov rax, rsi
    xor edx, edx
    div r8
    sub r8, rcx
    cmp rdx, r8
    jb .sum
    mov rax, rdx
    sub rax, r8
    ret
.sum:
    lea rax, [rcx + rdx]
    ret

; rdi=state; Linux close consumes the descriptor even when interrupted.
token_shards_close:
    push rbx
    push r12
    push r13
    mov r12, rdi
    xor ebx, ebx
    xor r13d, r13d
.next:
    cmp rbx, [r12 + TS_COUNT]
    jae .done
    mov rdi, [r12 + TS_FDS + rbx * 8]
    mov eax, 3
    syscall
    test rax, rax
    jns .closed
    mov r13, rax
.closed:
    inc rbx
    jmp .next
.done:
    mov qword [r12 + TS_COUNT], 0
    mov rax, r13
    pop r13
    pop r12
    pop rbx
    ret

; rdi=fd, rsi=bytes, rdx=count. Return0 or -errno; zero progress is -EIO.
token_shards_write_all:
    test rdx, rdx
    jz .done
.write:
    mov eax, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    js .return
    jz .no_progress
    add rsi, rax
    sub rdx, rax
    jnz .write
.done:
    xor eax, eax
.return:
    ret
.no_progress:
    mov rax, -5
    ret
%endmacro
%endif
