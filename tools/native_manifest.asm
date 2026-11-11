; Native writers for the existing runtime manifest ABIs. No libc or Python.
; Paths are interpreted relative to the runtime's working directory.
bits 64
default rel

%define MAX_DEPTH 256
%define PATH_BYTES 256
%define MAX_SHARDS 16
%define BUFFER_BYTES (16 + (9 + MAX_DEPTH) * PATH_BYTES)

section .rodata
    mode_dl db "dataloader", 0
    mode_rt db "runtime", 0
    mode_gen db "generation", 0
    usage db "usage:", 10
          db "  native_manifest dataloader OUTPUT VOCAB WINDOW STRIDE CURSOR SHARD...", 10
          db "  native_manifest runtime OUTPUT DEPTH [ENTRY_PATH...]", 10
          db "  native_manifest generation OUTPUT MAX_NEW VOCAB TOP_K TEMP_MILLI SEED FLAGS PROMPT_LEN ROWS", 10
          db "dataloader: 1..16 flat little-endian int32 shards; IDs must be within VOCAB.", 10
          db "runtime: 9+DEPTH ordered paths; omitted/empty entries use compiled defaults.", 10
          db "generation: FLAGS bit0=sample, bit1=KV decode, bit2=bf16; TEMP_MILLI=1000 is 1.0.", 10
    usage_len equ $ - usage
    bad_args db "invalid arguments (numbers must be nonnegative signed 64-bit integers)", 10
    bad_args_len equ $ - bad_args
    bad_path db "path is empty, longer than 255 bytes, or cannot be read", 10
    bad_path_len equ $ - bad_path
    bad_shard db "invalid token shard: expected nonempty int32 data with 0 <= token < VOCAB", 10
    bad_shard_len equ $ - bad_shard
    bad_window db "window exceeds the combined shard token count", 10
    bad_window_len equ $ - bad_window
    bad_output db "cannot write manifest output", 10
    bad_output_len equ $ - bad_output
    thousand dd 1000.0

section .bss
    align 8
    args resq 1
    argc resq 1
    output_path resq 1
    output_size resq 1
    total_tokens resq 1
    shard_fd resq 1
    shard_remaining resq 1
    shard_index resq 1
    buffer resb BUFFER_BYTES
    token_buffer resb 65536

section .text
global _start

_start:
    mov [args], rsp
    mov rax, [rsp]
    mov [argc], rax
    cmp rax, 2
    jb show_usage
    mov rdi, [rsp + 16]
    lea rsi, [mode_dl]
    call same_string
    test eax, eax
    jnz dataloader
    mov rbx, [args]
    mov rdi, [rbx + 16]
    lea rsi, [mode_rt]
    call same_string
    test eax, eax
    jnz runtime
    mov rbx, [args]
    mov rdi, [rbx + 16]
    lea rsi, [mode_gen]
    call same_string
    test eax, eax
    jnz generation
    jmp show_usage

; rdi/rsi: NUL-terminated strings; eax=1 iff equal.
same_string:
    mov al, [rdi]
    cmp al, [rsi]
    jne .different
    test al, al
    jz .same
    inc rdi
    inc rsi
    jmp same_string
.same:
    mov eax, 1
    ret
.different:
    xor eax, eax
    ret

; Strict unsigned decimal <= INT64_MAX. Empty, signs, suffixes and overflow fail.
number:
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
    imul rax, rax, 10
    jo invalid_args
    add rax, rdx
    jo invalid_args
    inc rdi
    jmp .digit
.done:
    ret

; Copy a path into a zero-initialized 256-byte slot. Empty paths allowed here.
copy_path:
    xor ecx, ecx
.byte:
    mov al, [rdi + rcx]
    test al, al
    jz .done
    cmp ecx, PATH_BYTES - 1
    jae invalid_path
    mov [rsi + rcx], al
    inc ecx
    jmp .byte
.done:
    ret

dataloader:
    cmp qword [argc], 8
    jb invalid_args
    cmp qword [argc], 7 + MAX_SHARDS
    ja invalid_args
    mov rbx, [args]
    mov rax, [rbx + 24]
    mov [output_path], rax
    mov rax, 'D24DLMF2'
    mov [buffer], rax
    ; argv[3..6] => vocab, window, stride, initial cursor.
    mov r12, 3
.numbers:
    mov rdi, [rbx + 8 + r12 * 8]
    call number
    mov rdx, r12
    sub rdx, 2
    mov [buffer + rdx * 8], rax
    inc r12
    cmp r12, 7
    jb .numbers
    cmp qword [buffer + 8], 1
    jb invalid_args
    cmp qword [buffer + 16], 1
    jb invalid_args
    cmp qword [buffer + 24], 1
    jb invalid_args
    mov rax, [argc]
    sub rax, 7
    mov [buffer + 40], rax
    mov qword [shard_index], 0
.shard:
    mov r12, [shard_index]
    cmp r12, [buffer + 40]
    jae .validated
    mov rdi, [rbx + 64 + r12 * 8] ; argv[7 + shard_index]
    cmp byte [rdi], 0
    je invalid_path
    mov rsi, r12
    shl rsi, 8
    lea rsi, [buffer + 48 + rsi]
    call copy_path
    mov rdi, [rbx + 64 + r12 * 8]
    mov eax, 2                 ; open(path, O_RDONLY)
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js invalid_path
    mov [shard_fd], rax
    mov rdi, rax
    mov eax, 8                 ; lseek(fd, 0, SEEK_END)
    xor esi, esi
    mov edx, 2
    syscall
    test rax, rax
    jle invalid_shard
    test al, 3
    jnz invalid_shard
    mov [shard_remaining], rax
    shr rax, 2
    add [total_tokens], rax
    jo invalid_shard
    mov rdi, [shard_fd]
    mov eax, 8                 ; lseek(fd, 0, SEEK_SET)
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js invalid_shard
.read:
    mov rdx, [shard_remaining]
    test rdx, rdx
    jz .close
    cmp rdx, 65536
    jbe .read_size
    mov edx, 65536
.read_size:
    xor eax, eax               ; read(fd, token_buffer, size)
    mov rdi, [shard_fd]
    lea rsi, [token_buffer]
    syscall
    cmp rax, -4                ; EINTR
    je .read
    test rax, rax
    jle invalid_shard
    test al, 3
    jnz invalid_shard
    sub [shard_remaining], rax
    xor ecx, ecx
.tokens:
    cmp rcx, rax
    jae .read
    movsxd rdx, dword [token_buffer + rcx]
    test rdx, rdx
    js invalid_shard
    cmp rdx, [buffer + 8]
    jae invalid_shard
    add rcx, 4
    jmp .tokens
.close:
    mov eax, 3
    mov rdi, [shard_fd]
    syscall
    inc qword [shard_index]
    jmp .shard
.validated:
    mov rax, [buffer + 16]
    cmp rax, [total_tokens]
    ja invalid_window
    mov qword [output_size], 48 + MAX_SHARDS * PATH_BYTES
    jmp write_output

runtime:
    cmp qword [argc], 4
    jb invalid_args
    mov rbx, [args]
    mov rax, [rbx + 24]
    mov [output_path], rax
    mov rdi, [rbx + 32]
    call number
    test rax, rax
    jz invalid_args
    cmp rax, MAX_DEPTH
    ja invalid_args
    add rax, 9
    mov [buffer + 8], rax
    mov rdx, [argc]
    sub rdx, 4
    cmp rdx, rax
    ja invalid_args
    shl rax, 8
    add rax, 16
    mov [output_size], rax
    mov rax, 'D24RTMF1'
    mov [buffer], rax
    mov r12, 4
.entry:
    cmp r12, [argc]
    jae write_output
    mov rdi, [rbx + 8 + r12 * 8]
    mov rsi, r12
    sub rsi, 4
    shl rsi, 8
    lea rsi, [buffer + 16 + rsi]
    call copy_path
    inc r12
    jmp .entry

generation:
    cmp qword [argc], 11
    jne invalid_args
    mov rbx, [args]
    mov rax, [rbx + 24]
    mov [output_path], rax
    mov rax, 'D24GENM3'
    mov [buffer], rax
    mov r12, 3
.numbers:
    mov rdi, [rbx + 8 + r12 * 8]
    call number
    mov rdx, r12
    sub rdx, 2
    mov [buffer + rdx * 8], rax
    inc r12
    cmp r12, 11
    jb .numbers
    cmp qword [buffer + 8], 1   ; max_new
    jb invalid_args
    cmp qword [buffer + 16], 1  ; vocab
    jb invalid_args
    cmp qword [buffer + 24], 1  ; top_k
    jb invalid_args
    cmp qword [buffer + 24], 64
    ja invalid_args
    cmp qword [buffer + 32], 1  ; temperature milli-units -> f32 bits
    jb invalid_args
    cvtsi2ss xmm0, qword [buffer + 32]
    divss xmm0, [thousand]
    movd eax, xmm0
    mov [buffer + 32], rax
    cmp qword [buffer + 48], 7  ; flags
    ja invalid_args
    test qword [buffer + 48], 1
    jnz .sample
    mov qword [buffer + 24], 1
.sample:
    test qword [buffer + 48], 2
    jnz .decode
    test qword [buffer + 48], 4
    jnz invalid_args
    jmp .ready
.decode:
    cmp qword [buffer + 56], 1
    jb invalid_args
    mov rax, [buffer + 56]
    add rax, [buffer + 8]
    jo invalid_args
    cmp rax, [buffer + 64]      ; argv[10] = compiled bounded rows
    ja invalid_args
.ready:
    mov qword [output_size], 64
    jmp write_output

write_output:
    mov rdi, [output_path]
    cmp byte [rdi], 0
    je invalid_output
    mov eax, 2                 ; open(output, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov esi, 577
    mov edx, 420
    syscall
    test rax, rax
    js invalid_output
    mov r12, rax
    lea r13, [buffer]
    mov r14, [output_size]
.write:
    mov eax, 1
    mov rdi, r12
    mov rsi, r13
    mov rdx, r14
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle invalid_output
    add r13, rax
    sub r14, rax
    jnz .write
    mov eax, 3
    mov rdi, r12
    syscall
    test rax, rax
    js invalid_output
    xor edi, edi
    jmp exit

show_usage:
    lea rsi, [usage]
    mov edx, usage_len
    jmp error
invalid_args:
    lea rsi, [bad_args]
    mov edx, bad_args_len
    jmp error
invalid_path:
    lea rsi, [bad_path]
    mov edx, bad_path_len
    jmp error
invalid_shard:
    lea rsi, [bad_shard]
    mov edx, bad_shard_len
    jmp error
invalid_window:
    lea rsi, [bad_window]
    mov edx, bad_window_len
    jmp error
invalid_output:
    lea rsi, [bad_output]
    mov edx, bad_output_len
error:
    mov eax, 1
    mov edi, 2
    syscall
    mov edi, 2
exit:
    mov eax, 231
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
