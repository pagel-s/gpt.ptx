; byte_tokens: raw bytes <-> flat little-endian int32 token IDs, using Linux
; x86-64 syscalls only. Every input byte is one token in [0,255]. This is a
; reversible byte tokenizer, not GPT-2/BPE or a Unicode code-point tokenizer.
;
; Usage: byte_tokens encode|decode|decode-i64 INPUT OUTPUT ('-' = stdin/stdout)
; Exit: 0 success, 1 I/O error, 2 usage/same-file error, 3 malformed token stream.
; Streaming buffers bound memory regardless of file size. Decoder carries up to
; seven bytes between reads; all reads/writes handle EINTR and short progress.

bits 64
default rel
global _start

%define INPUT_BYTES 65536
%define EINTR 4
%define S_IFMT 0xf000
%define S_IFREG 0x8000

section .rodata
    encode_name db 'encode', 0
    decode_name db 'decode', 0
    decode_i64_name db 'decode-i64', 0
    usage_msg db 'Usage: byte_tokens encode|decode|decode-i64 INPUT OUTPUT (- means stdin/stdout)', 10
    usage_len equ $ - usage_msg
    io_msg db 'byte_tokens: input/output error', 10
    io_len equ $ - io_msg
    same_msg db 'byte_tokens: input and output are the same file', 10
    same_len equ $ - same_msg
    invalid_msg db 'byte_tokens: malformed token stream (IDs must be 0..255; complete int32/int64 values)', 10
    invalid_len equ $ - invalid_msg

section .bss
    in_buffer resb INPUT_BYTES
    out_buffer resb INPUT_BYTES * 4
    input_stat resb 144
    output_stat resb 144
    input_named resb 1
    output_named resb 1

section .text
_start:
    cld
    cmp qword [rsp], 4
    jne usage_error
    mov rdi, [rsp + 16]
    lea rsi, [encode_name]
    call arg_equals
    xor r14d, r14d                     ; encode = 0
    test eax, eax
    jnz .mode_ready
    mov rdi, [rsp + 16]
    lea rsi, [decode_name]
    call arg_equals
    test eax, eax
    jz .try_i64
    mov r14d, 2                        ; decode int32, log2(token bytes) = 2
    jmp .mode_ready
.try_i64:
    mov rdi, [rsp + 16]
    lea rsi, [decode_i64_name]
    call arg_equals
    test eax, eax
    jz usage_error
    mov r14d, 3                        ; decode int64, log2(token bytes) = 3
.mode_ready:
    xor r12d, r12d                     ; stdin
    mov rdi, [rsp + 24]
    cmp byte [rdi], '-'
    jne .open_input
    cmp byte [rdi + 1], 0
    je .input_ready
.open_input:
    xor esi, esi                       ; O_RDONLY
    xor edx, edx
.open_input_retry:
    mov eax, 2                         ; open
    syscall
    cmp rax, -EINTR
    je .open_input_retry
    test rax, rax
    js io_error
    mov r12, rax
    mov byte [input_named], 1
.input_ready:
    mov r13d, 1                        ; stdout
    mov rdi, [rsp + 32]
    cmp byte [rdi], '-'
    jne .open_output
    cmp byte [rdi + 1], 0
    je .output_ready
.open_output:
    mov esi, 65                        ; O_WRONLY | O_CREAT; truncate AFTER inode check
    mov edx, 420                       ; 0644, subject to umask
.open_output_retry:
    mov eax, 2
    syscall
    cmp rax, -EINTR
    je .open_output_retry
    test rax, rax
    js io_error
    mov r13, rax
    mov byte [output_named], 1
.output_ready:
    mov rdi, r12
    lea rsi, [input_stat]
    call fstat_checked
    mov rdi, r13
    lea rsi, [output_stat]
    call fstat_checked
    mov eax, [output_stat + 24]         ; Linux x86-64 struct stat.st_mode
    and eax, S_IFMT
    cmp eax, S_IFREG
    jne .stream_ready
    mov rax, [input_stat]              ; st_dev, st_ino: catch hardlinks/symlinks too
    cmp rax, [output_stat]
    jne .truncate_output
    mov rax, [input_stat + 8]
    cmp rax, [output_stat + 8]
    je same_file_error
.truncate_output:
    cmp byte [output_named], 0
    je .stream_ready                   ; never truncate inherited stdout
    mov rdi, r13
    xor esi, esi
.truncate_retry:
    mov eax, 77                        ; ftruncate
    syscall
    cmp rax, -EINTR
    je .truncate_retry
    test rax, rax
    js io_error
.stream_ready:
    xor r15d, r15d                     ; decoder's partial-token byte count
    mov ebx, 1
    mov rcx, r14
    shl rbx, cl                        ; decoder token width, 4 or 8 bytes
    lea rbp, [rbx - 1]                 ; trailing-byte mask
    test r14d, r14d
    jnz decode_read

encode_read:
    mov rdi, r12
    lea rsi, [in_buffer]
    mov edx, INPUT_BYTES
    call read_checked
    test rax, rax
    jz finish
    mov r8, rax
    xor ecx, ecx
    lea rsi, [in_buffer]
    lea rdi, [out_buffer]
.convert:
    movzx eax, byte [rsi + rcx]
    mov dword [rdi + rcx * 4], eax      ; x86 stores little-endian
    inc rcx
    cmp rcx, r8
    jb .convert
    lea rdx, [r8 * 4]
    mov rsi, rdi
    mov rdi, r13
    call write_all
    jmp encode_read

decode_read:
    mov rdi, r12
    lea rsi, [in_buffer]
    add rsi, r15
    mov edx, INPUT_BYTES
    sub rdx, r15
    call read_checked
    test rax, rax
    jnz .have_bytes
    test r15, r15
    jnz malformed_error                ; EOF inside a token
    jmp finish
.have_bytes:
    add rax, r15
    mov r15, rax
    and r15, rbp                       ; trailing bytes to carry
    sub rax, r15
    mov r8, rax                        ; complete byte count
    xor ecx, ecx
    xor edx, edx
    lea rsi, [in_buffer]
    lea rdi, [out_buffer]
    test r8, r8
    jz .carry
.convert:
    mov eax, [rsi + rcx]
    cmp eax, 255                       ; unsigned also rejects negative IDs
    ja malformed_error
    cmp r14d, 3
    jne .valid_token
    cmp dword [rsi + rcx + 4], 0       ; upper half of int64 must also be zero
    jne malformed_error
.valid_token:
    mov [rdi + rdx], al
    inc rdx
    add rcx, rbx
    cmp rcx, r8
    jb .convert
    mov rsi, rdi
    mov rdi, r13
    call write_all
.carry:
    lea rsi, [in_buffer]
    add rsi, r8
    lea rdi, [in_buffer]
    mov rcx, r15
    rep movsb
    jmp decode_read

finish:
    cmp byte [input_named], 0
    je .close_output
    mov rdi, r12
    mov eax, 3                         ; close: Linux releases fd even on EINTR
    syscall
    test rax, rax
    js io_error
.close_output:
    cmp byte [output_named], 0
    je .success
    mov rdi, r13
    mov eax, 3                         ; catch delayed write errors
    syscall
    test rax, rax
    js io_error
.success:
    xor edi, edi
    jmp exit_now

; Return eax=1 when the zero-terminated strings in rdi/rsi are identical.
arg_equals:
    mov al, [rdi]
    cmp al, [rsi]
    jne .different
    inc rdi
    inc rsi
    test al, al
    jnz arg_equals
    mov eax, 1
    ret
.different:
    xor eax, eax
    ret

fstat_checked:
    mov eax, 5
    syscall
    cmp rax, -EINTR
    je fstat_checked
    test rax, rax
    js io_error
    ret

read_checked:
    xor eax, eax
    syscall
    cmp rax, -EINTR
    je read_checked
    test rax, rax
    js io_error
    ret

; rdi=fd, rsi=buffer, rdx=bytes. Preserve r8/r12-r15, used by stream loops.
write_all:
    test rdx, rdx
    jz .done
.retry:
    mov eax, 1
    syscall
    cmp rax, -EINTR
    je .retry
    test rax, rax
    jle io_error                       ; zero progress is an error, not a busy loop
    add rsi, rax
    sub rdx, rax
    jnz .retry
.done:
    ret

usage_error:
    lea rsi, [usage_msg]
    mov edx, usage_len
    mov ebx, 2
    jmp report_error
same_file_error:
    lea rsi, [same_msg]
    mov edx, same_len
    mov ebx, 2
    jmp report_error
malformed_error:
    lea rsi, [invalid_msg]
    mov edx, invalid_len
    mov ebx, 3
    jmp report_error
io_error:
    lea rsi, [io_msg]
    mov edx, io_len
    mov ebx, 1
report_error:
    mov edi, 2
.retry:
    mov eax, 1
    syscall
    cmp rax, -EINTR
    je .retry
    test rax, rax
    jle .exit
    add rsi, rax
    sub rdx, rax
    jnz .retry
.exit:
    mov edi, ebx
exit_now:
    mov eax, 231                       ; exit_group
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
