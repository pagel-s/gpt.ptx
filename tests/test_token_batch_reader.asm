%include "sys.inc"

extern sys_exit
extern sys_open
extern sys_read
extern sys_write
extern sys_close
extern sys_print

%define SEQ_LEN 4
%define STEPS 3
%define STREAM_TOKENS (STEPS * SEQ_LEN + 1)
%define OUT_TOKENS (STEPS * SEQ_LEN)
%define STREAM_BYTES (STREAM_TOKENS * 4)
%define OUT_BYTES (OUT_TOKENS * 4)

section .data
    msg_ok db "Token batch reader test passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Token batch reader test failed", 10
    msg_fail_len equ $ - msg_fail

    shard_file db "tests/token_batches/shard_i32.bin", 0
    tokens_out_file db "tests/token_batches/tokens_out.bin", 0
    targets_out_file db "tests/token_batches/targets_out.bin", 0

section .bss
    fd resq 1
    stream_buf resb STREAM_BYTES
    tokens_out resb OUT_BYTES
    targets_out resb OUT_BYTES

section .text
global _start

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [fd]
    call sys_close
%endmacro

_start:
    mov rdi, shard_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [stream_buf]
    mov rdx, STREAM_BYTES
    call sys_read
    cmp rax, STREAM_BYTES
    jne fail

    mov rdi, [fd]
    call sys_close

    xor rcx, rcx
.copy_loop:
    cmp rcx, OUT_TOKENS
    jge .write_outputs

    mov eax, [stream_buf + rcx * 4]
    mov [tokens_out + rcx * 4], eax
    mov eax, [stream_buf + rcx * 4 + 4]
    mov [targets_out + rcx * 4], eax

    inc rcx
    jmp .copy_loop

.write_outputs:
    WRITE_OUTPUT tokens_out_file, tokens_out, OUT_BYTES
    WRITE_OUTPUT targets_out_file, targets_out, OUT_BYTES

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    xor rdi, rdi
    call sys_exit

fail:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, 1
    call sys_exit
