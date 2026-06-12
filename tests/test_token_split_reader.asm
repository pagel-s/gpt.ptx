%include "sys.inc"

extern sys_exit
extern sys_open
extern sys_read
extern sys_write
extern sys_close
extern sys_print

%define SEQ_LEN 4
%define TRAIN_STEPS 3
%define VAL_STEPS 2
%define TRAIN_STREAM_TOKENS (TRAIN_STEPS * SEQ_LEN + 1)
%define VAL_STREAM_TOKENS (VAL_STEPS * SEQ_LEN + 1)
%define TRAIN_OUT_TOKENS (TRAIN_STEPS * SEQ_LEN)
%define VAL_OUT_TOKENS (VAL_STEPS * SEQ_LEN)
%define DATASET_TOKENS (TRAIN_STREAM_TOKENS + VAL_STREAM_TOKENS)
%define SPLIT_META_VALUES 7
%define TRAIN_STREAM_BYTES (TRAIN_STREAM_TOKENS * 4)
%define VAL_STREAM_BYTES (VAL_STREAM_TOKENS * 4)
%define TRAIN_OUT_BYTES (TRAIN_OUT_TOKENS * 4)
%define VAL_OUT_BYTES (VAL_OUT_TOKENS * 4)
%define DATASET_BYTES (DATASET_TOKENS * 4)
%define SPLIT_META_BYTES (SPLIT_META_VALUES * 4)

section .data
    msg_ok db "Token split reader test passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Token split reader test failed", 10
    msg_fail_len equ $ - msg_fail

    dataset_file db "tests/token_splits/dataset_i32.bin", 0
    split_meta_file db "tests/token_splits/split_meta_i32.bin", 0
    train_shard_out_file db "tests/token_splits/train_shard_out.bin", 0
    val_shard_out_file db "tests/token_splits/val_shard_out.bin", 0
    train_tokens_out_file db "tests/token_splits/train_tokens_out.bin", 0
    train_targets_out_file db "tests/token_splits/train_targets_out.bin", 0
    val_tokens_out_file db "tests/token_splits/val_tokens_out.bin", 0
    val_targets_out_file db "tests/token_splits/val_targets_out.bin", 0

    expected_meta dd TRAIN_STEPS, VAL_STEPS, SEQ_LEN
                  dd 0, TRAIN_STREAM_TOKENS
                  dd TRAIN_STREAM_TOKENS, VAL_STREAM_TOKENS

section .bss
    fd resq 1
    dataset_buf resb DATASET_BYTES
    split_meta_buf resb SPLIT_META_BYTES
    train_shard_out resb TRAIN_STREAM_BYTES
    val_shard_out resb VAL_STREAM_BYTES
    train_tokens_out resb TRAIN_OUT_BYTES
    train_targets_out resb TRAIN_OUT_BYTES
    val_tokens_out resb VAL_OUT_BYTES
    val_targets_out resb VAL_OUT_BYTES

section .text
global _start

%macro READ_INPUT 3
    mov rdi, %1
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_read
    cmp rax, %3
    jne fail

    mov rdi, [fd]
    call sys_close
%endmacro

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
    READ_INPUT split_meta_file, split_meta_buf, SPLIT_META_BYTES
    READ_INPUT dataset_file, dataset_buf, DATASET_BYTES

    xor rcx, rcx
.check_meta:
    cmp rcx, SPLIT_META_VALUES
    jge .copy_train_shard
    mov eax, [split_meta_buf + rcx * 4]
    cmp eax, [expected_meta + rcx * 4]
    jne fail
    inc rcx
    jmp .check_meta

.copy_train_shard:
    xor rcx, rcx
.copy_train_shard_loop:
    cmp rcx, TRAIN_STREAM_TOKENS
    jge .copy_val_shard
    mov eax, [dataset_buf + rcx * 4]
    mov [train_shard_out + rcx * 4], eax
    inc rcx
    jmp .copy_train_shard_loop

.copy_val_shard:
    xor rcx, rcx
.copy_val_shard_loop:
    cmp rcx, VAL_STREAM_TOKENS
    jge .materialize_train
    mov eax, [dataset_buf + TRAIN_STREAM_BYTES + rcx * 4]
    mov [val_shard_out + rcx * 4], eax
    inc rcx
    jmp .copy_val_shard_loop

.materialize_train:
    xor rcx, rcx
.materialize_train_loop:
    cmp rcx, TRAIN_OUT_TOKENS
    jge .materialize_val
    mov eax, [train_shard_out + rcx * 4]
    mov [train_tokens_out + rcx * 4], eax
    mov eax, [train_shard_out + rcx * 4 + 4]
    mov [train_targets_out + rcx * 4], eax
    inc rcx
    jmp .materialize_train_loop

.materialize_val:
    xor rcx, rcx
.materialize_val_loop:
    cmp rcx, VAL_OUT_TOKENS
    jge .write_outputs
    mov eax, [val_shard_out + rcx * 4]
    mov [val_tokens_out + rcx * 4], eax
    mov eax, [val_shard_out + rcx * 4 + 4]
    mov [val_targets_out + rcx * 4], eax
    inc rcx
    jmp .materialize_val_loop

.write_outputs:
    WRITE_OUTPUT train_shard_out_file, train_shard_out, TRAIN_STREAM_BYTES
    WRITE_OUTPUT val_shard_out_file, val_shard_out, VAL_STREAM_BYTES
    WRITE_OUTPUT train_tokens_out_file, train_tokens_out, TRAIN_OUT_BYTES
    WRITE_OUTPUT train_targets_out_file, train_targets_out, TRAIN_OUT_BYTES
    WRITE_OUTPUT val_tokens_out_file, val_tokens_out, VAL_OUT_BYTES
    WRITE_OUTPUT val_targets_out_file, val_targets_out, VAL_OUT_BYTES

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
