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
    mode_promote db "promotion", 0
    mode_lookup db "lookup", 0
    usage db "usage:", 10
          db "  native_manifest dataloader OUTPUT VOCAB WINDOW STRIDE CURSOR SHARD...", 10
          db "  native_manifest runtime OUTPUT DEPTH [ENTRY_PATH...]", 10
          db "  native_manifest generation OUTPUT MAX_NEW VOCAB TOP_K TEMP_MILLI SEED FLAGS PROMPT_LEN ROWS", 10
          db "  native_manifest promotion OUTPUT DEPTH STEP SUFFIX ENTRY_PATH...", 10
          db "  native_manifest lookup OUTPUT ADAMW_PLAN LAYER_FORWARD_PLAN", 10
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
    bad_plan db "invalid or inconsistent AdamW/layer-forward plan", 10
    bad_plan_len equ $ - bad_plan
    bad_alias db "output aliases a referenced file; refusing to overwrite it", 10
    bad_alias_len equ $ - bad_alias
    thousand dd 1000.0

section .bss
    align 8
    args resq 1
    argc resq 1
    output_path resq 1
    output_size resq 1
    manifest_mode resq 1
    output_stat resb 144
    input_stat resb 144
    total_tokens resq 1
    shard_fd resq 1
    shard_remaining resq 1
    shard_index resq 1
    lookup_adamw resq 1
    lookup_adamw_rows resq 1
    lookup_forward resq 1
    lookup_forward_rows resq 1
    lookup_rows resq 1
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
    mov rbx, [args]
    mov rdi, [rbx + 16]
    lea rsi, [mode_promote]
    call same_string
    test eax, eax
    jnz promotion
    mov rbx, [args]
    mov rdi, [rbx + 16]
    lea rsi, [mode_lookup]
    call same_string
    test eax, eax
    jnz lookup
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
    mov qword [manifest_mode], 1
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
    mov qword [manifest_mode], 2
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
    mov qword [manifest_mode], 3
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

promotion:
    mov qword [manifest_mode], 4
    ; argv: output, depth, completed step, suffix, then 17+depth entry paths.
    cmp qword [argc], 12       ; six required paths (input/output source/stream, Muon)
    jb invalid_args
    mov rbx, [args]
    mov rax, [rbx + 24]
    mov [output_path], rax
    mov rdi, [rbx + 32]
    call number
    test rax, rax
    jz invalid_args
    cmp rax, 128              ; existing promotion executable's manifest limit
    ja invalid_args
    add rax, 17
    mov [buffer + 8], rax
    mov rdx, [argc]
    sub rdx, 6
    cmp rdx, rax
    ja invalid_args
    shl rax, 8
    add rax, 88
    mov [output_size], rax
    mov rax, 'D24PROM2'
    mov [buffer], rax
    mov rdi, [rbx + 40]
    call number
    test rax, rax
    jz invalid_args
    mov rdx, 0x7fffffffffffffff
    cmp rax, rdx              ; next_step must remain representable
    je invalid_args
    mov [buffer + 16], rax
    mov rdi, [rbx + 48]
    cmp byte [rdi], 0
    je invalid_args
    xor ecx, ecx
.suffix:
    mov al, [rdi + rcx]
    test al, al
    jz .suffix_done
    cmp ecx, 63
    jae invalid_args
    mov [buffer + 24 + rcx], al
    inc ecx
    jmp .suffix
.suffix_done:
    mov r12, 6
.entry:
    cmp r12, [argc]
    jae write_output
    mov rdi, [rbx + 8 + r12 * 8]
    cmp r12, 12
    jae .optional
    cmp byte [rdi], 0
    je invalid_path
.optional:
    mov rsi, r12
    sub rsi, 6
    shl rsi, 8
    lea rsi, [buffer + 88 + rsi]
    call copy_path
    inc r12
    jmp .entry

; Map a nonempty, whole-row table read-only. rdi=path, rsi=row bytes;
; rax=table address, rdx=number of rows. The kernel frees mappings on exit.
map_plan:
    push r12
    push r13
    push r14
    mov r12, rsi
    mov eax, 2
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js invalid_plan
    mov r13, rax
    mov rdi, rax
    mov eax, 8
    xor esi, esi
    mov edx, 2
    syscall
    test rax, rax
    jle invalid_plan
    xor edx, edx
    div r12
    test rdx, rdx
    jnz invalid_plan
    push rax
    imul rax, r12
    mov rsi, rax
    xor edi, edi
    mov edx, 1               ; PROT_READ
    mov r10d, 2              ; MAP_PRIVATE
    mov r8, r13
    xor r9d, r9d
    mov eax, 9
    syscall
    cmp rax, -4095
    jae invalid_plan
    mov r14, rax
    mov eax, 3
    mov rdi, r13
    syscall
    mov rax, r14
    pop rdx
    pop r14
    pop r13
    pop r12
    ret

lookup:
    mov qword [manifest_mode], 5
    cmp qword [argc], 5
    jne invalid_args
    mov rbx, [args]
    mov rax, [rbx + 24]
    mov [output_path], rax
    mov rdi, [rbx + 32]
    mov esi, 13 * 8
    call map_plan
    mov [lookup_adamw], rax
    mov [lookup_adamw_rows], rdx
    mov rdi, [rbx + 40]
    mov esi, 131 * 8
    call map_plan
    mov [lookup_forward], rax
    mov [lookup_forward_rows], rdx
    xor r12d, r12d
.adamw:
    cmp r12, [lookup_adamw_rows]
    jae .sort_start
    imul r9, r12, 13 * 8
    add r9, [lookup_adamw]
    cmp qword [r9 + 3 * 8], 9 ; value embedding tables only
    jne .next
    mov r14, [r9 + 4 * 8]
    cmp r14, MAX_DEPTH
    jae invalid_plan          ; also rejects negative layer indices
    mov rdi, [lookup_rows]
    cmp rdi, MAX_DEPTH
    jae invalid_plan
    imul rdi, 40
    lea rdi, [buffer + rdi]
    xor ecx, ecx
.duplicate:
    cmp rcx, [lookup_rows]
    jae .find_forward
    imul rax, rcx, 40
    cmp r14, [buffer + rax]
    je invalid_plan
    inc rcx
    jmp .duplicate
.find_forward:
    xor r10d, r10d
    xor r8d, r8d
.forward:
    cmp r10, [lookup_forward_rows]
    jae .found
    imul rax, r10, 131 * 8
    add rax, [lookup_forward]
    cmp r14, [rax + 2 * 8]
    jne .next_forward
    test r8, r8
    jnz invalid_plan          ; duplicate forward row for this layer
    mov r8, rax
.next_forward:
    inc r10
    jmp .forward
.found:
    test r8, r8
    jz invalid_plan
    cmp qword [r8 + 5 * 8], 0
    je invalid_plan
    mov [rdi], r14
    mov rax, [r9 + 5 * 8]     ; checkpoint byte offset -> f32 offset
    test rax, rax
    js invalid_plan
    test al, 3
    jnz invalid_plan
    shr rax, 2
    mov [rdi + 8], rax
    mov rax, [r9 + 10 * 8]    ; table vocab rows
    test rax, rax
    jle invalid_plan
    mov [rdi + 16], rax
    mov rax, [r9 + 11 * 8]    ; table width
    test rax, rax
    jle invalid_plan
    mov [rdi + 24], rax
    mov rax, [r8 + 28 * 8]    ; token_rows * head_count * head_dim
    test rax, rax
    jle invalid_plan
    mov rdx, [r8 + 43 * 8]
    test rdx, rdx
    jle invalid_plan
    imul rax, rdx
    jo invalid_plan
    mov rdx, [r8 + 44 * 8]
    test rdx, rdx
    jle invalid_plan
    imul rax, rdx
    jo invalid_plan
    mov [rdi + 32], rax
    inc qword [lookup_rows]
.next:
    inc r12
    jmp .adamw
.sort_start:
    mov r12, [lookup_rows]
    test r12, r12
    jz invalid_plan
    imul rax, r12, 40
    mov [output_size], rax
    dec r12
.sort_pass:
    test r12, r12
    jz write_output
    xor r13d, r13d
.sort_pair:
    cmp r13, r12
    jae .next_pass
    imul rdi, r13, 40
    lea rdi, [buffer + rdi]
    mov rax, [rdi]
    cmp rax, [rdi + 40]
    jbe .next_pair
    xor r10d, r10d
.swap:
    mov rax, [rdi + r10 * 8]
    mov rdx, [rdi + r10 * 8 + 40]
    mov [rdi + r10 * 8], rdx
    mov [rdi + r10 * 8 + 40], rax
    inc r10
    cmp r10, 5
    jb .swap
.next_pair:
    inc r13
    jmp .sort_pair
.next_pass:
    dec r12
    jmp .sort_pass

write_output:
    mov rdi, [output_path]
    cmp byte [rdi], 0
    je invalid_output
    ; Open without truncation, compare actual device/inode identities (including
    ; symlinks and hard links), then truncate only after every reference is safe.
    mov eax, 2                 ; open(output, O_WRONLY|O_CREAT, 0644)
    mov esi, 65
    mov edx, 420
    syscall
    test rax, rax
    js invalid_output
    mov r12, rax
    call check_output_aliases
    mov eax, 77                ; ftruncate(fd, 0)
    mov rdi, r12
    xor esi, esi
    syscall
    test rax, rax
    js invalid_output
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

; The output fd is already open in r12, but its contents are still untouched.
; fstat/newfstatat use the Linux x86-64 stat ABI (st_dev, st_ino first).
check_output_aliases:
    mov eax, 5
    mov rdi, r12
    lea rsi, [output_stat]
    syscall
    test rax, rax
    js invalid_output
    cmp qword [manifest_mode], 5
    je .lookup
    cmp qword [manifest_mode], 3
    je .done
    lea r14, [buffer + 16]
    mov r15, [buffer + 8]
    cmp qword [manifest_mode], 1
    jne .not_dataloader
    lea r14, [buffer + 48]
    mov r15, [buffer + 40]
.not_dataloader:
    cmp qword [manifest_mode], 4
    jne .entries
    lea r14, [buffer + 88]
.entries:
    test r15, r15
    jz .done
    mov rdi, r14
    call check_alias_path
    add r14, PATH_BYTES
    dec r15
    jmp .entries
.lookup:
    mov rbx, [args]
    mov rdi, [rbx + 32]
    call check_alias_path
    mov rdi, [rbx + 40]
    call check_alias_path
.done:
    ret

check_alias_path:
    cmp byte [rdi], 0
    je .done
    mov rsi, rdi
    mov rdi, -100              ; AT_FDCWD, follow symlinks
    lea rdx, [input_stat]
    xor r10d, r10d
    mov eax, 262               ; newfstatat
    syscall
    cmp rax, -2                ; missing optional/output reference
    je .done
    cmp rax, -20               ; missing parent path component
    je .done
    test rax, rax
    js invalid_path
    mov rax, [input_stat]
    cmp rax, [output_stat]
    jne .done
    mov rax, [input_stat + 8]
    cmp rax, [output_stat + 8]
    je invalid_alias
.done:
    ret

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
    jmp error
invalid_plan:
    lea rsi, [bad_plan]
    mov edx, bad_plan_len
    jmp error
invalid_alias:
    lea rsi, [bad_alias]
    mov edx, bad_alias_len
error:
    mov eax, 1
    mov edi, 2
    syscall
    mov edi, 2
exit:
    mov eax, 231
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
