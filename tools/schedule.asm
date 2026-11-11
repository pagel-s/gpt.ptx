; Model preparation: Linux syscalls, integer plans and x86 floating math.
; Usage: schedule PROFILE [DIRECTORY [DEPTH WIDTH CONTEXT]]
%include "schedule_schema.inc"
default rel
global _start

section .data
cfg_depth dq 0
cfg_dim dq 0
cfg_context dq 0
cfg_rows dq 0
cfg_batch dq 1
cfg_heads dq 0
cfg_head_dim dq 64
cfg_vocab dq 256
cfg_aspect_ratio dq 0
cfg_iterations dq 0
cfg_warmup dq 40
cfg_warmdown dq 0
cfg_bf16_act dq 0
cfg_grad_accum dq 1
cfg_batch_lr_scale dq 0
cfg_weight_decay_scaled dq 0
schedule_f64 times 8 dq 0
output_dir_fd dq -1
lock_fd dq -1
output_fd dq -1

section .rodata
default_directory db "tests/benchmark_schedule", 0
tests_directory db "tests", 0
small_profile db "small", 0
medium_profile db "medium", 0
help_option db "--help", 0
lock_name db ".gen_benchmark_schedule.lock", 0
bf16_environment db "D24_BF16_ACT=", 0
accum_environment db "D24_GRAD_ACCUM_STEPS=", 0
batch_environment db "DEVICE_BATCH_SIZE=", 0
usage db "usage: schedule PROFILE [DIRECTORY [DEPTH WIDTH CONTEXT]]", 10
      db "Defaults: small (4/128/32), medium (6/192/64).", 10
      db "Custom: even depth 4..32, width 64..1024 in multiples of 64, context 1..2048.", 10
      db "D24_GRAD_ACCUM_STEPS=1..64 selects independent context microsteps per update.", 10
      db "DEVICE_BATCH_SIZE=1..64 selects simultaneous sequences; total rows must be <=65536.", 10
usage_bytes equ $-usage
error_message db "schedule generation failed: invalid configuration, memory, or output I/O", 10
error_bytes equ $-error_message
ok_message db "Model plans, schedules and initialization written.", 10
ok_bytes equ $-ok_message
fields_suffix db "_schedule_fields.txt", 0
fields_header db "# i64", 10
fields_header_bytes equ $-fields_header

section .bss
    alignb 8
profile_pointer resq 1
directory_pointer resq 1
profile_bytes resq 1
schedule_buffer resq 1
schedule_buffer_bytes resq 1
emit_source resq 1
emit_remaining resq 1
file_name resb 256
field_text resb 4096
decimal_text resb 32

section .text
_start:
    cld
    cmp qword [rsp], 2
    jb .usage_error
    mov rdi, [rsp + 16]
    lea rsi, [help_option]
    call strings_equal
    test eax, eax
    jnz .help
    mov rax, [rsp]
    cmp rax, 2
    je .argc_ok
    cmp rax, 3
    je .argc_ok
    cmp rax, 6
    jne .usage_error
.argc_ok:
    mov rdi, [rsp + 16]
    mov [profile_pointer], rdi
    call validate_profile
    mov [profile_bytes], rax
    lea rax, [default_directory]
    cmp qword [rsp], 2
    je .default_dir
    mov rax, [rsp + 24]
    cmp byte [rax], 0
    je schedule_fail
.default_dir:
    mov [directory_pointer], rax
    cmp qword [rsp], 6
    je .custom
    mov rdi, [profile_pointer]
    lea rsi, [small_profile]
    call strings_equal
    test eax, eax
    jz .medium
    mov qword [cfg_depth], 4
    mov qword [cfg_dim], 128
    mov qword [cfg_context], 32
    jmp .configured
.medium:
    mov rdi, [profile_pointer]
    lea rsi, [medium_profile]
    call strings_equal
    test eax, eax
    jz schedule_fail
    mov qword [cfg_depth], 6
    mov qword [cfg_dim], 192
    mov qword [cfg_context], 64
    jmp .configured
.custom:
    mov rdi, [rsp + 32]
    call parse_positive
    mov [cfg_depth], rax
    mov rdi, [rsp + 40]
    call parse_positive
    mov [cfg_dim], rax
    mov rdi, [rsp + 48]
    call parse_positive
    mov [cfg_context], rax
.configured:
    mov rax, [cfg_depth]
    cmp rax, 4
    jb schedule_fail
    cmp rax, SCHEDULE_MAX_DEPTH
    ja schedule_fail
    test al, 1
    jnz schedule_fail
    mov rax, [cfg_dim]
    cmp rax, 64
    jb schedule_fail
    cmp rax, SCHEDULE_MAX_DIM
    ja schedule_fail
    test al, 63
    jnz schedule_fail
    mov rcx, rax
    shr rcx, 6
    mov [cfg_heads], rcx
    xor edx, edx
    div qword [cfg_depth]
    mov [cfg_aspect_ratio], rax
    mov rax, [cfg_context]
    test rax, rax
    jz schedule_fail
    cmp rax, SCHEDULE_MAX_CONTEXT
    ja schedule_fail
    mov rax, [rsp]
    lea rdi, [rsp + rax*8 + 16]
    call read_bf16_environment
    mov rax, [rsp]
    lea rdi, [rsp + rax*8 + 16]
    call read_accum_environment
    mov rax, [rsp]
    lea rdi, [rsp + rax*8 + 16]
    call read_batch_environment
    mov rax, [cfg_context]
    imul rax, [cfg_batch]
    cmp rax, SCHEDULE_MAX_TOKEN_ROWS
    ja schedule_fail
    mov [cfg_rows], rax

    call layout_generate
    cmp qword [cfg_iterations], 40
    jbe schedule_fail
    cmp qword [cfg_iterations], SCHEDULE_MAX_ITERATIONS
    ja schedule_fail
    ; One anonymous scratch map is reused across every floating artifact.
    mov rdi, [cfg_iterations]
    imul rdi, 70
    mov rax, [cfg_dim]
    imul rax, rax
    imul rax, 12
    mov rcx, [cfg_heads]
    imul rcx, 12
    add rax, rcx
    cmp rdi, rax
    cmovb rdi, rax
    mov rax, [cfg_dim]
    imul rax, [cfg_rows]
    cmp rdi, rax
    cmovb rdi, rax
    mov rax, [cfg_dim]
    shl rax, 8
    cmp rdi, rax
    cmovb rdi, rax
    shl rdi, 2
    mov [schedule_buffer_bytes], rdi
    call schedule_alloc
    mov [schedule_buffer], rax
    call schedule_prepare_floats
    call schedule_forward_generate
    call schedule_optimizer_generate

    ; Validate everything before creating output files. The directory lock is
    ; also used by the independent migration/reference tools.
    mov eax, 83
    lea rdi, [tests_directory]
    mov esi, 493
    syscall
    mov eax, 83
    mov rdi, [directory_pointer]
    mov esi, 493
    syscall
    test rax, rax
    jns .directory_ready
    cmp rax, -17
    jne schedule_fail
.directory_ready:
    mov eax, 2
    mov rdi, [directory_pointer]
    mov esi, 0x90000              ; O_DIRECTORY | O_CLOEXEC
    xor edx, edx
    syscall
    test rax, rax
    js schedule_fail
    mov [output_dir_fd], rax
    mov eax, 257
    mov rdi, [output_dir_fd]
    lea rsi, [lock_name]
    mov edx, 0x80042              ; O_RDWR | O_CREAT | O_CLOEXEC
    mov r10d, 420
    syscall
    test rax, rax
    js schedule_fail
    mov [lock_fd], rax
.lock:
    mov eax, 73
    mov rdi, [lock_fd]
    mov esi, 2
    syscall
    cmp rax, -4
    je .lock
    test rax, rax
    js schedule_fail
    call layout_emit
    call forward_emit
    call optimizer_emit
    call schedule_emit_floats
    call emit_schedule_fields
    mov eax, 1
    mov edi, 1
    lea rsi, [ok_message]
    mov edx, ok_bytes
    syscall
    mov eax, 60
    xor edi, edi
    syscall
.usage_error:
    mov edi, 2
    mov ebx, 2
    jmp print_usage
.help:
    mov edi, 1
    xor ebx, ebx
print_usage:
    mov eax, 1
    lea rsi, [usage]
    mov edx, usage_bytes
    syscall
    mov eax, 60
    mov edi, ebx
    syscall

; Root support routines preserve all SysV nonvolatile registers.
strings_equal:
    xor eax, eax
.byte:
    mov dl, [rdi]
    cmp dl, [rsi]
    jne .done
    test dl, dl
    jz .equal
    inc rdi
    inc rsi
    jmp .byte
.equal:
    mov eax, 1
.done:
    ret

validate_profile:
    xor eax, eax
.byte:
    mov dl, [rdi + rax]
    test dl, dl
    jz .done
    cmp rax, 95
    jae schedule_fail
    cmp dl, '_'
    je .next
    cmp dl, '0'
    jb schedule_fail
    cmp dl, '9'
    jbe .next
    cmp dl, 'A'
    jb schedule_fail
    cmp dl, 'Z'
    jbe .next
    cmp dl, 'a'
    jb schedule_fail
    cmp dl, 'z'
    ja schedule_fail
.next:
    inc rax
    jmp .byte
.done:
    test rax, rax
    jz schedule_fail
    ret

parse_positive:
    xor eax, eax
    xor ecx, ecx
.digit:
    movzx edx, byte [rdi]
    test edx, edx
    jz .done
    sub edx, '0'
    cmp edx, 9
    ja schedule_fail
    imul rax, 10
    jo schedule_fail
    add rax, rdx
    jo schedule_fail
    inc rdi
    inc ecx
    jmp .digit
.done:
    test ecx, ecx
    jz schedule_fail
    test rax, rax
    jle schedule_fail
    ret

read_bf16_environment:
    mov r8, rdi
.environment:
    mov r9, [r8]
    test r9, r9
    jz .done
    lea rsi, [bf16_environment]
    xor ecx, ecx
.prefix:
    mov al, [rsi + rcx]
    test al, al
    jz .value
    cmp al, [r9 + rcx]
    jne .next
    inc rcx
    jmp .prefix
.value:
    mov al, [r9 + rcx]
    test al, al
    jz .done
    cmp al, '0'
    je .zero
    cmp al, '1'
    jne schedule_fail
    mov qword [cfg_bf16_act], 1
.zero:
    cmp byte [r9 + rcx + 1], 0
    jne schedule_fail
    ret
.next:
    add r8, 8
    jmp .environment
.done:
    ret

; Accumulation repeats complete independent device batches.
read_accum_environment:
    mov r8, rdi
.environment:
    mov r9, [r8]
    test r9, r9
    jz .done
    lea rsi, [accum_environment]
    xor ecx, ecx
.prefix:
    mov al, [rsi + rcx]
    test al, al
    jz .value
    cmp al, [r9 + rcx]
    jne .next
    inc rcx
    jmp .prefix
.value:
    lea rdi, [r9 + rcx]
    call parse_positive
    cmp rax, SCHEDULE_MAX_GRAD_ACCUM
    ja schedule_fail
    mov [cfg_grad_accum], rax
    ret
.next:
    add r8, 8
    jmp .environment
.done:
    ret

read_batch_environment:
    mov r8, rdi
.environment:
    mov r9, [r8]
    test r9, r9
    jz .done
    lea rsi, [batch_environment]
    xor ecx, ecx
.prefix:
    mov al, [rsi + rcx]
    test al, al
    jz .value
    cmp al, [r9 + rcx]
    jne .next
    inc rcx
    jmp .prefix
.value:
    lea rdi, [r9 + rcx]
    call parse_positive
    cmp rax, SCHEDULE_MAX_DEVICE_BATCH
    ja schedule_fail
    mov [cfg_batch], rax
    ret
.next:
    add r8, 8
    jmp .environment
.done:
    ret

schedule_alloc:
    mov rsi, rdi
    xor edi, edi
    mov edx, 3
    mov r10d, 0x22
    mov r8, -1
    xor r9d, r9d
    mov eax, 9
    syscall
    cmp rax, -4095
    jae schedule_fail
    ret

; Open a generated basename relative to the selected output directory.
emit_open:
    push rdi
    lea rdi, [file_name]
    mov rsi, [profile_pointer]
    mov rcx, [profile_bytes]
    rep movsb
    pop rsi
.suffix:
    lodsb
    stosb
    test al, al
    jnz .suffix
.open:
    mov eax, 257
    mov rdi, [output_dir_fd]
    lea rsi, [file_name]
    mov edx, 0xa0241              ; O_WRONLY|CREAT|TRUNC|CLOEXEC|NOFOLLOW
    mov r10d, 420
    syscall
    cmp rax, -4
    je .open
    test rax, rax
    js schedule_fail
    mov [output_fd], rax
    ret

emit_file:
    mov [emit_source], rsi
    mov [emit_remaining], rdx
    call emit_open
.write:
    mov rdx, [emit_remaining]
    test rdx, rdx
    jz emit_close
    mov rdi, [output_fd]
    mov rsi, [emit_source]
    mov eax, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle schedule_fail
    add [emit_source], rax
    sub [emit_remaining], rax
    jmp .write

emit_zero_file:
    mov [emit_remaining], rdx
    call emit_open
    mov eax, 77
    mov rdi, [output_fd]
    mov rsi, [emit_remaining]
    syscall
    test rax, rax
    js schedule_fail
emit_close:
    mov eax, 3
    mov rdi, [output_fd]
    syscall
    test rax, rax
    js schedule_fail
    mov qword [output_fd], -1
    ret

emit_schedule_fields:
    push r12
    push r13
    lea rdi, [field_text]
    lea rsi, [fields_header]
    mov ecx, fields_header_bytes
    rep movsb
    xor r12d, r12d
.field:
    mov rsi, [schedule_field_names + r12*8]
.name:
    lodsb
    test al, al
    jz .value
    stosb
    jmp .name
.value:
    mov al, '='
    stosb
    mov r13, rdi
    mov rax, [schedule_i64 + r12*8]
    lea rdi, [decimal_text + 32]
    xor ecx, ecx
    mov r8d, 10
.decimal:
    xor edx, edx
    div r8
    add dl, '0'
    dec rdi
    mov [rdi], dl
    inc ecx
    test rax, rax
    jnz .decimal
    mov rsi, rdi
    mov rdi, r13
    rep movsb
    mov al, 10
    stosb
    inc r12
    cmp r12, 29
    jb .field
    mov rdx, rdi
    sub rdx, field_text
    lea rdi, [fields_suffix]
    lea rsi, [field_text]
    call emit_file
    pop r13
    pop r12
    ret

schedule_fail:
    mov eax, 1
    mov edi, 2
    lea rsi, [error_message]
    mov edx, error_bytes
    syscall
    mov eax, 60
    mov edi, 1
    syscall

%include "schedule_layout.inc"
%include "schedule_forward.inc"
%include "schedule_optimizer.inc"
%include "schedule_floats.inc"

section .rodata
schedule_field_names:
    dq f_depth, f_aspect_ratio, f_head_dim, f_seq_len, f_vocab_size
    dq f_padded_vocab_size, f_model_dim, f_n_head, f_n_kv_head, f_n_layer
    dq f_value_embed_layers, f_wte_params, f_value_embed_params, f_lm_head_params
    dq f_transformer_matrix_params, f_scalar_params, f_total_params, f_scaling_params
    dq f_target_tokens, f_total_batch_size, f_num_iterations, f_total_tokens
    dq f_device_batch_size, f_world_size, f_grad_accum_steps, f_eval_tokens
    dq f_eval_steps, f_warmup_steps, f_warmdown_iters
%macro SCHEDULE_FIELD_STRING 1
    f_ %+ %1 db %str(%1), 0
%endmacro
SCHEDULE_FIELD_STRING depth
SCHEDULE_FIELD_STRING aspect_ratio
SCHEDULE_FIELD_STRING head_dim
SCHEDULE_FIELD_STRING seq_len
SCHEDULE_FIELD_STRING vocab_size
SCHEDULE_FIELD_STRING padded_vocab_size
SCHEDULE_FIELD_STRING model_dim
SCHEDULE_FIELD_STRING n_head
SCHEDULE_FIELD_STRING n_kv_head
SCHEDULE_FIELD_STRING n_layer
SCHEDULE_FIELD_STRING value_embed_layers
SCHEDULE_FIELD_STRING wte_params
SCHEDULE_FIELD_STRING value_embed_params
SCHEDULE_FIELD_STRING lm_head_params
SCHEDULE_FIELD_STRING transformer_matrix_params
SCHEDULE_FIELD_STRING scalar_params
SCHEDULE_FIELD_STRING total_params
SCHEDULE_FIELD_STRING scaling_params
SCHEDULE_FIELD_STRING target_tokens
SCHEDULE_FIELD_STRING total_batch_size
SCHEDULE_FIELD_STRING num_iterations
SCHEDULE_FIELD_STRING total_tokens
SCHEDULE_FIELD_STRING device_batch_size
SCHEDULE_FIELD_STRING world_size
SCHEDULE_FIELD_STRING grad_accum_steps
SCHEDULE_FIELD_STRING eval_tokens
SCHEDULE_FIELD_STRING eval_steps
SCHEDULE_FIELD_STRING warmup_steps
SCHEDULE_FIELD_STRING warmdown_iters
