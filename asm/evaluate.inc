; Forward-only evaluation over a finite stream of little-endian int32 tokens.
; A private B1/A1 executable evaluates every next-token target once. Windows
; share one boundary token and never wrap. The final padded suffix is excluded
; from CE, while causal attention leaves its valid prefix unchanged.

section .rodata
    evaluation_option db "--evaluate", 0

section .data
    align 8
    evaluation_record db "BMCEVAL1"
    dq 1                            ; format version
    dq 0                            ; number of scored next-token targets
    dq 0                            ; number of context windows
    dq D24_SEQ_LEN
    dq D24_VOCAB_SIZE
    dq 0                            ; sum of per-target CE, float64
    dq 0                            ; mean CE in nats, float64

section .bss
    evaluation_requested resb 1
    alignb 8
    evaluation_input_path resq 1
    evaluation_output_path resq 1
    evaluation_input_fd resq 1
    evaluation_output_fd resq 1
    evaluation_target_count resq 1
    evaluation_scored resq 1
    evaluation_rows resq 1
    evaluation_read_size resq 1
    evaluation_io_done resq 1

section .text

; rdi = original ELF stack, before the runtime allocates its host workspaces.
evaluation_parse_arguments:
    cmp qword [rdi], 1
    je .done
    mov byte [evaluation_requested], 1
    cmp qword [rdi], 4
    jne fail
%if (D24_BATCH_SIZE != 1) || (D24_BOUNDED_TOKEN_ROWS != D24_SEQ_LEN)
    jmp fail
%endif
    mov r8, rdi
    mov rsi, [r8 + 16]
    lea rdi, [evaluation_option]
    mov ecx, 11
    cld
    repe cmpsb
    jne fail
    mov rax, [r8 + 24]
    cmp byte [rax], 0
    je fail
    mov [evaluation_input_path], rax
    mov rax, [r8 + 32]
    cmp byte [rax], 0
    je fail
    mov [evaluation_output_path], rax
.done:
    ret

evaluation_begin:
    mov rdi, [evaluation_input_path]
    mov rsi, O_RDONLY
    xor edx, edx
    call sys_open
    cmp rax, -4
    je evaluation_begin
    test rax, rax
    js fail
    mov [evaluation_input_fd], rax
    mov rdi, rax
    xor esi, esi
    mov edx, SEEK_END
.seek:
    call sys_lseek
    cmp rax, -4
    je .seek
    cmp rax, 8
    jl fail
    test rax, 3
    jnz fail
    shr rax, 2
    dec rax
    mov [evaluation_target_count], rax
    mov [evaluation_record + 16], rax
    mov byte [gen_active], 1
    mov byte [gen_replay], 0
    mov byte [gen_decode], 0
    mov qword [gen_prompt_len], D24_SEQ_LEN
    mov qword [gen_count], 0
    mov byte [dl_active], 0
    mov qword [suppress_output], 1
    jmp evaluation_load_window

evaluation_load_window:
    mov rax, [evaluation_target_count]
    sub rax, [evaluation_scored]
    jbe fail
    cmp rax, D24_SEQ_LEN
    jbe .rows_ready
    mov eax, D24_SEQ_LEN
.rows_ready:
    mov [evaluation_rows], rax
    inc rax
    shl rax, 2
    mov [evaluation_read_size], rax
    lea rdi, [microbatch_host]
    mov ecx, MICRO_SLICE_BYTES / 4
    xor eax, eax
    cld
    rep stosd
    mov qword [evaluation_io_done], 0
.read:
    mov rdi, [evaluation_input_fd]
    lea rsi, [microbatch_host]
    add rsi, [evaluation_io_done]
    mov rdx, [evaluation_read_size]
    sub rdx, [evaluation_io_done]
    mov rcx, [evaluation_scored]
    shl rcx, 2
    add rcx, [evaluation_io_done]
    call sys_pread
    cmp rax, -4
    je .read
    test rax, rax
    jle fail
    add [evaluation_io_done], rax
    mov rax, [evaluation_io_done]
    cmp rax, [evaluation_read_size]
    jb .read
    jne fail
    xor ecx, ecx
.validate:
    cmp rcx, [evaluation_rows]
    ja .done
    mov eax, [microbatch_host + rcx * 4]
    cmp eax, D24_VOCAB_SIZE
    jae fail
    inc rcx
    jmp .validate
.done:
    ret

; Entered immediately after the production forward LM-head matmul. CE uses
; the regular row kernel with the exact valid row count, without gradients.
evaluation_window_complete:
    lea rax, [d_lm_head_logits]
    mov [kernel_args], rax
    lea rax, [d_lm_head_targets]
    mov [kernel_args + 8], rax
    lea rax, [d_lm_head_dlogits]
    mov [kernel_args + 16], rax
    lea rax, [evaluation_rows]
    mov [kernel_args + 24], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 32], rax
    mov rdi, [cu_func_ce_loss_rows]
    mov rsi, [evaluation_rows]
    mov edx, 1
    mov ecx, 1
    mov r8d, 256
    mov r9d, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    lea rdi, [probe_out]
    mov rsi, [d_lm_head_dlogits]
    mov rdx, [evaluation_rows]
    shl rdx, 2
    call cuda_memcpy_dtoh
    movsd xmm0, [evaluation_record + 48]
    xor ecx, ecx
.sum:
    cmp rcx, [evaluation_rows]
    jae .window_done
    mov eax, [probe_out + rcx * 4]
    ; A CE loss is finite and nonnegative (allow the representation of -0).
    mov edx, eax
    and edx, 0x7fffffff
    cmp edx, 0x7f800000
    jae fail
    test eax, eax
    jns .loss_valid
    test edx, edx
    jnz fail
.loss_valid:
    cvtss2sd xmm1, dword [probe_out + rcx * 4]
    addsd xmm0, xmm1
    inc rcx
    jmp .sum
.window_done:
    movsd [evaluation_record + 48], xmm0
    inc qword [evaluation_record + 24]
    mov rax, [evaluation_rows]
    add [evaluation_scored], rax
    mov rax, [evaluation_scored]
    cmp rax, [evaluation_target_count]
    ja fail
    je .complete
    call evaluation_load_window
    call ensure_replay_workspace
    mov byte [gen_replay], 1
    jmp generation_reforward
.complete:
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    movsd [evaluation_record + 56], xmm0
    mov rdi, [evaluation_input_fd]
    call sys_close
    test rax, rax
    jnz fail
.open_output:
    mov rdi, [evaluation_output_path]
    mov esi, O_WRONLY | O_CREAT | O_TRUNC
    mov edx, 420
    call sys_open
    cmp rax, -4
    je .open_output
    test rax, rax
    js fail
    mov [evaluation_output_fd], rax
    mov qword [evaluation_io_done], 0
.write:
    mov rdi, [evaluation_output_fd]
    lea rsi, [evaluation_record]
    add rsi, [evaluation_io_done]
    mov edx, 64
    sub rdx, [evaluation_io_done]
    call sys_write
    cmp rax, -4
    je .write
    test rax, rax
    jle fail
    add [evaluation_io_done], rax
    cmp qword [evaluation_io_done], 64
    jb .write
    jne fail
    mov rdi, [evaluation_output_fd]
    call sys_close
    test rax, rax
    jnz fail
    jmp generation_cleanup
