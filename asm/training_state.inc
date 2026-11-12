; Native resumable-training protocol. The last complete bundle owns its cursor;
; diagnostic checkpoint files and inference manifests never select training state.
; Header v1 is 384 bytes, followed by exact AdamW and Muon checkpoint images.
; SHA-256 binds schema/schedule, corpus bytes, payload, and the complete header.
%define TRAINING_HEADER_BYTES 384
section .data
training_header:
    db 'BMCRES01'
    dq 1, TRAINING_HEADER_BYTES, 0, 0, 0, 0, 0, 0, 0, 0
    dq 0                       ; shared compiled schedule horizon
training_profile db BENCHMARK_PREFIX_STR, 0
    times (96 - ($ - training_profile)) db 0
    dq D24_LAYER_COUNT, D24_HIDDEN_DIM, D24_HEAD_DIM, D24_VOCAB_SIZE
    dq D24_BATCH_SIZE, D24_SEQ_LEN, D24_FORWARD_BF16, D24_FRONTIER_BF16
    times 128 db 0
section .rodata
%strcat TRAINING_STATE_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_training_state.bin"
%strcat TRAINING_TEMP_PATH TRAINING_STATE_PATH, ".tmp"
training_state_path db TRAINING_STATE_PATH, 0
training_temp_path db TRAINING_TEMP_PATH, 0
training_directory db 'tests/benchmark_schedule', 0
training_resume_env db 'D24_TRAIN_RESUME=', 0
training_resume_env_bytes equ $-training_resume_env-1
training_error db 'Training state rejected: incomplete, corrupt, or incompatible checkpoint/data.',10
training_error_bytes equ $-training_error
training_adamw_path db 'tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_f32.bin',0
training_muon_path db 'tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin',0
; These bytes are model/schema identity, independent of invocation-local K.
training_schema:
    SCHED_INCBIN training_muon_plan, "_muon_matrix_plan_i64.bin"
    TRAINING_MUON_PLAN_BYTES equ $-training_muon_plan
    SCHED_INCBIN training_adamw_plan, "_adamw_plan_i64.bin"
    TRAINING_ADAMW_PLAN_BYTES equ $-training_adamw_plan
    SCHED_INCBIN training_chunk_plan, "_adamw_chunk_plan_i64.bin"
    SCHED_INCBIN training_forward_plan, "_layer_forward_plan_i64.bin"
    SCHED_INCBIN training_microbatch_plan, "_microbatch_plan_i64.bin"
    SCHED_INCBIN training_lookup, "_value_embed_lookup_initial_i64.bin"
    TRAINING_LOOKUP_BYTES equ $-training_lookup
    TRAINING_SCHEMA_BYTES equ $-training_schema
    extern training_schedule, training_schedule_bytes
section .bss
    alignb 8
training_environment resq 1
training_requested resq 1
training_enabled resq 1
    global training_update_offset, training_adamw_ptr, training_muon_ptr
training_update_offset resq 1
training_adamw_ptr resq 1
training_muon_ptr resq 1
training_mapping resq 1
training_mapping_bytes resq 1
training_adamw_extent resq 1
training_muon_extent resq 1
training_saved_adamw resq 1
training_saved_muon resq 1
training_output_fd resq 1
training_digest resb 32
training_io_buffer resb 65536
section .text
training_state_fail:
    mov eax, 1
    mov edi, 2
    lea rsi, [training_error]
    mov edx, training_error_bytes
    syscall
    mov eax, 231                    ; EXIT_GROUP: CUDA owns worker threads
    mov edi, 1
    syscall

; rdi=path, rsi=expected bytes (0=any positive length); returns rax=map,
; rdx=length. The descriptor is closed; the read-only mapping remains live.
training_map_file:
    push rbx
    push r12
    push r13
    mov r13, rsi
    mov esi, 0xa0000                  ; O_NOFOLLOW|O_CLOEXEC
    xor edx, edx
.open:
    mov eax, 2
    syscall
    cmp rax, -4
    je .open
    test rax, rax
    js training_state_fail
    mov r12, rax
    mov rdi, rax
    xor esi, esi
    mov edx, 2
    mov eax, 8
    syscall
    test rax, rax
    jle training_state_fail
    mov rbx, rax
    test r13, r13
    jz .size_ready
    cmp rax, r13
    jne training_state_fail
.size_ready:
    xor edi, edi
    mov rsi, rbx
    mov edx, 1
    mov r10d, 2
    mov r8, r12
    xor r9d, r9d
    mov eax, 9
    syscall
    cmp rax, -4095
    jae training_state_fail
    mov r13, rax
    mov rdi, r12
    mov eax, 3
    syscall
    test rax, rax
    js training_state_fail
    mov rax, r13
    mov rdx, rbx
    pop r13
    pop r12
    pop rbx
    ret

; Hash an already-open complete shard without changing its stream position.
; Include its byte extent, so concatenations with different boundaries differ.
training_hash_fd:
    push rbx
    push r12
    push r13
    mov r12, rdi
    xor esi, esi
    mov edx, 2
    mov eax, 8
    syscall
    test rax, rax
    jle training_state_fail
    mov r13, rax
    push rax
    mov rsi, rsp
    mov edx, 8
    call training_sha256_update
    pop rax
    xor ebx, ebx
.read:
    mov rdx, r13
    sub rdx, rbx
    jz .done
    cmp rdx, 65536
    jbe .bounded
    mov edx, 65536
.bounded:
    mov rdi, r12
    lea rsi, [training_io_buffer]
    mov r10, rbx
    mov eax, 17
    syscall
    cmp rax, -4
    je .read
    test rax, rax
    jle training_state_fail
    add rbx, rax
    mov rdx, rax
    lea rsi, [training_io_buffer]
    call training_sha256_update
    jmp .read
.done:
    pop r13
    pop r12
    pop rbx
    ret

training_state_environment:
    push r12
    mov r12, [training_environment]
.env:
    mov rdi, [r12]
    test rdi, rdi
    jz .env_done
    lea rsi, [training_resume_env]
    mov ecx, training_resume_env_bytes
    repe cmpsb
    jne .env_next
    cmp byte [rdi], '0'
    je .env_zero
    cmp byte [rdi], '1'
    jne training_state_fail
    mov qword [training_requested], 1
.env_zero:
    cmp byte [rdi + 1], 0
    jne training_state_fail
.env_next:
    add r12, 8
    jmp .env
.env_done:
    pop r12
    ret

; Resume has its own complete parameters. Inference selection is unrelated.
training_state_defaults:
    lea rdi, [ve_lookup_buf]
    lea rsi, [training_lookup]
    mov ecx, TRAINING_LOOKUP_BYTES
    rep movsb
    mov qword [ve_lookup_rows], TRAINING_LOOKUP_BYTES / VE_LOOKUP_ROW_BYTES
    lea rdi, [training_state_path]
    mov [frontier_source_path_ptr], rdi
    mov esi, O_RDONLY
    xor edx, edx
    call sys_open
    test rax, rax
    js training_state_fail
    mov [ve_table_fd], rax
    mov byte [ve_active], 1
    ret

training_state_prepare:
    push rbx
    push r12
    push r13
    cmp byte [gen_active], 0
    je .env_done
    cmp qword [training_requested], 0
    jne training_state_fail
    jmp .done
.env_done:
    cmp byte [dl_active], 0
    jne .enabled
    cmp qword [training_requested], 0
    jne training_state_fail
    jmp .done
.enabled:
    mov qword [training_enabled], 1
    ; Derive exact extents from the compiled, content-bound optimizer plans.
    xor ebx, ebx
.adamw:
    cmp rbx, TRAINING_ADAMW_PLAN_BYTES
    jae .muon_begin
    lea r12, [training_adamw_plan + rbx]
    mov rdx, [r12 + 9*8]
    shl rdx, 2
%assign i 5
%rep 4
%if i != 6
    mov rax, [r12 + i*8]
    add rax, rdx
    jc training_state_fail
    cmp rax, [training_adamw_extent]
    jbe .adamw_extent_next%[i]
    mov [training_adamw_extent], rax
.adamw_extent_next%[i]:
%endif
%assign i i+1
%endrep
    add rbx, 13*8
    jmp .adamw
.muon_begin:
    xor ebx, ebx
.muon:
    cmp rbx, TRAINING_MUON_PLAN_BYTES
    jae .identity
    lea r12, [training_muon_plan + rbx]
%assign i 5
%rep 3
%if i = 7
    mov rdx, [r12 + 9*8]
%else
    mov rdx, [r12 + 8*8]
%endif
    shl rdx, 2
    mov rax, [r12 + i*8]
    add rax, rdx
    jc training_state_fail
    cmp rax, [training_muon_extent]
    jbe .muon_extent_next%[i]
    mov [training_muon_extent], rax
.muon_extent_next%[i]:
%assign i i+1
%endrep
    add rbx, 15*8
    jmp .muon
.identity:
    mov rax, [training_schedule_bytes]
    xor edx, edx
    mov ecx, 280
    div rcx
    test rdx, rdx
    jnz training_state_fail
    mov [training_header + 88], rax
    mov rax, [training_adamw_extent]
    mov [training_header + 72], rax
    mov rdx, [training_muon_extent]
    mov [training_header + 80], rdx
    add rax, rdx
    jc training_state_fail
    add rax, TRAINING_HEADER_BYTES
    jc training_state_fail
    mov [training_header + 24], rax
    call training_sha256_init
    lea rsi, [training_schema]
    mov edx, TRAINING_SCHEMA_BYTES
    call training_sha256_update
    lea rsi, [training_schedule]
    mov rdx, [training_schedule_bytes]
    call training_sha256_update
    lea rdi, [training_header + 256]
    call training_sha256_final
    call training_sha256_init
    lea rsi, [dl_manifest_buf]
    mov edx, DL_MANIFEST_BYTES
    call training_sha256_update
    xor ebx, ebx
.shard:
    cmp rbx, [dl_shards + TS_COUNT]
    jae .corpus_ready
    mov rdi, [dl_shards + TS_FDS + rbx*8]
    call training_hash_fd
    inc rbx
    jmp .shard
.corpus_ready:
    lea rdi, [training_header + 288]
    call training_sha256_final
    cmp qword [training_requested], 0
    je .check_horizon
    lea rdi, [training_state_path]
    mov rsi, [training_header + 24]
    call training_map_file
    mov [training_mapping], rax
    mov [training_mapping_bytes], rdx
    mov r12, rax
    call training_sha256_init
    mov rsi, r12
    mov edx, 352
    call training_sha256_update
    lea rdi, [training_digest]
    call training_sha256_final
    lea rsi, [training_digest]
    lea rdi, [r12 + 352]
    mov ecx, 32
    repe cmpsb
    jne training_state_fail
    ; Magic/version/header/extent and shape/profile/schema/corpus must match.
    lea rsi, [training_header]
    mov rdi, r12
    mov ecx, 32
    repe cmpsb
    jne training_state_fail
    lea rsi, [training_header + 72]
    lea rdi, [r12 + 72]
    mov ecx, 248
    repe cmpsb
    jne training_state_fail
    mov rax, [r12 + 64]
    cmp rax, [dl_stream_len]
    jne training_state_fail
    mov rax, [r12 + 56]
    cmp rax, [dl_window_len]
    jne training_state_fail
    mov rax, [r12 + 40]
    cmp rax, [dl_stream_len]
    jae training_state_fail
    mov [dl_cursor], rax
    mov rax, [r12 + 32]
    test rax, rax
    jle training_state_fail
    mov [training_update_offset], rax
    call training_sha256_init
    lea rsi, [r12 + TRAINING_HEADER_BYTES]
    mov rdx, [training_mapping_bytes]
    sub rdx, TRAINING_HEADER_BYTES
    call training_sha256_update
    lea rdi, [training_digest]
    call training_sha256_final
    lea rsi, [training_digest]
    lea rdi, [r12 + 320]
    mov ecx, 32
    repe cmpsb
    jne training_state_fail
    lea rax, [r12 + TRAINING_HEADER_BYTES]
    mov [training_adamw_ptr], rax
    add rax, [training_adamw_extent]
    mov [training_muon_ptr], rax
    ; Restore the first forward pass before any optimizer or CUDA allocation.
    xor ebx, ebx
.restore:
    cmp rbx, TRAINING_ADAMW_PLAN_BYTES
    jae .check_horizon
    lea r13, [training_adamw_plan + rbx]
    mov rsi, [training_adamw_ptr]
    add rsi, [r13 + 5*8]
    mov rax, [r13 + 3*8]
    cmp rax, 0
    jne .head
    mov [wte_active_seed_ptr], rsi
    jmp .next
.head:
    cmp rax, 1
    jne .resid
    ; Subsequent optimizer steps publish into this canonical head seed.
    lea rdi, [lm_head_seed_in]
    mov [lm_head_active_seed_ptr], rdi
    jmp .copy
.resid:
    cmp rax, 10
    jne .x0
    lea rdi, [resid_lambda_seed_in]
    mov byte [resid_lambda_carried], 1
    jmp .copy
.x0:
    cmp rax, 11
    jne .next
    lea rdi, [x0_lambda_seed_in]
    mov byte [x0_lambda_carried], 1
.copy:
    mov rcx, [r13 + 9*8]
    rep movsd
.next:
    add rbx, 13*8
    jmp .restore
.check_horizon:
    mov rax, [training_update_offset]
    add rax, FUSE_KLOOP_STEPS
    jc training_state_fail
    cmp rax, [training_header + 88]
    ja training_state_fail
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Replacement for ve-table pread in the initial training pass. Inference and
; fresh training retain the selected parameter file. rax=bytes on success.
training_read_adamw:
    cmp qword [training_adamw_ptr], 0
    je sys_pread
    push rsi
    push rdx
    mov rdi, rsi
    mov rsi, [training_adamw_ptr]
    add rsi, rcx
    mov rcx, rdx
    rep movsb
    pop rax
    pop rsi
    ret

training_state_save:
    cmp qword [training_enabled], 0
    je .return
    push rbx
    push r12
    push r13
    lea rdi, [training_adamw_path]
    mov rsi, [training_adamw_extent]
    call training_map_file
    mov [training_saved_adamw], rax
    lea rdi, [training_muon_path]
    mov rsi, [training_muon_extent]
    call training_map_file
    mov [training_saved_muon], rax
    call training_sha256_init
    mov rsi, [training_saved_adamw]
    mov rdx, [training_adamw_extent]
    call training_sha256_update
    mov rsi, [training_saved_muon]
    mov rdx, [training_muon_extent]
    call training_sha256_update
    lea rdi, [training_header + 320]
    call training_sha256_final
    mov rax, [training_update_offset]
    add rax, FUSE_KLOOP_STEPS
    mov [training_header + 32], rax
    mov rdi, [dl_cursor]
    mov [training_header + 48], rdi
    mov rsi, [dl_stride]
    mov rdx, [dl_stream_len]
    mov [training_header + 64], rdx
    call token_shards_next_cursor
    mov [training_header + 40], rax
    mov rax, [dl_window_len]
    mov [training_header + 56], rax
    call training_sha256_init
    lea rsi, [training_header]
    mov edx, 352
    call training_sha256_update
    lea rdi, [training_header + 352]
    call training_sha256_final
    ; A failed write never touches the last published checkpoint. NOFOLLOW
    ; prevents a stale temp symlink from redirecting the staging write.
    lea rdi, [training_temp_path]
    mov esi, 0xa0241                  ; WRONLY|CREAT|TRUNC|NOFOLLOW|CLOEXEC
    mov edx, 420
.open:
    mov eax, 2
    syscall
    cmp rax, -4
    je .open
    test rax, rax
    js training_state_fail
    mov [training_output_fd], rax
    mov rdi, rax
    lea rsi, [training_header]
    mov edx, TRAINING_HEADER_BYTES
    call token_shards_write_all
    test rax, rax
    jnz training_state_fail
    mov rdi, [training_output_fd]
    mov rsi, [training_saved_adamw]
    mov rdx, [training_adamw_extent]
    call token_shards_write_all
    test rax, rax
    jnz training_state_fail
    mov rdi, [training_output_fd]
    mov rsi, [training_saved_muon]
    mov rdx, [training_muon_extent]
    call token_shards_write_all
    test rax, rax
    jnz training_state_fail
    mov rdi, [training_output_fd]
    call training_fsync
    mov rdi, [training_output_fd]
    mov eax, 3
    syscall
    test rax, rax
    js training_state_fail
.rename:
    lea rdi, [training_temp_path]
    lea rsi, [training_state_path]
    mov eax, 82
    syscall
    cmp rax, -4
    je .rename
    test rax, rax
    js training_state_fail
    call training_sync_directory
    pop r13
    pop r12
    pop rbx
.return:
    ret
training_fsync:
    mov eax, 74
    syscall
    cmp rax, -4
    je training_fsync
    test rax, rax
    js training_state_fail
    ret
training_sync_directory:
    lea rdi, [training_directory]
    mov esi, 0x90000                  ; O_DIRECTORY|O_CLOEXEC
    xor edx, edx
    mov eax, 2
    syscall
    test rax, rax
    js training_state_fail
    push rax
    mov rdi, rax
    call training_fsync
    pop rdi
    mov eax, 3
    syscall
    test rax, rax
    js training_state_fail
    ret
%include "training_sha256.inc"
