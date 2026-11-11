%include "sys.inc"

extern sys_exit
extern sys_open
extern sys_read
extern sys_write
extern sys_pread
extern sys_pwrite
extern sys_ftruncate
extern sys_lseek
extern sys_close
extern sys_mmap
extern sys_print

; Frontier post-step checkpoint promotion.
;
; Reads Muon/AdamW optimizer checkpoints and writes the next suffixed frontier
; parameter source, the next frontier stream manifest, and the bounded
; AdamW-owned runtime seed files. All state values come from checkpoint and
; plan files; the launcher only supplies file paths through the promotion
; manifest. Independent verification runs outside production promotion.
;
; Promotion manifest (tests/benchmark_schedule/d24_frontier_promotion_manifest.bin,
; written by build/manifest):
;   8 bytes magic "D24PROM2", 8 bytes entry count = 17 + depth,
;   8 bytes completed step number, 64 bytes NUL-padded output suffix,
;   then 256-byte NUL-padded path entries:
;    0 input frontier parameter source (required)
;    1 input frontier parameter stream (required)
;    2 muon matrix plan (required)
;    3 muon optimizer checkpoint (required)
;    4 output frontier parameter source (required)
;    5 output frontier parameter stream (required)
;    6 adamw plan (empty = skip all AdamW-carried seed outputs)
;    7 adamw optimizer checkpoint
;    8 layer forward plan
;    9 layer3 value residual table (empty = skip layer3 stream seed)
;   10 wte seed output
;   11 lm-head seed output
;   12 resid-lambda seed output
;   13 x0-lambda seed output
;   14 layer3 value-stream seed output
;   15 training-state record output (empty = no state commit)
;   16 dataloader cursor file (optional input echoed into the state record)
;   17+i per-layer value-stream seed output for layer i
;
; Training-state record ({prefix}_train_state_i64.bin): magic "D24TRNST",
; version, step_completed, next_step, cursor_next, stream_len (-1 when no
; dataloader cursor exists), then the 64-byte output suffix. Written only
; after every promoted artifact has been emitted successfully.

%define MANIFEST_ENTRY_BYTES 256
%define MANIFEST_SUFFIX_BYTES 64
%define MANIFEST_HEADER_BYTES (16 + 8 + MANIFEST_SUFFIX_BYTES)
%define MANIFEST_STEP_OFFSET 16
%define MANIFEST_SUFFIX_OFFSET 24
%define MANIFEST_FIXED_ENTRIES 17
%define MANIFEST_MAX_ENTRIES (MANIFEST_FIXED_ENTRIES + 128)
%define MANIFEST_MAX_BYTES (MANIFEST_HEADER_BYTES + MANIFEST_MAX_ENTRIES * MANIFEST_ENTRY_BYTES)
%define MANIFEST_ENTRY(n) (manifest_buf + MANIFEST_HEADER_BYTES + (n) * MANIFEST_ENTRY_BYTES)
%define TRAIN_STATE_BYTES (6 * 8 + MANIFEST_SUFFIX_BYTES)

%define STREAM_FIELDS 11
%define STREAM_ROW_BYTES (STREAM_FIELDS * 8)
%define STREAM_TOPOLOGY_ROW 4
%define STREAM_CHECKPOINT_BYTE_OFFSET 7
%define STREAM_SOURCE_BYTE_OFFSET 8
%define STREAM_PROBE_VALUES 9
%define STREAM_PROBE_BYTE_COUNT 10

%define MUON_FIELDS 15
%define MUON_ROW_BYTES (MUON_FIELDS * 8)
%define MUON_TOPOLOGY_ROW 2
%define MUON_UPDATED_BYTE_OFFSET 5
%define MUON_PARAMETER_COUNT 8

%define ADAMW_FIELDS 13
%define ADAMW_ROW_BYTES (ADAMW_FIELDS * 8)
%define ADAMW_KIND_ID 3
%define ADAMW_LAYER_IDX 4
%define ADAMW_PARAM_CHECKPOINT_BYTE_OFFSET 5
%define ADAMW_PARAMETER_COUNT 9
%define ADAMW_KIND_WTE 0
%define ADAMW_KIND_LM_HEAD 1
%define ADAMW_KIND_VALUE_EMBED 9
%define ADAMW_KIND_RESID_LAMBDAS 10
%define ADAMW_KIND_X0_LAMBDAS 11

%define FWD_FIELDS 131
%define FWD_ROW_BYTES (FWD_FIELDS * 8)
%define FWD_LAYER_IDX 2
%define FWD_HAS_VALUE_EMBED 5
%define FWD_TOKEN_ROWS 28
%define FWD_HEAD_COUNT 43
%define FWD_HEAD_DIM 44

%define VR_FIELDS 29
%define VR_ROW_BYTES (VR_FIELDS * 8)
%define VR_LAYER_IDX 0
%define VR_STREAM_VALUES 24

%define COPY_CHUNK_BYTES 1048576

section .data
    manifest_file db "tests/benchmark_schedule/d24_frontier_promotion_manifest.bin", 0
    manifest_magic_ref dq 'D24PROM2'
    train_state_magic_ref dq 'D24TRNST'
    dl_cursor_magic_ref dq 'D24DLCUR'
    msg_ok db "D24 frontier promotion completed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "D24 frontier promotion failed", 10
    msg_fail_len equ $ - msg_fail

section .bss
    manifest_buf resb MANIFEST_MAX_BYTES
    read_probe resb 1
    copy_chunk_buf resb COPY_CHUNK_BYTES
    row_buf resq STREAM_FIELDS

    in_source_fd resq 1
    in_source_bytes resq 1
    muon_ckpt_fd resq 1
    muon_ckpt_bytes resq 1
    out_source_fd resq 1
    out_stream_fd resq 1
    adamw_ckpt_fd resq 1
    seed_out_fd resq 1

    stream_ptr resq 1
    stream_rows resq 1
    muon_ptr resq 1
    muon_rows resq 1
    adamw_ptr resq 1
    adamw_rows resq 1
    fwd_ptr resq 1
    fwd_rows resq 1
    vr_ptr resq 1

    manifest_entries resq 1
    required_bytes resq 1
    vr_fwd_stream_values resq 1
    train_state_buf resq 6
    train_state_suffix resb MANIFEST_SUFFIX_BYTES
    train_state_temp_path resb MANIFEST_ENTRY_BYTES + 4
    train_state_temp_created resb 1
    dl_cursor_buf resq 5
    output_stat resb 144
    reference_stat resb 144

    cs_src_fd resq 1
    cs_src_off resq 1
    cs_dst_fd resq 1
    cs_dst_off resq 1
    cs_remaining resq 1

section .text
global _start

; rdi = path -> rax = read-only fd
open_ro:
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    ret

; rdi = path -> rax = truncated write fd
create_out:
    push r12
    push r13
    mov r12, rdi
    ; Open first without truncating so inode aliases cannot destroy an input.
    mov rsi, O_WRONLY | O_CREAT
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov r13, rax
    mov rdi, r12
    mov rsi, rax
    call check_output_aliases
    mov rdi, r13
    xor esi, esi
    call sys_ftruncate
    test rax, rax
    js fail
    mov rax, r13
    pop r13
    pop r12
    ret

; rdi = path, rsi = stat destination; follow symlinks, return 0 or -errno.
stat_path:
    mov rdx, rsi
    mov rsi, rdi
    mov rdi, -100            ; AT_FDCWD
    xor r10d, r10d
.retry:
    mov eax, 262             ; newfstatat
    syscall
    cmp rax, -4
    je .retry
    ret

; rdi = output path slot, rsi = opened fd or -1 for a path-only preflight.
; Every other manifest entry and the manifest itself must name a distinct file.
; Preflight protects existing destinations; the fd check also handles equivalent
; names for an output that did not exist until create_out opened it.
check_output_aliases:
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    cmp rsi, -1
    je .path_stat
    mov rdi, rsi
    lea rsi, [output_stat]
.fd_stat:
    mov eax, 5              ; fstat uses the actually opened output descriptor
    syscall
    cmp rax, -4
    je .fd_stat
    jmp .stat_result
.path_stat:
    lea rsi, [output_stat]
    call stat_path
.stat_result:
    xor r15d, r15d
    cmp rax, -2
    je .scan_start
    cmp rax, -20
    je .scan_start
    test rax, rax
    js fail
    inc r15
.scan_start:
    xor r13d, r13d
.scan:
    cmp r13, [manifest_entries]
    jae .manifest
    imul r14, r13, MANIFEST_ENTRY_BYTES
    add r14, manifest_buf + MANIFEST_HEADER_BYTES
    cmp r14, r12
    je .next
    call check_alias_reference
.next:
    inc r13
    jmp .scan
.manifest:
    mov r14, manifest_file
    call check_alias_reference
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; r12 = output path, r14 = other path, r15 = output stat exists.
check_alias_reference:
    cmp byte [r14], 0
    je .done
    xor ecx, ecx
.name:
    mov al, [r12 + rcx]
    cmp al, [r14 + rcx]
    jne .identity
    test al, al
    jz fail                 ; also reject equal names before either file exists
    inc rcx
    jmp .name
.identity:
    test r15, r15
    jz .done
    mov rdi, r14
    lea rsi, [reference_stat]
    call stat_path
    cmp rax, -2
    je .done
    cmp rax, -20
    je .done
    test rax, rax
    js fail
    mov rax, [output_stat]   ; st_dev and st_ino identify hard/symbolic aliases
    cmp rax, [reference_stat]
    jne .done
    mov rax, [output_stat + 8]
    cmp rax, [reference_stat + 8]
    je fail
.done:
    ret

; Linux close consumes the fd even on EINTR; never retry or publish an output
; whose delayed write error was reported only when the descriptor closed.
close_checked:
    call sys_close
    test rax, rax
    js fail
    ret

; rdi = fd -> rax = file byte size
file_size:
    xor rsi, rsi
    mov rdx, SEEK_END
    call sys_lseek
    test rax, rax
    js fail
    ret

; rdi = fd, rsi = byte size -> rax = read-only mapping
mmap_ro:
    mov r8, rdi
    xor rdi, rdi
    mov rdx, PROT_READ
    mov rcx, MAP_PRIVATE
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    ret

; rdi = path, rsi = expected row bytes -> [rax = mapping, rdx = row count]
; Opens, sizes, and maps an i64 plan table; fails on empty or ragged tables.
map_plan_table:
    push r12
    push r13
    mov r13, rsi
    call open_ro
    mov r12, rax
    mov rdi, rax
    call file_size
    test rax, rax
    jz fail
    xor rdx, rdx
    div r13                 ; rax = rows, rdx = remainder
    test rdx, rdx
    jnz fail
    push rax
    mov rdi, r12
    mov rsi, rax
    imul rsi, r13
    call mmap_ro
    pop rdx
    pop r13
    pop r12
    ret

; rdi = src fd, rsi = src offset, rdx = dst fd, rcx = dst offset, r8 = bytes
copy_file_slice:
    mov [cs_src_fd], rdi
    mov [cs_src_off], rsi
    mov [cs_dst_fd], rdx
    mov [cs_dst_off], rcx
    mov [cs_remaining], r8
.loop:
    mov rax, [cs_remaining]
    test rax, rax
    jz .done
    mov rdx, COPY_CHUNK_BYTES
    cmp rax, rdx
    cmovb rdx, rax
    mov rdi, [cs_src_fd]
    lea rsi, [copy_chunk_buf]
    mov rcx, [cs_src_off]
    call sys_pread
    test rax, rax
    jle fail
    mov r8, rax
    mov rdi, [cs_dst_fd]
    lea rsi, [copy_chunk_buf]
    mov rdx, r8
    mov rcx, [cs_dst_off]
    call sys_pwrite
    cmp rax, r8
    jne fail
    add [cs_src_off], r8
    add [cs_dst_off], r8
    sub [cs_remaining], r8
    jmp .loop
.done:
    ret

; rbx = adamw kind, rcx = adamw layer (-1 = any) -> rax = unique matching row base
find_adamw_row:
    push r12
    push r13
    push r14
    mov r12, -1             ; found row index
    xor r13, r13
.scan:
    cmp r13, [adamw_rows]
    jge .scanned
    mov rax, r13
    imul rax, ADAMW_ROW_BYTES
    add rax, [adamw_ptr]
    cmp [rax + ADAMW_KIND_ID * 8], rbx
    jne .next
    cmp rcx, -1
    je .kind_match
    cmp [rax + ADAMW_LAYER_IDX * 8], rcx
    jne .next
.kind_match:
    cmp r12, -1
    jne fail                ; duplicate match
    mov r12, r13
.next:
    inc r13
    jmp .scan
.scanned:
    cmp r12, -1
    je fail                 ; no match
    mov rax, r12
    imul rax, ADAMW_ROW_BYTES
    add rax, [adamw_ptr]
    pop r14
    pop r13
    pop r12
    ret

; rdi = manifest entry index of the output path, rbx = adamw kind,
; rcx = adamw layer (-1 = any), r8 = value count (-1 = row parameter_count)
write_adamw_seed:
    push r12
    push r13
    push r14
    mov r12, rdi
    mov r14, r8
    call find_adamw_row
    mov r13, rax
    cmp r14, -1
    jne .have_count
    mov r14, [r13 + ADAMW_PARAMETER_COUNT * 8]
.have_count:
    cmp r14, [r13 + ADAMW_PARAMETER_COUNT * 8]
    jg fail
    test r14, r14
    jle fail
    mov rdi, r12
    imul rdi, MANIFEST_ENTRY_BYTES
    add rdi, manifest_buf + MANIFEST_HEADER_BYTES
    cmp byte [rdi], 0
    je fail                 ; manifest must name every carried seed output
    call create_out
    mov [seed_out_fd], rax
    mov rdi, [adamw_ckpt_fd]
    mov rsi, [r13 + ADAMW_PARAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, [seed_out_fd]
    xor rcx, rcx
    mov r8, r14
    shl r8, 2
    call copy_file_slice
    mov rdi, [seed_out_fd]
    call close_checked
    pop r14
    pop r13
    pop r12
    ret

_start:
    ; ---- load and validate the promotion manifest ----
    mov rdi, manifest_file
    call open_ro
    mov r12, rax
    lea r13, [manifest_buf]
    mov r14, MANIFEST_MAX_BYTES
.manifest_fill:
    mov rdi, r12
    mov rsi, r13
    mov rdx, r14
    call sys_read
    test rax, rax
    js fail
    jz .manifest_loaded
    add r13, rax
    sub r14, rax
    jnz .manifest_fill
    ; manifest at max size must still end here
    mov rdi, r12
    lea rsi, [read_probe]
    mov rdx, 1
    call sys_read
    test rax, rax
    jne fail
.manifest_loaded:
    mov rdi, r12
    call close_checked
    mov rax, [manifest_buf]
    cmp rax, [manifest_magic_ref]
    jne fail
    mov rax, [manifest_buf + 8]
    mov [manifest_entries], rax
    cmp rax, MANIFEST_FIXED_ENTRIES
    jl fail
    cmp rax, MANIFEST_MAX_ENTRIES
    jg fail
    ; loaded bytes must equal header + entries * entry bytes
    lea rcx, [manifest_buf]
    sub r13, rcx
    imul rax, MANIFEST_ENTRY_BYTES
    add rax, MANIFEST_HEADER_BYTES
    cmp r13, rax
    jne fail
    xor rcx, rcx
.required_slots:
    cmp rcx, 6
    jge .required_ok
    mov rax, rcx
    imul rax, MANIFEST_ENTRY_BYTES
    cmp byte [manifest_buf + MANIFEST_HEADER_BYTES + rax], 0
    je fail
    inc rcx
    jmp .required_slots
.required_ok:
    ; Paths are fixed-width ABI fields, not an unbounded concatenated string.
    xor r12d, r12d
.path_slots:
    imul rdi, r12, MANIFEST_ENTRY_BYTES
    add rdi, manifest_buf + MANIFEST_HEADER_BYTES
    mov ecx, MANIFEST_ENTRY_BYTES
    xor eax, eax
    cld
    repne scasb
    jne fail
    inc r12
    cmp r12, [manifest_entries]
    jb .path_slots

    mov r12d, 4
.output_preflight:
    cmp r12, 6
    jb .check_output
    cmp r12, 10
    jb .next_output
    cmp r12, 16             ; cursor is an optional input
    je .next_output
.check_output:
    imul rdi, r12, MANIFEST_ENTRY_BYTES
    add rdi, manifest_buf + MANIFEST_HEADER_BYTES
    cmp byte [rdi], 0
    je .next_output
    mov rsi, -1
    call check_output_aliases
.next_output:
    inc r12
    cmp r12, [manifest_entries]
    jb .output_preflight

    ; ---- open inputs and map plan tables ----
    mov rdi, MANIFEST_ENTRY(0)
    call open_ro
    mov [in_source_fd], rax
    mov rdi, rax
    call file_size
    mov [in_source_bytes], rax
    mov rdi, MANIFEST_ENTRY(3)
    call open_ro
    mov [muon_ckpt_fd], rax
    mov rdi, rax
    call file_size
    mov [muon_ckpt_bytes], rax
    mov rdi, MANIFEST_ENTRY(1)
    mov rsi, STREAM_ROW_BYTES
    call map_plan_table
    mov [stream_ptr], rax
    mov [stream_rows], rdx
    mov rdi, MANIFEST_ENTRY(2)
    mov rsi, MUON_ROW_BYTES
    call map_plan_table
    mov [muon_ptr], rax
    mov [muon_rows], rdx
    mov rax, [stream_rows]
    cmp rax, [muon_rows]
    jne fail

    ; ---- pass A: validate rows, match topology both ways, size the output ----
    mov qword [required_bytes], 0
    xor r12, r12
.stream_check_loop:
    cmp r12, [stream_rows]
    jge .stream_check_done
    mov r13, r12
    imul r13, STREAM_ROW_BYTES
    add r13, [stream_ptr]
    mov rax, [r13 + STREAM_PROBE_VALUES * 8]
    test rax, rax
    jle fail
    mov rdx, rax
    shr rdx, 61             ; count * sizeof(f32) must fit a signed offset
    jnz fail
    shl rax, 2
    cmp rax, [r13 + STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rdx, [r13 + STREAM_SOURCE_BYTE_OFFSET * 8]
    test rdx, rdx
    js fail
    test dl, 3
    jnz fail
    add rdx, rax
    jo fail
    cmp rdx, [in_source_bytes]
    ja fail
    mov rax, [r13 + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    test rax, rax
    js fail
    test al, 3
    jnz fail
    add rax, [r13 + STREAM_PROBE_BYTE_COUNT * 8]
    jo fail
    cmp rax, [muon_ckpt_bytes]
    ja fail
    cmp rax, [required_bytes]
    jle .extent_kept
    mov [required_bytes], rax
.extent_kept:
    ; Distinct matrices must not alias even partially in the promoted file.
    ; All earlier rows have validated, positive, non-overflowing extents.
    mov rbx, [r13 + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    xor r14, r14
.extent_scan:
    cmp r14, r12
    jge .extent_checked
    mov rdx, r14
    imul rdx, STREAM_ROW_BYTES
    add rdx, [stream_ptr]
    mov rcx, [rdx + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    cmp rcx, rax
    jae .extent_next
    add rcx, [rdx + STREAM_PROBE_BYTE_COUNT * 8]
    cmp rbx, rcx
    jb fail
.extent_next:
    inc r14
    jmp .extent_scan
.extent_checked:
    ; the stream row's topology must map to exactly one Muon row with the
    ; same parameter count and checkpoint destination
    mov rbx, [r13 + STREAM_TOPOLOGY_ROW * 8]
    mov r15, -1
    xor r14, r14
.muon_scan:
    cmp r14, [muon_rows]
    jge .muon_scanned
    mov rax, r14
    imul rax, MUON_ROW_BYTES
    add rax, [muon_ptr]
    cmp [rax + MUON_TOPOLOGY_ROW * 8], rbx
    jne .muon_next
    cmp r15, -1
    jne fail
    mov r15, rax
.muon_next:
    inc r14
    jmp .muon_scan
.muon_scanned:
    cmp r15, -1
    je fail
    mov rax, [r13 + STREAM_PROBE_VALUES * 8]
    cmp rax, [r15 + MUON_PARAMETER_COUNT * 8]
    jne fail
    mov rax, [r13 + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    cmp rax, [r15 + MUON_UPDATED_BYTE_OFFSET * 8]
    jne fail
    inc r12
    jmp .stream_check_loop
.stream_check_done:
    ; every Muon topology row must also appear in the stream
    xor r12, r12
.muon_cover_loop:
    cmp r12, [muon_rows]
    jge .muon_cover_done
    mov rax, r12
    imul rax, MUON_ROW_BYTES
    add rax, [muon_ptr]
    mov rbx, [rax + MUON_TOPOLOGY_ROW * 8]
    xor r14, r14
.cover_scan:
    cmp r14, [stream_rows]
    jge fail
    mov rax, r14
    imul rax, STREAM_ROW_BYTES
    add rax, [stream_ptr]
    cmp [rax + STREAM_TOPOLOGY_ROW * 8], rbx
    je .cover_found
    inc r14
    jmp .cover_scan
.cover_found:
    inc r12
    jmp .muon_cover_loop
.muon_cover_done:

    ; ---- write the promoted frontier parameter source ----
    mov rdi, MANIFEST_ENTRY(4)
    call create_out
    mov [out_source_fd], rax
    mov rdi, rax
    mov rsi, [required_bytes]
    call sys_ftruncate
    test rax, rax
    js fail
    ; original stream slices land at their checkpoint offsets first
    xor r12, r12
.stream_copy_loop:
    cmp r12, [stream_rows]
    jge .stream_copy_done
    mov r13, r12
    imul r13, STREAM_ROW_BYTES
    add r13, [stream_ptr]
    mov rdi, [in_source_fd]
    mov rsi, [r13 + STREAM_SOURCE_BYTE_OFFSET * 8]
    mov rdx, [out_source_fd]
    mov rcx, [r13 + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov r8, [r13 + STREAM_PROBE_BYTE_COUNT * 8]
    call copy_file_slice
    inc r12
    jmp .stream_copy_loop
.stream_copy_done:
    ; Muon-updated parameter slices overwrite their checkpoint extents
    xor r12, r12
.muon_copy_loop:
    cmp r12, [muon_rows]
    jge .muon_copy_done
    mov r13, r12
    imul r13, MUON_ROW_BYTES
    add r13, [muon_ptr]
    mov rdi, [muon_ckpt_fd]
    mov rsi, [r13 + MUON_UPDATED_BYTE_OFFSET * 8]
    mov rdx, [out_source_fd]
    mov rcx, [r13 + MUON_UPDATED_BYTE_OFFSET * 8]
    mov r8, [r13 + MUON_PARAMETER_COUNT * 8]
    shl r8, 2
    call copy_file_slice
    inc r12
    jmp .muon_copy_loop
.muon_copy_done:
    mov rdi, [out_source_fd]
    call close_checked

    ; ---- write the next frontier stream manifest ----
    mov rdi, MANIFEST_ENTRY(5)
    call create_out
    mov [out_stream_fd], rax
    xor r12, r12
.stream_write_loop:
    cmp r12, [stream_rows]
    jge .stream_write_done
    mov r13, r12
    imul r13, STREAM_ROW_BYTES
    add r13, [stream_ptr]
    xor rcx, rcx
.row_copy:
    cmp rcx, STREAM_FIELDS
    jge .row_copied
    mov rax, [r13 + rcx * 8]
    mov [row_buf + rcx * 8], rax
    inc rcx
    jmp .row_copy
.row_copied:
    mov rax, [row_buf + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [row_buf + STREAM_SOURCE_BYTE_OFFSET * 8], rax
    mov rdi, [out_stream_fd]
    lea rsi, [row_buf]
    mov rdx, STREAM_ROW_BYTES
    mov rcx, r12
    imul rcx, STREAM_ROW_BYTES
    call sys_pwrite
    cmp rax, STREAM_ROW_BYTES
    jne fail
    inc r12
    jmp .stream_write_loop
.stream_write_done:
    mov rdi, [out_stream_fd]
    call close_checked

    ; ---- AdamW-carried runtime seeds ----
    cmp byte [MANIFEST_ENTRY(6)], 0
    je done
    cmp byte [MANIFEST_ENTRY(7)], 0
    je fail
    cmp byte [MANIFEST_ENTRY(8)], 0
    je fail
    mov rdi, MANIFEST_ENTRY(7)
    call open_ro
    mov [adamw_ckpt_fd], rax
    mov rdi, MANIFEST_ENTRY(6)
    mov rsi, ADAMW_ROW_BYTES
    call map_plan_table
    mov [adamw_ptr], rax
    mov [adamw_rows], rdx
    mov rdi, MANIFEST_ENTRY(8)
    mov rsi, FWD_ROW_BYTES
    call map_plan_table
    mov [fwd_ptr], rax
    mov [fwd_rows], rdx
    cmp byte [MANIFEST_ENTRY(9)], 0
    je .no_vr_table
    cmp byte [MANIFEST_ENTRY(14)], 0
    je fail
    mov rdi, MANIFEST_ENTRY(9)
    mov rsi, VR_ROW_BYTES
    call map_plan_table
    cmp rdx, 1
    jne fail
    mov [vr_ptr], rax
.no_vr_table:

    mov rdi, 10
    mov rbx, ADAMW_KIND_WTE
    mov rcx, -1
    mov r8, -1
    call write_adamw_seed
    mov rdi, 11
    mov rbx, ADAMW_KIND_LM_HEAD
    mov rcx, -1
    mov r8, -1
    call write_adamw_seed
    mov rdi, 12
    mov rbx, ADAMW_KIND_RESID_LAMBDAS
    mov rcx, -1
    mov r8, -1
    call write_adamw_seed
    mov rdi, 13
    mov rbx, ADAMW_KIND_X0_LAMBDAS
    mov rcx, -1
    mov r8, -1
    call write_adamw_seed

    ; per-layer bounded value-stream seeds for value-embedding layers
    mov qword [vr_fwd_stream_values], -1
    xor r12, r12
.fwd_loop:
    cmp r12, [fwd_rows]
    jge .fwd_done
    mov r13, r12
    imul r13, FWD_ROW_BYTES
    add r13, [fwd_ptr]
    cmp qword [r13 + FWD_HAS_VALUE_EMBED * 8], 0
    je .fwd_next
    mov r14, [r13 + FWD_LAYER_IDX * 8]
    test r14, r14
    js fail
    mov rax, [manifest_entries]
    sub rax, MANIFEST_FIXED_ENTRIES
    cmp r14, rax
    jge fail
    ; per-layer bounded seeds are legacy: an empty manifest slot means the
    ; runtime performs the real value-embedding lookup instead
    mov rax, r14
    add rax, MANIFEST_FIXED_ENTRIES
    imul rax, MANIFEST_ENTRY_BYTES
    cmp byte [manifest_buf + MANIFEST_HEADER_BYTES + rax], 0
    je .fwd_next
    mov r15, [r13 + FWD_TOKEN_ROWS * 8]
    imul r15, [r13 + FWD_HEAD_COUNT * 8]
    imul r15, [r13 + FWD_HEAD_DIM * 8]
    mov rdi, r14
    add rdi, MANIFEST_FIXED_ENTRIES
    mov rbx, ADAMW_KIND_VALUE_EMBED
    mov rcx, r14
    mov r8, r15
    call write_adamw_seed
    ; remember the bounded count if this is the layer3 value-residual layer
    mov rax, [vr_ptr]
    test rax, rax
    jz .fwd_next
    cmp r14, [rax + VR_LAYER_IDX * 8]
    jne .fwd_next
    mov [vr_fwd_stream_values], r15
.fwd_next:
    inc r12
    jmp .fwd_loop
.fwd_done:

    ; ---- layer3 bounded value-stream seed from the value-residual table ----
    mov r13, [vr_ptr]
    test r13, r13
    jz done
    mov rbx, [r13 + VR_STREAM_VALUES * 8]
    ; the carried per-layer seed for this layer must use the same bounded count
    mov rax, [vr_fwd_stream_values]
    cmp rax, -1
    je .vr_write
    cmp rax, rbx
    jne fail
.vr_write:
    mov rdi, 14
    mov rcx, [r13 + VR_LAYER_IDX * 8]
    mov r8, rbx
    mov rbx, ADAMW_KIND_VALUE_EMBED
    call write_adamw_seed

done:
    ; the training-state record is the runtime-owned commit marker: it is
    ; written last, only after every promoted artifact landed successfully
    cmp byte [MANIFEST_ENTRY(15)], 0
    je .state_done
    mov rax, [train_state_magic_ref]
    mov [train_state_buf], rax
    mov qword [train_state_buf + 8], 1          ; version
    mov rax, [manifest_buf + MANIFEST_STEP_OFFSET]
    mov [train_state_buf + 16], rax             ; step completed
    inc rax
    mov [train_state_buf + 24], rax             ; next step
    mov qword [train_state_buf + 32], -1        ; cursor_next
    mov qword [train_state_buf + 40], -1        ; stream_len
    cmp byte [MANIFEST_ENTRY(16)], 0
    je .cursor_folded
    mov rdi, MANIFEST_ENTRY(16)
    mov rsi, O_RDONLY
    xor rdx, rdx
.cursor_open:
    call sys_open
    cmp rax, -4
    je .cursor_open
    cmp rax, -2
    je .cursor_folded ; optional only when no dataloader cursor exists
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    call file_size
    cmp rax, 40
    jne fail
    mov rdi, r12
    lea rsi, [dl_cursor_buf]
    mov rdx, 40
    xor rcx, rcx
    call sys_pread
    cmp rax, 40
    jne fail
    mov rdi, r12
    call close_checked
    mov rax, [dl_cursor_buf]
    cmp rax, [dl_cursor_magic_ref]
    jne fail
    mov rdx, [dl_cursor_buf + 32]
    test rdx, rdx
    jle fail
    cmp qword [dl_cursor_buf + 24], 0
    jle fail
    mov rax, [dl_cursor_buf + 16]
    cmp rax, rdx
    jae fail                ; unsigned comparison also rejects negative cursors
    mov rax, [dl_cursor_buf + 8]
    cmp rax, rdx
    jae fail
    mov [train_state_buf + 32], rax
    mov [train_state_buf + 40], rdx
.cursor_folded:
    lea rsi, [manifest_buf + MANIFEST_SUFFIX_OFFSET]
    lea rdi, [train_state_suffix]
    mov rcx, MANIFEST_SUFFIX_BYTES / 8
    rep movsq
    ; Preserve the previous successful marker until the replacement is complete
    ; and closed. O_EXCL also refuses a preexisting temporary symlink or file.
    mov rsi, MANIFEST_ENTRY(15)
    lea rdi, [train_state_temp_path]
    xor ecx, ecx
.state_path:
    mov al, [rsi + rcx]
    test al, al
    jz .state_path_ready
    cmp ecx, MANIFEST_ENTRY_BYTES - 1
    jae fail
    mov [rdi + rcx], al
    inc ecx
    jmp .state_path
.state_path_ready:
    mov dword [rdi + rcx], '.tmp'
    mov byte [rdi + rcx + 4], 0
    mov rsi, O_WRONLY | O_CREAT | 128 ; O_EXCL
    mov edx, 420
.state_open:
    call sys_open
    cmp rax, -4
    je .state_open
    test rax, rax
    js fail
    mov byte [train_state_temp_created], 1
    mov r12, rax
    mov rdi, rax
    lea rsi, [train_state_buf]
    mov rdx, TRAIN_STATE_BYTES
    call sys_write
    cmp rax, TRAIN_STATE_BYTES
    jne fail
    mov rdi, r12
    call close_checked
.state_publish:
    mov rdi, MANIFEST_ENTRY(15)
    mov rsi, -1
    call check_output_aliases
.state_rename:
    lea rdi, [train_state_temp_path]
    mov rsi, MANIFEST_ENTRY(15)
    mov eax, 82              ; rename publishes only the complete closed record
    syscall
    cmp rax, -4
    je .state_rename
    test rax, rax
    js fail
    mov byte [train_state_temp_created], 0
.state_done:
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit

fail:
    cmp byte [train_state_temp_created], 0
    je .report
.remove_temp:
    lea rdi, [train_state_temp_path]
    mov eax, 87              ; remove only the temporary file this process made
    syscall
    cmp rax, -4
    je .remove_temp
.report:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, 1
    call sys_exit
