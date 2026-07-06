; Phase 3 S3 Slice 3a-ii component 2 — on-device frontier PROMOTE (source
; re-layout). Replicates the source-building half of the pure-host
; tests/test_d24_frontier_promotion.asm on the GPU: it builds the next frontier
; parameter source (checkpoint layout) from the old source + the Muon checkpoint
; via device-to-device copies, no host round-trip for the payload. In the fused
; K-step loop this reads the resident optimizer d_state and writes the resident
; d_frontier_source; here (isolated) it reads/writes disk so a Python reference
; can byte-verify the re-layout.
;
;   out[0 .. required] = 0                                  (ftruncate/hole = zero)
;   pass 1 (stream): out[checkpoint_off .. +pbc] = source[source_off .. +pbc]
;   pass 2 (muon):   out[updated_off .. +pc*4]  = muon_ckpt[updated_off .. +pc*4]
;
; -DFUSE_SOURCE_BYTES = frontier source file size
; -DFUSE_OUT_BYTES    = required output bytes (== max muon param extent)
%include "sys.inc"
%include "cuda.inc"

extern sys_open
extern sys_pread
extern sys_pwrite
extern sys_close
extern sys_write
extern sys_exit

%define STREAM_ROW_BYTES 88            ; 11 i64 fields
%define STREAM_CHECKPOINT_BYTE_OFFSET 7
%define STREAM_SOURCE_BYTE_OFFSET 8
%define STREAM_PROBE_BYTE_COUNT 10
%define MUON_ROW_BYTES 120             ; 15 i64 fields
%define MUON_UPDATED_BYTE_OFFSET 5
%define MUON_PARAMETER_COUNT 8
%define FUSE_CHUNK_BYTES 0x10000000    ; 256 MiB staging (also < NASM resb 2GB cap)

section .data
    source_path db "tests/benchmark_schedule/nanochat_d24_speedrun_frontier_parameter_source_f32.bin", 0
    muon_ckpt_path db "tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin", 0
    out_path db "tests/benchmark_schedule/d24_fuse_promoted_source_f32.bin", 0
    stream_plan incbin "tests/benchmark_schedule/nanochat_d24_speedrun_frontier_parameter_stream_i64.bin"
    stream_plan_end:
    muon_plan incbin "tests/benchmark_schedule/nanochat_d24_speedrun_muon_matrix_plan_i64.bin"
    muon_plan_end:
    err_msg db "fuse_promote: failed", 10
    err_len equ $ - err_msg
    ok_msg db "fuse_promote: wrote on-device promoted source", 10
    ok_len equ $ - ok_msg

%define STREAM_ROWS ((stream_plan_end - stream_plan) / STREAM_ROW_BYTES)
%define MUON_ROWS ((muon_plan_end - muon_plan) / MUON_ROW_BYTES)

section .bss
    align 8
    cu_device resd 1
    cu_ctx resq 1
    d_source_in resq 1
    d_muon resq 1
    d_out resq 1
    io_fd resq 1
    cur_row resq 1                     ; loop counter in bss (cuda calls clobber regs)
    io_off resq 1
    h_chunk resb FUSE_CHUNK_BYTES

section .text
global _start
_start:
    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create

    ; device buffers
    lea rdi, [d_source_in]
    mov rsi, FUSE_SOURCE_BYTES
    call cuda_mem_alloc
    lea rdi, [d_muon]
    mov rsi, FUSE_OUT_BYTES
    call cuda_mem_alloc
    lea rdi, [d_out]
    mov rsi, FUSE_OUT_BYTES
    call cuda_mem_alloc
    ; zero the output so hole regions read as 0 (matches the ftruncated disk file)
    mov rdi, [d_out]
    xor rsi, rsi
    mov rdx, FUSE_OUT_BYTES
    call cuda_mem_set_d8

    ; load old source -> d_source_in
    mov rdi, source_path
    mov rsi, [d_source_in]
    mov rdx, FUSE_SOURCE_BYTES
    call load_to_device
    ; load the Muon checkpoint's param region -> d_muon (first FUSE_OUT_BYTES)
    mov rdi, muon_ckpt_path
    mov rsi, [d_muon]
    mov rdx, FUSE_OUT_BYTES
    call load_to_device

    ; ---- pass 1: stream copy  out[ckpt_off] = source[src_off], size pbc ----
    mov qword [cur_row], 0
.stream_loop:
    mov rax, [cur_row]
    cmp rax, STREAM_ROWS
    jge .stream_done
    imul rax, STREAM_ROW_BYTES
    lea r10, [stream_plan + rax]
    mov rdi, [d_out]
    add rdi, [r10 + STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rsi, [d_source_in]
    add rsi, [r10 + STREAM_SOURCE_BYTE_OFFSET * 8]
    mov rdx, [r10 + STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtod
    inc qword [cur_row]
    jmp .stream_loop
.stream_done:

    ; ---- pass 2: muon overlay  out[upd_off] = muon[upd_off], size pc*4 ----
    mov qword [cur_row], 0
.muon_loop:
    mov rax, [cur_row]
    cmp rax, MUON_ROWS
    jge .muon_done
    imul rax, MUON_ROW_BYTES
    lea r10, [muon_plan + rax]
    mov r11, [r10 + MUON_UPDATED_BYTE_OFFSET * 8]
    mov rdi, [d_out]
    add rdi, r11
    mov rsi, [d_muon]
    add rsi, r11
    mov rdx, [r10 + MUON_PARAMETER_COUNT * 8]
    shl rdx, 2
    call cuda_memcpy_dtod
    inc qword [cur_row]
    jmp .muon_loop
.muon_done:

    ; ---- write d_out -> disk in chunks (dtoh staging then pwrite) ----
    mov rdi, out_path
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js .err
    mov [io_fd], rax
    mov qword [io_off], 0
.write_loop:
    mov rax, FUSE_OUT_BYTES
    sub rax, [io_off]
    jz .write_done
    mov rdx, rax
    cmp rdx, FUSE_CHUNK_BYTES
    jbe .wr_sz
    mov rdx, FUSE_CHUNK_BYTES
.wr_sz:
    mov [cur_row], rdx                 ; stash chunk size (dtoh/pwrite clobber regs)
    mov rdi, h_chunk
    mov rsi, [d_out]
    add rsi, [io_off]
    call cuda_memcpy_dtoh
    mov rdi, [io_fd]
    mov rsi, h_chunk
    mov rdx, [cur_row]
    mov rcx, [io_off]
    call sys_pwrite
    cmp rax, [cur_row]
    jne .err
    mov rax, [io_off]
    add rax, [cur_row]
    mov [io_off], rax
    jmp .write_loop
.write_done:
    mov rdi, [io_fd]
    call sys_close
    mov rdi, 1
    mov rsi, ok_msg
    mov rdx, ok_len
    call sys_write
    xor rdi, rdi
    call sys_exit

.err:
    mov rdi, 2
    mov rsi, err_msg
    mov rdx, err_len
    call sys_write
    mov rdi, 1
    call sys_exit

; load_to_device(path=rdi, d_dst=rsi, total=rdx): chunked pread + htod
load_to_device:
    push r12
    push r13
    push r14
    push r15
    mov r13, rsi                       ; device base
    mov r14, rdx                       ; total
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .l_err
    mov r15, rax                       ; fd
    xor r12, r12                       ; offset
.l_loop:
    cmp r12, r14
    jae .l_done
    mov rdx, r14
    sub rdx, r12
    cmp rdx, FUSE_CHUNK_BYTES
    jbe .l_sz
    mov rdx, FUSE_CHUNK_BYTES
.l_sz:
    mov [io_off], rdx                  ; stash this chunk's size
    mov rdi, r15
    mov rsi, h_chunk
    mov rcx, r12
    call sys_pread
    cmp rax, [io_off]
    jne .l_err
    mov rdi, r13
    add rdi, r12
    mov rsi, h_chunk
    mov rdx, [io_off]
    call cuda_memcpy_htod
    add r12, [io_off]
    jmp .l_loop
.l_done:
    mov rdi, r15
    call sys_close
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.l_err:
    mov rdi, 2
    mov rsi, err_msg
    mov rdx, err_len
    call sys_write
    mov rdi, 1
    call sys_exit
