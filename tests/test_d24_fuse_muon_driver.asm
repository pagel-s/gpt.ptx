; Phase 3 S3 Slice 1 driver — isolates the Muon-side on-device gradient handoff
; from the 14k-line runtime. It fulfils the SAME contract the fused runtime will
; later provide: it creates a CUDA context + loads kernels.ptx into the shared
; globals fuse_ctx/fuse_module, uploads the disk frontier-reduced gradient into a
; resident device buffer (fuse_grad_devptr), then jmp's into muon_fused_entry.
; The fused Muon then device-copies each matrix-row gradient slice from that
; buffer (no per-row disk read) and writes its checkpoint. Verifying that
; checkpoint == standalone resident Muon (which reads the same bytes from disk)
; proves the handoff mechanism before wiring the real runtime.
;
; FUSE_GRAD_BYTES = byte size of the frontier-reduced gradient file (passed -D).
%include "sys.inc"
%include "cuda.inc"

; staging chunk for the disk->host->device upload. Kept well under 2GB so NASM's
; resb doesn't overflow (the full gradient is up to ~3GB) and under the SYS_READ
; per-call cap; each chunk is htod'd to the running device offset.
%define FUSE_CHUNK_BYTES 0x10000000     ; 256 MiB

extern sys_open
extern sys_read
extern sys_close
extern sys_write
extern sys_exit
extern muon_fused_entry

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    grad_file db "tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_f32.bin", 0
    err_msg db "fuse_muon_driver: setup failed", 10
    err_len equ $ - err_msg

section .bss
    align 8
    fuse_device resd 1
    grad_fd resq 1
    upload_off resq 1
    last_read resq 1
    h_chunk resb FUSE_CHUNK_BYTES   ; small host staging (streamed chunk-by-chunk)

; shared handoff globals (the fused Muon declares these extern)
global fuse_ctx
global fuse_module
global fuse_grad_devptr
    fuse_ctx resq 1
    fuse_module resq 1
    fuse_grad_devptr resq 1

section .text
global _start
_start:
    xor rdi, rdi
    call cuda_init
    lea rdi, [fuse_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [fuse_ctx]              ; create context straight into the shared global
    xor rsi, rsi
    mov edx, [fuse_device]
    call cuda_ctx_create
    lea rdi, [fuse_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data

    lea rdi, [fuse_grad_devptr]      ; resident buffer for the full frontier gradient
    mov rsi, FUSE_GRAD_BYTES
    call cuda_mem_alloc

    mov rdi, grad_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl .err
    mov [grad_fd], rax

    ; stream the file into the resident buffer chunk-by-chunk (loop state lives in
    ; bss because the htod wrapper clobbers callee-saved regs).
    mov qword [upload_off], 0
.up_loop:
    mov rax, FUSE_GRAD_BYTES
    sub rax, [upload_off]
    jz .up_done
    mov rdx, rax                     ; chunk = min(remaining, FUSE_CHUNK_BYTES)
    cmp rdx, FUSE_CHUNK_BYTES
    jbe .up_read
    mov rdx, FUSE_CHUNK_BYTES
.up_read:
    mov rdi, [grad_fd]
    lea rsi, [h_chunk]
    call sys_read                    ; rax = bytes read (may be a short read)
    test rax, rax
    jle .err
    mov [last_read], rax
    mov rdi, [fuse_grad_devptr]      ; htod this chunk to the running device offset
    add rdi, [upload_off]
    lea rsi, [h_chunk]
    mov rdx, [last_read]
    call cuda_memcpy_htod
    mov rax, [upload_off]
    add rax, [last_read]
    mov [upload_off], rax
    jmp .up_loop
.up_done:
    mov rdi, [grad_fd]
    call sys_close

    jmp muon_fused_entry             ; hand off; Muon reuses fuse_ctx/fuse_module

.err:
    mov rdi, 2
    mov rsi, err_msg
    mov rdx, err_len
    call sys_write
    mov rdi, 1
    call sys_exit
