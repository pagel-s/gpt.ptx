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
    h_grad resb FUSE_GRAD_BYTES     ; host staging (bss: zero-backed, not in binary)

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

    ; chunked read (SYS_READ caps at ~2GB/call) into the host staging buffer
    lea r12, [h_grad]
    mov r13, FUSE_GRAD_BYTES
.read_loop:
    test r13, r13
    jz .read_done
    mov rdi, [grad_fd]
    mov rsi, r12
    mov rdx, r13
    cmp rdx, 0x40000000
    jbe .rd_ok
    mov rdx, 0x40000000
.rd_ok:
    call sys_read
    test rax, rax
    jle .err
    add r12, rax
    sub r13, rax
    jmp .read_loop
.read_done:
    mov rdi, [grad_fd]
    call sys_close

    mov rdi, [fuse_grad_devptr]      ; upload once; the fused Muon dtod-copies slices
    lea rsi, [h_grad]
    mov rdx, FUSE_GRAD_BYTES
    call cuda_memcpy_htod

    jmp muon_fused_entry             ; hand off; Muon reuses fuse_ctx/fuse_module

.err:
    mov rdi, 2
    mov rsi, err_msg
    mov rdx, err_len
    call sys_write
    mov rdi, 1
    call sys_exit
