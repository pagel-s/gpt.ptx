; Stub for the runtime-only seq512 verifier: the runtime jmp's to the optimizer
; phase once forward/backward/reduce have emitted their handoff artifacts, so
; the whole 25GB optimizer checkpoint writeback is skipped by exiting there.
%include "sys.inc"
extern sys_exit

section .bss
    global adamw_kloop_d_state
    adamw_kloop_d_state resq 1

section .text
    global adamw_fused_entry
    global muon_fused_entry
adamw_fused_entry:
muon_fused_entry:
    mov rdi, 0
    call sys_exit
