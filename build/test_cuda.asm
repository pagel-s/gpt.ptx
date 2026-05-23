extern cuInit
global _start
section .text
_start:
    push rbp
    mov rbp, rsp
    and rsp, -16 ; align stack
    xor rdi, rdi
    call cuInit
    mov rsp, rbp
    pop rbp
    mov rax, 231
    mov rdi, 0
    syscall
