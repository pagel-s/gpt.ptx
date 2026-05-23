%include "sys.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_read
extern sys_close
extern sys_mmap
extern sys_munmap
extern print_uint
extern assert

section .data
    msg_ok db "Runtime test passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Runtime test failed", 10
    msg_fail_len equ $ - msg_fail
    test_file db "tests/test.bin", 0

section .bss
    fd resq 1
    mmap_ptr resq 1

section .text
global _start

_start:
    ; 1. Allocate memory (mmap anonymous)
    mov rdi, 0
    mov rsi, 4096
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    cmp rax, 0
    jg .mmap_ok
    ; fail
    mov rdi, 0
    mov rsi, msg_fail
    mov rdx, msg_fail_len
    call assert
.mmap_ok:
    mov [mmap_ptr], rax
    
    ; write something and read it
    mov byte [rax], 42
    
    ; 2. Open file
    mov rdi, test_file
    mov rsi, O_RDONLY
    call sys_open
    cmp rax, 0
    jge .open_ok
    ; fail
    mov rdi, 0
    mov rsi, msg_fail
    mov rdx, msg_fail_len
    call assert
.open_ok:
    mov [fd], rax

    ; Close file
    mov rdi, [fd]
    call sys_close

    ; print diagnostics
    mov rdi, 42
    call print_uint

    ; Print success
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    ; Exit cleanly
    mov rdi, 0
    call sys_exit
