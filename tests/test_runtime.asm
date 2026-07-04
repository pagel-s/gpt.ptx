%include "sys.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_read
extern sys_pread
extern sys_pwrite
extern sys_write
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
    pwrite_file db "/tmp/minimalgpt_runtime_pwrite.bin", 0
    pwrite_payload db "XYZ"
    sequential_payload db "A"

section .bss
    fd resq 1
    mmap_ptr resq 1
    read_buf resb 8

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

    ; Positioned reads are required for checkpoint-indexed tensor streaming.
    ; Read "EST" without changing the shared file position.
    mov rdi, [fd]
    lea rsi, [read_buf]
    mov rdx, 3
    mov rcx, 1
    call sys_pread
    cmp rax, 3
    jne .fail
    cmp byte [read_buf + 0], 'E'
    jne .fail
    cmp byte [read_buf + 1], 'S'
    jne .fail
    cmp byte [read_buf + 2], 'T'
    jne .fail

    ; A sequential read must still start at byte zero.
    mov rdi, [fd]
    lea rsi, [read_buf]
    mov rdx, 4
    call sys_read
    cmp rax, 4
    jne .fail
    cmp dword [read_buf], 0x54534554
    jne .fail

    ; Close file
    mov rdi, [fd]
    call sys_close

    ; Positioned writes are required for checkpoint-indexed gradient/state
    ; persistence and must not advance the shared descriptor position.
    mov rdi, pwrite_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js .fail
    mov [fd], rax
    mov rdi, rax
    lea rsi, [pwrite_payload]
    mov rdx, 3
    mov rcx, 2
    call sys_pwrite
    cmp rax, 3
    jne .fail
    mov rdi, [fd]
    lea rsi, [sequential_payload]
    mov rdx, 1
    call sys_write
    cmp rax, 1
    jne .fail
    mov rdi, [fd]
    call sys_close
    mov rdi, pwrite_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .fail
    mov [fd], rax
    mov rdi, rax
    lea rsi, [read_buf]
    mov rdx, 5
    call sys_read
    cmp rax, 5
    jne .fail
    cmp byte [read_buf + 0], 'A'
    jne .fail
    cmp byte [read_buf + 1], 0
    jne .fail
    cmp byte [read_buf + 2], 'X'
    jne .fail
    cmp byte [read_buf + 3], 'Y'
    jne .fail
    cmp byte [read_buf + 4], 'Z'
    jne .fail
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

.fail:
    mov rdi, 0
    mov rsi, msg_fail
    mov rdx, msg_fail_len
    call assert
