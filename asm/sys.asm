; System Call Wrappers and Utilities

global sys_exit
global sys_print
global sys_open
global sys_read
global sys_pread
global sys_pwrite
global sys_ftruncate
global sys_lseek
global sys_write
global sys_close
global sys_mmap
global sys_munmap
global sys_clock_gettime
global print_uint
global assert

section .text

; void sys_exit(int code)
; rdi = exit code
sys_exit:
    mov rax, 231    ; SYS_EXIT_GROUP
    syscall

; void sys_print(const char* str, size_t len)
; rdi = str, rsi = len
sys_print:
    mov rdx, rsi    ; len
    mov rsi, rdi    ; str
    mov rdi, 2      ; STDERR
    mov rax, 1      ; SYS_WRITE
    syscall
    ret

; int sys_open(const char* pathname, int flags, int mode)
; rdi = pathname, rsi = flags, rdx = mode
sys_open:
    mov rax, 2      ; SYS_OPEN
    syscall
    ret

; ssize_t sys_read(int fd, void* buf, size_t count)
; rdi = fd, rsi = buf, rdx = count
sys_read:
    mov rax, 0      ; SYS_READ
    syscall
    ret

; off_t sys_lseek(int fd, off_t offset, int whence)
; rdi = fd, rsi = offset, rdx = whence
sys_lseek:
    mov rax, 8      ; SYS_LSEEK
    syscall
    ret

; ssize_t sys_pread(int fd, void* buf, size_t count, off_t offset)
; rdi = fd, rsi = buf, rdx = count, rcx = offset
sys_pread:
    mov r10, rcx    ; pread64 expects offset in r10
    mov rax, 17     ; SYS_PREAD64
    syscall
    ret

; ssize_t sys_pwrite(int fd, const void* buf, size_t count, off_t offset)
; rdi = fd, rsi = buf, rdx = count, rcx = offset
sys_pwrite:
    mov r10, rcx    ; pwrite64 expects offset in r10
    mov rax, 18     ; SYS_PWRITE64
    syscall
    ret

; int sys_ftruncate(int fd, off_t length)
; rdi = fd, rsi = length
sys_ftruncate:
    mov rax, 77     ; SYS_FTRUNCATE
    syscall
    ret

; ssize_t sys_write(int fd, const void* buf, size_t count)
; rdi = fd, rsi = buf, rdx = count
sys_write:
    mov rax, 1      ; SYS_WRITE
    syscall
    ret

; int sys_close(int fd)
; rdi = fd
sys_close:
    mov rax, 3      ; SYS_CLOSE
    syscall
    ret

; void* sys_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset)
; rdi = addr, rsi = length, rdx = prot, rcx = flags, r8 = fd, r9 = offset
sys_mmap:
    mov rax, 9      ; SYS_MMAP
    mov r10, rcx    ; sys_mmap expects flags in r10, not rcx
    syscall
    ret

; int sys_munmap(void* addr, size_t length)
; rdi = addr, rsi = length
sys_munmap:
    mov rax, 11     ; SYS_MUNMAP
    syscall
    ret

; int sys_clock_gettime(clockid_t clk_id, struct timespec* tp)
; rdi = clock id, rsi = timespec pointer
sys_clock_gettime:
    mov rax, 228    ; SYS_CLOCK_GETTIME
    syscall
    ret

; void print_uint(uint64_t val)
; rdi = val
; Prints integer followed by newline
print_uint:
    sub rsp, 24             ; Buffer for 20 chars + newline
    mov rax, rdi
    mov r8, 10
    lea rcx, [rsp + 22]
    mov byte [rcx], 10      ; newline
    mov rsi, 1              ; len

.loop:
    xor rdx, rdx
    div r8
    add dl, '0'
    dec rcx
    mov [rcx], dl
    inc rsi
    test rax, rax
    jnz .loop

    mov rdi, rcx            ; str
    call sys_print

    add rsp, 24
    ret

; void assert(bool cond, const char* msg, size_t len)
; rdi = cond (0 = fail, non-zero = pass)
; rsi = msg
; rdx = len
assert:
    test rdi, rdi
    jnz .pass
    mov rdi, rsi
    mov rsi, rdx
    call sys_print
    mov rdi, 1
    call sys_exit
.pass:
    ret
