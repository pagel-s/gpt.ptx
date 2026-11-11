; test_allreduce.asm — standalone hand-written inter-process GPU all-reduce primitive.
; De-risks the novel piece of multi-GPU data-parallel training: N processes (one per
; GPU) sum a device buffer across processes via a MAP_SHARED mmap + a spin barrier,
; with NO NCCL — only the libcuda driver API (dtoh -> host sum -> htod) + raw syscalls.
;
; Each process: cuInit -> cuDeviceGet(0) [CUDA_VISIBLE_DEVICES maps physical->0] ->
; ctx -> alloc d_buf[N] -> fill h_buf[i]=(rank+1)*1000+i -> htod -> dtoh into its
; shared slot -> BARRIER -> host-sum all slots -> htod sum -> BARRIER -> verify.
; Expected result[i] = sum_r((r+1)*1000+i) = world*(world+1)/2*1000 + world*i.
;
; argv: <rank> <world>.  Shared file (pre-truncated by the launcher) at SHM_PATH.

%include "sys.inc"

extern cuda_init
extern cuda_device_get
extern cuda_ctx_create
extern cuda_mem_alloc
extern cuda_memcpy_htod
extern cuda_memcpy_dtoh
extern sys_open
extern sys_mmap
extern sys_print
extern print_uint
extern sys_exit

%define N_ELEMS      1024
%define BUF_BYTES    (N_ELEMS * 4)
%define MAX_WORLD    8
%define BARRIER_OFF  0
%define BARRIER2_OFF 8
%define SLOTS_OFF    128
%define TOTAL_BYTES  (SLOTS_OFF + MAX_WORLD * BUF_BYTES)

section .rodata
    shm_path db "/mnt/STORAGE7/sebastian/allreduce_shm.bin", 0
    msg_pass db "ALLREDUCE PASS rank ", 0
    msg_pass_len equ $ - msg_pass
    msg_fail db "ALLREDUCE FAIL rank ", 0
    msg_fail_len equ $ - msg_fail
    msg_val  db " sample[0]=", 0
    msg_val_len equ $ - msg_val
    msg_exp  db " expected=", 0
    msg_exp_len equ $ - msg_exp
    msg_nl   db 10
    msg_open db "open shm failed", 10, 0
    msg_open_len equ $ - msg_open
    msg_mmap db "mmap failed", 10, 0
    msg_mmap_len equ $ - msg_mmap
    c_1000 dd 1000.0

section .bss
    align 8
    dev       resq 1
    ctx       resq 1
    d_buf     resq 1
    shm_ptr   resq 1
    my_rank   resq 1
    world     resq 1
    h_buf     resd N_ELEMS      ; fill / verify staging
    h_sum     resd N_ELEMS      ; accumulated sum

section .text
global _start

; ---- tiny atoi: rdi = char*, returns int in rax ----
atoi:
    xor rax, rax
    xor rcx, rcx
.next:
    mov cl, [rdi]
    test cl, cl
    je .done
    cmp cl, '0'
    jb .done
    cmp cl, '9'
    ja .done
    imul rax, rax, 10
    sub cl, '0'
    add rax, rcx
    inc rdi
    jmp .next
.done:
    ret

_start:
    ; --- parse argv[1]=rank, argv[2]=world (rsp points at argc on entry) ---
    mov rdi, [rsp + 16]          ; argv[1]
    call atoi
    mov [my_rank], rax
    mov rdi, [rsp + 24]          ; argv[2]
    call atoi
    mov [world], rax

    ; --- CUDA init on this process's (visible) device 0 ---
    xor rdi, rdi
    call cuda_init               ; cuInit(0)
    lea rdi, [dev]
    xor rsi, rsi
    call cuda_device_get         ; cuDeviceGet(&dev, 0)
    lea rdi, [ctx]
    xor rsi, rsi
    mov rdx, [dev]
    call cuda_ctx_create         ; cuCtxCreate(&ctx, 0, dev)
    lea rdi, [d_buf]
    mov rsi, BUF_BYTES
    call cuda_mem_alloc          ; cuMemAlloc(&d_buf, BUF_BYTES)

    ; --- fill h_buf[i] = (rank+1)*1000 + i ---
    mov rax, [my_rank]
    inc rax                      ; rank+1
    cvtsi2ss xmm1, rax           ; (rank+1)
    mulss xmm1, [c_1000]         ; (rank+1)*1000
    xor rcx, rcx
.fill_loop:
    cmp rcx, N_ELEMS
    jge .fill_done
    cvtsi2ss xmm0, ecx           ; i
    addss xmm0, xmm1             ; (rank+1)*1000 + i
    movss [h_buf + rcx*4], xmm0
    inc rcx
    jmp .fill_loop
.fill_done:
    mov rdi, [d_buf]
    lea rsi, [h_buf]
    mov rdx, BUF_BYTES
    call cuda_memcpy_htod        ; d_buf <- h_buf

    ; --- open + mmap the shared file (launcher pre-truncated to TOTAL_BYTES) ---
    lea rdi, [shm_path]
    mov rsi, 2                   ; O_RDWR
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .open_err
    mov r15, rax                 ; fd
    xor rdi, rdi                 ; addr = NULL
    mov rsi, TOTAL_BYTES
    mov rdx, 3                   ; PROT_READ|PROT_WRITE
    mov rcx, 1                   ; MAP_SHARED
    mov r8, r15                  ; fd
    xor r9, r9                   ; offset 0
    call sys_mmap
    cmp rax, -4096               ; mmap error range
    ja .mmap_err
    mov [shm_ptr], rax

    ; --- dtoh d_buf -> my shared slot ---
    mov rax, [shm_ptr]
    add rax, SLOTS_OFF
    mov rbx, [my_rank]
    imul rbx, BUF_BYTES
    add rax, rbx                 ; slot host ptr
    mov rdi, rax
    mov rsi, [d_buf]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtoh        ; slot <- d_buf

    ; --- BARRIER 1: all slots written before anyone sums ---
    mov rax, [shm_ptr]
    lock add qword [rax + BARRIER_OFF], 1
.bar1_spin:
    mov rcx, [rax + BARRIER_OFF]
    cmp rcx, [world]
    jl .bar1_wait
    jmp .bar1_done
.bar1_wait:
    pause
    jmp .bar1_spin
.bar1_done:

    ; --- host-sum: h_sum[i] = sum_r slot[r][i] ---
    xor rcx, rcx
.zero_loop:
    cmp rcx, N_ELEMS
    jge .zero_done
    mov dword [h_sum + rcx*4], 0
    inc rcx
    jmp .zero_loop
.zero_done:
    xor r12, r12                 ; r = rank index
.rank_loop:
    cmp r12, [world]
    jge .rank_done
    mov rax, [shm_ptr]
    add rax, SLOTS_OFF
    mov rbx, r12
    imul rbx, BUF_BYTES
    add rax, rbx                 ; slot[r] base
    xor rcx, rcx
.elem_loop:
    cmp rcx, N_ELEMS
    jge .elem_done
    movss xmm0, [h_sum + rcx*4]
    addss xmm0, [rax + rcx*4]
    movss [h_sum + rcx*4], xmm0
    inc rcx
    jmp .elem_loop
.elem_done:
    inc r12
    jmp .rank_loop
.rank_done:

    ; --- htod sum -> d_buf ---
    mov rdi, [d_buf]
    lea rsi, [h_sum]
    mov rdx, BUF_BYTES
    call cuda_memcpy_htod

    ; --- BARRIER 2: all done reading slots before teardown ---
    mov rax, [shm_ptr]
    lock add qword [rax + BARRIER2_OFF], 1
.bar2_spin:
    mov rcx, [rax + BARRIER2_OFF]
    cmp rcx, [world]
    jl .bar2_wait
    jmp .bar2_done
.bar2_wait:
    pause
    jmp .bar2_spin
.bar2_done:

    ; --- verify: dtoh d_buf, check [0] == world*(world+1)/2*1000 + world*0 ---
    lea rdi, [h_buf]
    mov rsi, [d_buf]
    mov rdx, BUF_BYTES
    call cuda_memcpy_dtoh
    ; expected[0] = world*(world+1)/2 * 1000
    mov rax, [world]
    mov rbx, [world]
    inc rbx
    imul rax, rbx                ; world*(world+1)
    shr rax, 1                   ; /2
    imul rax, 1000               ; * 1000
    mov r14, rax                 ; expected (integer)
    cvtsi2ss xmm2, rax           ; expected as float
    ; compare (integer-valued, exact in f32 for these magnitudes)
    movss xmm0, [h_buf]          ; result[0]
    cvtss2si r13, xmm0           ; round to int
    cmp r13, r14
    jne .fail

    ; PASS
    lea rdi, [msg_pass]
    mov rsi, msg_pass_len
    call sys_print
    mov rdi, [my_rank]
    call print_uint
    lea rdi, [msg_val]
    mov rsi, msg_val_len
    call sys_print
    mov rdi, r13
    call print_uint
    call print_nl
    xor rdi, rdi
    call sys_exit

.fail:
    lea rdi, [msg_fail]
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, [my_rank]
    call print_uint
    lea rdi, [msg_val]
    mov rsi, msg_val_len
    call sys_print
    mov rdi, r13
    call print_uint
    lea rdi, [msg_exp]
    mov rsi, msg_exp_len
    call sys_print
    mov rdi, r14
    call print_uint
    call print_nl
    mov rdi, 1
    call sys_exit

.open_err:
    lea rdi, [msg_open]
    mov rsi, msg_open_len
    call sys_print
    mov rdi, 1
    call sys_exit
.mmap_err:
    lea rdi, [msg_mmap]
    mov rsi, msg_mmap_len
    call sys_print
    mov rdi, 1
    call sys_exit

print_nl:
    lea rdi, [msg_nl]
    mov rsi, 1
    call sys_print
    ret
