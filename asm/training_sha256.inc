; Syscall-only training checkpoint integrity. FIPS 180-4 SHA-256, x86-64.
; A single private context is used by the serial checkpoint protocol.
section .rodata
training_sha256_initial:
    dd 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a
    dd 0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
training_sha256_k:
    dd 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5
    dd 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174
    dd 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da
    dd 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967
    dd 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85
    dd 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070
    dd 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3
    dd 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
section .bss
    alignb 8
training_sha256_state resd 8
training_sha256_words resd 64
training_sha256_pending resb 64
training_sha256_used resq 1
training_sha256_total resq 1
section .text
training_sha256_init:
    lea rsi, [training_sha256_initial]
    lea rdi, [training_sha256_state]
    mov ecx, 8
    rep movsd
    mov qword [training_sha256_used], 0
    mov qword [training_sha256_total], 0
    ret
; rsi=input, rdx=length. Preserve SysV nonvolatile registers.
training_sha256_update:
    add [training_sha256_total], rdx
.loop:
    test rdx, rdx
    jz .done
    mov rcx, [training_sha256_used]
    test rcx, rcx
    jnz .byte
    cmp rdx, 64
    jb .byte
    call training_sha256_block
    add rsi, 64
    sub rdx, 64
    jmp .loop
.byte:
    mov al, [rsi]
    mov [training_sha256_pending + rcx], al
    inc rsi
    dec rdx
    inc rcx
    mov [training_sha256_used], rcx
    cmp rcx, 64
    jne .loop
    push rsi
    lea rsi, [training_sha256_pending]
    call training_sha256_block
    pop rsi
    mov qword [training_sha256_used], 0
    jmp .loop
.done:
    ret
; rdi=32-byte destination. Completes and consumes the context.
training_sha256_final:
    push rbx
    push rdi
    mov rbx, [training_sha256_total]
    shl rbx, 3
    mov rcx, [training_sha256_used]
    mov byte [training_sha256_pending + rcx], 0x80
    inc rcx
    cmp rcx, 56
    jbe .pad
.extra:
    cmp rcx, 64
    je .extra_block
    mov byte [training_sha256_pending + rcx], 0
    inc rcx
    jmp .extra
.extra_block:
    lea rsi, [training_sha256_pending]
    call training_sha256_block
    xor ecx, ecx
.pad:
    cmp rcx, 56
    je .length
    mov byte [training_sha256_pending + rcx], 0
    inc rcx
    jmp .pad
.length:
    bswap rbx
    mov [training_sha256_pending + 56], rbx
    lea rsi, [training_sha256_pending]
    call training_sha256_block
    pop rdi
    xor ecx, ecx
.output:
    mov eax, [training_sha256_state + rcx*4]
    bswap eax
    mov [rdi + rcx*4], eax
    inc ecx
    cmp ecx, 8
    jb .output
    pop rbx
    ret
training_sha256_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rsi
    push rdx
    xor ecx, ecx
.load:
    mov eax, [rsi + rcx*4]
    bswap eax
    mov [training_sha256_words + rcx*4], eax
    inc ecx
    cmp ecx, 16
    jb .load
.expand:
    mov eax, [training_sha256_words + rcx*4 - 60]
    mov edx, eax
    mov ebx, eax
    ror eax, 7
    ror edx, 18
    shr ebx, 3
    xor eax, edx
    xor eax, ebx
    mov edx, [training_sha256_words + rcx*4 - 8]
    mov ebx, edx
    mov ebp, edx
    ror edx, 17
    ror ebx, 19
    shr ebp, 10
    xor edx, ebx
    xor edx, ebp
    add eax, edx
    add eax, [training_sha256_words + rcx*4 - 64]
    add eax, [training_sha256_words + rcx*4 - 28]
    mov [training_sha256_words + rcx*4], eax
    inc ecx
    cmp ecx, 64
    jb .expand
    mov r8d, [training_sha256_state]
    mov r9d, [training_sha256_state + 4]
    mov r10d, [training_sha256_state + 8]
    mov r11d, [training_sha256_state + 12]
    mov r12d, [training_sha256_state + 16]
    mov r13d, [training_sha256_state + 20]
    mov r14d, [training_sha256_state + 24]
    mov r15d, [training_sha256_state + 28]
    xor ebx, ebx
.round:
    mov eax, r12d
    mov edx, r12d
    mov ebp, r12d
    ror eax, 6
    ror edx, 11
    ror ebp, 25
    xor eax, edx
    xor eax, ebp
    mov edx, r13d
    xor edx, r14d
    and edx, r12d
    xor edx, r14d
    add eax, edx
    add eax, r15d
    add eax, [training_sha256_k + rbx*4]
    add eax, [training_sha256_words + rbx*4]
    mov edx, r8d
    mov ebp, r8d
    mov ecx, r8d
    ror edx, 2
    ror ebp, 13
    ror ecx, 22
    xor edx, ebp
    xor edx, ecx
    mov ebp, r8d
    or ebp, r9d
    and ebp, r10d
    mov ecx, r8d
    and ecx, r9d
    or ebp, ecx
    add edx, ebp
    mov r15d, r14d
    mov r14d, r13d
    mov r13d, r12d
    lea r12d, [r11d + eax]
    mov r11d, r10d
    mov r10d, r9d
    mov r9d, r8d
    lea r8d, [edx + eax]
    inc ebx
    cmp ebx, 64
    jb .round
    add [training_sha256_state], r8d
    add [training_sha256_state + 4], r9d
    add [training_sha256_state + 8], r10d
    add [training_sha256_state + 12], r11d
    add [training_sha256_state + 16], r12d
    add [training_sha256_state + 20], r13d
    add [training_sha256_state + 24], r14d
    add [training_sha256_state + 28], r15d
    pop rdx
    pop rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
