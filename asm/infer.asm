%include "sys.inc"
%include "cuda.inc"
%include "tensor.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_read
extern sys_close
extern sys_mmap
extern sys_munmap
extern tensor_launch_kernel
extern print_uint

section .data
    msg_ok db "Inference completed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "Inference failed", 10
    msg_fail_len equ $ - msg_fail
    
    ptx_src incbin "ptx/kernels.ptx"
    db 0

    model_file db "tests/model/tiny_model.bin", 0
    prompt_file db "tests/model/prompt.bin", 0
    out_file db "tests/model/out_logits.bin", 0
    out_debug_emb db "tests/model/out_debug_emb.bin", 0
    out_debug_ln1 db "tests/model/out_debug_ln1.bin", 0
    out_debug_qkv db "tests/model/out_debug_qkv.bin", 0
    out_debug_layer0 db "tests/model/out_debug_layer0.bin", 0
    
    k_emb db "embedding", 0
    k_ln db "layernorm", 0
    k_qkv db "qkv_split", 0
    k_bmm_qk db "bmm_qk_trans", 0
    k_cms db "causal_mask_scale", 0
    k_sm db "softmax", 0
    k_bmm_sv db "bmm_sv", 0
    k_trans db "transpose_out", 0
    k_matmul db "naive_matmul", 0
    k_matmul_transb db "matmul_transb", 0
    k_r_add db "rowwise_add", 0
    k_gelu db "gelu", 0
    k_res db "residual_add", 0

section .bss
    alignb 16
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    
    ; Kernel functions
    f_emb resq 1
    f_ln resq 1
    f_qkv resq 1
    f_bmm_qk resq 1
    f_cms resq 1
    f_sm resq 1
    f_bmm_sv resq 1
    f_trans resq 1
    f_matmul resq 1
    f_matmul_transb resq 1
    f_r_add resq 1
    f_gelu resq 1
    f_res resq 1

    ; Config
    vocab_size resq 1
    max_seq_len resq 1
    hidden_dim resq 1
    num_heads resq 1
    num_layers resq 1
    seq_len resq 1
    
    ; File descriptor
    fd resq 1
    model_ptr resq 1
    
    ; Buffers
    prompt_buf resb 1024
    
    ; Device pointers for weights
    d_wte resq 1
    d_wpe resq 1
    
    ; Per layer weight ptrs (max 10 layers for tiny)
    ; Each layer has 12 pointers
    d_ln_1_w resq 10
    d_ln_1_b resq 10
    d_attn_qkv_w resq 10
    d_attn_qkv_b resq 10
    d_attn_proj_w resq 10
    d_attn_proj_b resq 10
    d_ln_2_w resq 10
    d_ln_2_b resq 10
    d_mlp_fc_w resq 10
    d_mlp_fc_b resq 10
    d_mlp_proj_w resq 10
    d_mlp_proj_b resq 10
    
    d_ln_f_w resq 1
    d_ln_f_b resq 1
    
    ; Activations
    alignb 16
    d_tokens resq 1
    d_x resq 1
    d_x_res resq 1
    d_x_ln resq 1
    d_qkv resq 1
    d_q resq 1
    d_k resq 1
    d_v resq 1
    d_scores resq 1
    d_attn_out resq 1
    d_mlp_fc resq 1
    
    ; General args
    k_desc resb KERNEL_DESC_SIZE
    k_args resq 8

section .text
global _start

; Macro for simplified CUDA mem alloc + copy
%macro ALLOC_COPY 3
    ; %1 = dest ptr, %2 = src (host), %3 = size
    lea rdi, [%1]
    mov rsi, %3
    call cuda_mem_alloc
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    call cuda_memcpy_htod
%endmacro

; Macro for simplified CUDA mem alloc
%macro ALLOC 2
    ; %1 = dest ptr, %2 = size
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

_start:
    ; Init CUDA
    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create

    ; Load module
    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data

    ; Get functions
    %macro GET_FUNC 2
        lea rdi, [%1]
        mov rsi, [cu_module]
        lea rdx, [%2]
        call cuda_module_get_function
    %endmacro
    GET_FUNC f_emb, k_emb
    GET_FUNC f_ln, k_ln
    GET_FUNC f_qkv, k_qkv
    GET_FUNC f_bmm_qk, k_bmm_qk
    GET_FUNC f_cms, k_cms
    GET_FUNC f_sm, k_sm
    GET_FUNC f_bmm_sv, k_bmm_sv
    GET_FUNC f_trans, k_trans
    GET_FUNC f_matmul, k_matmul
    GET_FUNC f_matmul_transb, k_matmul_transb
    GET_FUNC f_r_add, k_r_add
    GET_FUNC f_gelu, k_gelu
    GET_FUNC f_res, k_res

    ; 1. Load config and weights
    mov rdi, model_file
    mov rsi, O_RDONLY
    mov rdx, 0
    call sys_open
    mov [fd], rax

    ; Read into anonymous mmap (alloc 1MB for tiny model)
    mov rdi, 0
    mov rsi, 1048576
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov [model_ptr], rax

    mov rdi, [fd]
    mov rsi, [model_ptr]
    mov rdx, 1048576
    call sys_read
    
    mov rdi, [fd]
    call sys_close

    ; Parse header
    mov rbx, [model_ptr]
    add rbx, 8 ; skip magic+version
    
    xor rax, rax
    mov eax, [rbx]
    mov [vocab_size], rax
    
    xor rax, rax
    mov eax, [rbx+4]
    mov [max_seq_len], rax
    
    xor rax, rax
    mov eax, [rbx+8]
    mov [hidden_dim], rax
    
    xor rax, rax
    mov eax, [rbx+12]
    mov [num_heads], rax
    
    xor rax, rax
    mov eax, [rbx+16]
    mov [num_layers], rax
    add rbx, 20

    ; Helper values
    mov eax, [hidden_dim]
    mov r12d, eax ; r12d = hidden_dim
    imul r12d, 4  ; bytes
    
    mov eax, [vocab_size]
    imul eax, r12d
    mov r13d, eax ; wte size

    ALLOC_COPY d_wte, rbx, r13
    add rbx, r13
    
    mov eax, [max_seq_len]
    imul eax, r12d
    mov r13d, eax ; wpe size
    
    ALLOC_COPY d_wpe, rbx, r13
    add rbx, r13

    ; Layers loop
    mov r14d, 0 ; layer index
.load_layer:
    cmp r14d, [num_layers]
    jge .load_ln_f

    ; ln_1_w
    mov r13d, r12d
    ALLOC_COPY d_ln_1_w + r14*8, rbx, r13
    add rbx, r13
    ; ln_1_b
    ALLOC_COPY d_ln_1_b + r14*8, rbx, r13
    add rbx, r13
    
    ; attn_qkv_w (hidden_dim * 3*hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, 3
    imul r13d, r12d
    ALLOC_COPY d_attn_qkv_w + r14*8, rbx, r13
    add rbx, r13
    
    ; attn_qkv_b (3*hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, 3
    imul r13d, 4
    ALLOC_COPY d_attn_qkv_b + r14*8, rbx, r13
    add rbx, r13
    
    ; attn_proj_w (hidden_dim * hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, r12d
    ALLOC_COPY d_attn_proj_w + r14*8, rbx, r13
    add rbx, r13
    
    ; attn_proj_b (hidden_dim * 4)
    mov r13d, r12d
    ALLOC_COPY d_attn_proj_b + r14*8, rbx, r13
    add rbx, r13
    
    ; ln_2_w
    ALLOC_COPY d_ln_2_w + r14*8, rbx, r13
    add rbx, r13
    ; ln_2_b
    ALLOC_COPY d_ln_2_b + r14*8, rbx, r13
    add rbx, r13
    
    ; mlp_fc_w (hidden_dim * 4*hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, 4
    imul r13d, r12d
    ALLOC_COPY d_mlp_fc_w + r14*8, rbx, r13
    add rbx, r13
    
    ; mlp_fc_b (4*hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, 4
    imul r13d, 4
    ALLOC_COPY d_mlp_fc_b + r14*8, rbx, r13
    add rbx, r13
    
    ; mlp_proj_w (4*hidden_dim * hidden_dim * 4)
    mov r13d, [hidden_dim]
    imul r13d, 4
    imul r13d, r12d
    ALLOC_COPY d_mlp_proj_w + r14*8, rbx, r13
    add rbx, r13
    
    ; mlp_proj_b (hidden_dim * 4)
    mov r13d, r12d
    ALLOC_COPY d_mlp_proj_b + r14*8, rbx, r13
    add rbx, r13

    inc r14d
    jmp .load_layer

.load_ln_f:
    mov r13d, r12d
    ALLOC_COPY d_ln_f_w, rbx, r13
    add rbx, r13
    ALLOC_COPY d_ln_f_b, rbx, r13
    add rbx, r13

    ; 2. Read prompt
    mov rdi, prompt_file
    mov rsi, O_RDONLY
    mov rdx, 0
    call sys_open
    mov [fd], rax
    
    mov rdi, [fd]
    lea rsi, [prompt_buf]
    mov rdx, 1024
    call sys_read
    
    mov rdi, [fd]
    call sys_close
    
    ; seq_len is 8. bytes = 32
    mov qword [seq_len], 8
    
    ; Allocate device acts
    ALLOC d_tokens, 32
    
    ; H2D Prompt
    mov rdi, [d_tokens]
    lea rsi, [prompt_buf]
    mov rdx, 32
    call cuda_memcpy_htod
    
    ; Allocate d_x, d_x_res, d_x_ln, d_qkv, etc
    xor rax, rax
    mov eax, 8 ; seq_len
    xor rbx, rbx
    mov ebx, [hidden_dim]
    imul rax, rbx
    imul rax, 4
    mov r13, rax ; seq_len * hidden_dim * 4
    
    ALLOC d_x, r13
    ALLOC d_x_res, r13
    ALLOC d_x_ln, r13
    
    mov rax, r13
    imul rax, 3
    mov r14, rax
    ALLOC d_qkv, r14
    
    ALLOC d_q, r13
    ALLOC d_k, r13
    ALLOC d_v, r13
    ALLOC d_attn_out, r13
    
    mov rax, 8
    imul rax, 8
    xor rbx, rbx
    mov ebx, [num_heads]
    imul rax, rbx
    imul rax, 4
    mov r14, rax
    ALLOC d_scores, r14
    
    mov rax, 8
    xor rbx, rbx
    mov ebx, [hidden_dim]
    imul rax, rbx
    imul rax, 4
    imul rax, 4
    mov r14, rax
    ALLOC d_mlp_fc, r14

    ;;;;;;;;;;;;;;;; INFERENCE START ;;;;;;;;;;;;;;;;

    ; 1. Embedding
    ; grid: seq_len x 1, block: hidden_dim
    mov rax, [f_emb]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_GRID_Z], 1
    mov eax, [hidden_dim]
    mov [k_desc + K_BLOCK_X], eax
    mov dword [k_desc + K_BLOCK_Y], 1
    mov dword [k_desc + K_BLOCK_Z], 1
    mov dword [k_desc + K_SHARED], 0
    
    lea rax, [d_wte]
    mov [k_args + 0], rax
    lea rax, [d_wpe]
    mov [k_args + 8], rax
    lea rax, [d_tokens]
    mov [k_args + 16], rax
    lea rax, [d_x]
    mov [k_args + 24], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 32], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    call cuda_ctx_synchronize

    ; Layer loop
    mov r14d, 0
.infer_layer:
    cmp r14d, [num_layers]
    jge .infer_ln_f
    
    ; -> x_res = x (wait, we do residual manually later, just use x)
    
    ; DEBUG DUMP d_x BEFORE LN1
    cmp r14d, 0
    jne .skip_dump_emb
    mov rdi, out_debug_emb
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, 0
    mov rsi, 2048
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov r15, rax
    mov rdi, r15
    mov rsi, [d_x]
    mov rdx, 2048
    call cuda_memcpy_dtoh
    mov rdi, [fd]
    mov rsi, r15
    mov rdx, 2048
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, r15
    mov rsi, 2048
    call sys_munmap
.skip_dump_emb:

    ; layernorm(x, w, b, x_ln)
    mov rax, [f_ln]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8 ; seq_len
    mov dword [k_desc + K_BLOCK_X], 32 ; can be anything
    
    lea rax, [d_x]
    mov [k_args + 0], rax
    lea rax, [d_ln_1_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_ln_1_b + r14*8]
    mov [k_args + 16], rax
    lea rax, [d_x_ln]
    mov [k_args + 24], rax
    
    ; eps = 1e-5 = 0x3727c5ac
    mov eax, 0x3727c5ac
    push rax
    mov rax, rsp
    mov [k_args + 48], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 32], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    call cuda_ctx_synchronize

    ; Dump ln1
    cmp r14d, 0
    jne .skip_dump_ln1
    mov rdi, out_debug_ln1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax

    mov rdi, 0
    mov rsi, 2048
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov r15, rax

    mov rdi, r15
    mov rsi, [d_x_ln]
    mov rdx, 2048
    call cuda_memcpy_dtoh

    mov rdi, [fd]
    mov rsi, r15
    mov rdx, 2048
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, r15
    mov rsi, 2048
    call sys_munmap
.skip_dump_ln1:

    ; layernorm(x, w, b, x_ln)
    ; attn_qkv = naive_matmul(x_ln, qkv_w)
    mov rax, [f_matmul]
    mov [k_desc + K_FUNC], rax
    mov eax, [hidden_dim]
    imul eax, 3
    mov [k_desc + K_GRID_X], eax ; N_mat = 3*hidden_dim
    mov dword [k_desc + K_GRID_Y], 8 ; M = seq_len
    mov dword [k_desc + K_BLOCK_X], 1 ; simple
    
    lea rax, [d_x_ln]
    mov [k_args + 0], rax
    lea rax, [d_attn_qkv_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_qkv]
    mov [k_args + 16], rax
    
    mov eax, [hidden_dim]
    imul eax, 3
    push rax ; N_mat
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [hidden_dim] ; K
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len] ; M
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; rowwise_add bias
    mov rax, [f_r_add]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8 ; 8 * 256 = 2048 threads > 1536
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_qkv]
    mov [k_args + 0], rax
    lea rax, [d_attn_qkv_b + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_qkv]
    mov [k_args + 16], rax
    
    mov eax, [hidden_dim]
    imul eax, 3
    push rax ; C
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len] ; R
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    call cuda_ctx_synchronize
    
    ; Dump d_qkv here!
    cmp r14d, 0
    jne .skip_dump_qkv
    mov rdi, out_debug_qkv
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, 0
    mov rsi, 8192
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov r15, rax
    mov rdi, r15
    mov rsi, [d_qkv]
    mov rdx, 6144
    call cuda_memcpy_dtoh
    mov rdi, [fd]
    mov rsi, r15
    mov rdx, 6144
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    mov rdi, r15
    mov rsi, 8192
    call sys_munmap
.skip_dump_qkv:
    
    ; qkv_split
    mov rax, [f_qkv]
    mov [k_desc + K_FUNC], rax
    mov eax, [num_heads]
    mov [k_desc + K_GRID_X], eax
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax
    mov eax, [hidden_dim]
    xor edx, edx
    div dword [num_heads]
    mov r15d, eax ; r15d = head_dim
    mov [k_desc + K_BLOCK_X], r15d
    
    lea rax, [d_qkv]
    mov [k_args + 0], rax
    lea rax, [d_q]
    mov [k_args + 8], rax
    lea rax, [d_k]
    mov [k_args + 16], rax
    lea rax, [d_v]
    mov [k_args + 24], rax
    
    push r15 ; head_dim
    mov rax, rsp
    mov [k_args + 48], rax
    push qword [num_heads]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 32], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; bmm_qk_trans
    mov rax, [f_bmm_qk]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_BLOCK_X], 8 ; seq_len
    
    lea rax, [d_q]
    mov [k_args + 0], rax
    lea rax, [d_k]
    mov [k_args + 8], rax
    lea rax, [d_scores]
    mov [k_args + 16], rax
    
    push r15 ; head_dim
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [num_heads]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; causal_mask_scale
    mov rax, [f_cms]
    mov [k_desc + K_FUNC], rax
    
    lea rax, [d_scores]
    mov [k_args + 0], rax
    lea rax, [d_scores]
    mov [k_args + 8], rax
    
    ; scale = 1.0 / sqrt(head_dim = 16) = 1.0 / 4 = 0.25 = 0x3e800000
    mov eax, 0x3e800000
    push rax
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [num_heads]
    mov rax, rsp
    mov [k_args + 24], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 16], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; softmax
    mov rax, [f_sm]
    mov [k_desc + K_FUNC], rax
    mov eax, 8
    imul eax, [num_heads]
    mov [k_desc + K_GRID_X], eax ; R = num_heads * seq_len
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_BLOCK_X], 1
    
    lea rax, [d_scores]
    mov [k_args + 0], rax
    lea rax, [d_scores]
    mov [k_args + 8], rax
    
    push qword [seq_len] ; C = seq_len
    mov rax, rsp
    mov [k_args + 24], rax
    
    mov eax, 8
    imul eax, [num_heads]
    push rax ; R
    mov rax, rsp
    mov [k_args + 16], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    ; bmm_sv
    mov rax, [f_bmm_sv]
    mov [k_desc + K_FUNC], rax
    mov eax, [num_heads]
    mov [k_desc + K_GRID_X], eax
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax
    mov [k_desc + K_BLOCK_X], r15d ; head_dim
    
    lea rax, [d_scores]
    mov [k_args + 0], rax
    lea rax, [d_v]
    mov [k_args + 8], rax
    lea rax, [d_attn_out]
    mov [k_args + 16], rax
    
    push r15 ; head_dim
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [num_heads]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; transpose_out
    mov rax, [f_trans]
    mov [k_desc + K_FUNC], rax
    mov eax, [seq_len]
    mov [k_desc + K_GRID_X], eax
    mov eax, [num_heads]
    mov [k_desc + K_GRID_Y], eax
    mov [k_desc + K_BLOCK_X], r15d
    
    lea rax, [d_attn_out]
    mov [k_args + 0], rax
    lea rax, [d_qkv] ; reuse d_qkv as out buffer since it's large enough
    mov [k_args + 8], rax
    
    push r15
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [num_heads]
    mov rax, rsp
    mov [k_args + 24], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 16], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; attn_proj
    mov rax, [f_matmul]
    mov [k_desc + K_FUNC], rax
    mov eax, [hidden_dim]
    mov [k_desc + K_GRID_X], eax ; N_mat
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax ; M
    mov dword [k_desc + K_BLOCK_X], 1
    
    lea rax, [d_qkv]
    mov [k_args + 0], rax
    lea rax, [d_attn_proj_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_x_ln] ; reuse d_x_ln
    mov [k_args + 16], rax
    
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; rowwise add bias
    mov rax, [f_r_add]
    mov [k_desc + K_FUNC], rax
    mov eax, [hidden_dim]
    mov [k_desc + K_GRID_X], eax ; M*N ? No, r_add grid is total elements. M*N = 8*64 = 512
    mov dword [k_desc + K_GRID_X], 2
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_x_ln]
    mov [k_args + 0], rax
    lea rax, [d_attn_proj_b + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_x_ln]
    mov [k_args + 16], rax
    
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    ; residual_add: x = x + x_ln
    mov rax, [f_res]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 2 ; 512 total
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_x]
    mov [k_args + 0], rax
    lea rax, [d_x_ln]
    mov [k_args + 8], rax
    lea rax, [d_x]
    mov [k_args + 16], rax
    
    mov eax, [seq_len]
    imul eax, [hidden_dim]
    push rax
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 8
    
    ; mlp ln_2
    mov rax, [f_ln]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8 ; seq_len
    mov dword [k_desc + K_BLOCK_X], 32 ; whatever
    
    lea rax, [d_x]
    mov [k_args + 0], rax
    lea rax, [d_ln_2_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_ln_2_b + r14*8]
    mov [k_args + 16], rax
    lea rax, [d_x_ln]
    mov [k_args + 24], rax
    
    mov eax, 0x3727c5ac
    push rax
    mov rax, rsp
    mov [k_args + 48], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 32], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; mlp fc
    mov rax, [f_matmul]
    mov [k_desc + K_FUNC], rax
    mov eax, [hidden_dim]
    imul eax, 4
    mov [k_desc + K_GRID_X], eax ; N_mat
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax ; M
    mov dword [k_desc + K_BLOCK_X], 1
    
    lea rax, [d_x_ln]
    mov [k_args + 0], rax
    lea rax, [d_mlp_fc_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_mlp_fc]
    mov [k_args + 16], rax
    
    mov eax, [hidden_dim]
    imul eax, 4
    push rax
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; fc bias
    mov rax, [f_r_add]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8 ; 8 * 256 = 2048 elements
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_mlp_fc]
    mov [k_args + 0], rax
    lea rax, [d_mlp_fc_b + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_mlp_fc]
    mov [k_args + 16], rax
    
    mov eax, [hidden_dim]
    imul eax, 4
    push rax
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    ; gelu
    mov rax, [f_gelu]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_mlp_fc]
    mov [k_args + 0], rax
    lea rax, [d_mlp_fc]
    mov [k_args + 8], rax
    
    mov eax, [hidden_dim]
    imul eax, 4
    imul eax, [seq_len]
    push rax
    mov rax, rsp
    mov [k_args + 16], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 8
    
    ; mlp proj
    mov rax, [f_matmul]
    mov [k_desc + K_FUNC], rax
    mov eax, [hidden_dim]
    mov [k_desc + K_GRID_X], eax ; N_mat
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax ; M
    mov dword [k_desc + K_BLOCK_X], 1
    
    lea rax, [d_mlp_fc]
    mov [k_args + 0], rax
    lea rax, [d_mlp_proj_w + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_x_ln] ; reuse x_ln
    mov [k_args + 16], rax
    
    push qword [hidden_dim] ; N_mat
    mov rax, rsp
    mov [k_args + 40], rax
    mov eax, [hidden_dim]
    imul eax, 4
    push rax ; K
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len] ; M
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24
    
    ; proj bias
    mov rax, [f_r_add]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 2 ; 512 total elements
    mov dword [k_desc + K_GRID_Y], 1
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_x_ln]
    mov [k_args + 0], rax
    lea rax, [d_mlp_proj_b + r14*8]
    mov [k_args + 8], rax
    lea rax, [d_x_ln]
    mov [k_args + 16], rax
    
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 16
    
    ; residual_add
    mov rax, [f_res]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 2
    mov dword [k_desc + K_BLOCK_X], 256
    
    lea rax, [d_x]
    mov [k_args + 0], rax
    lea rax, [d_x_ln]
    mov [k_args + 8], rax
    lea rax, [d_x]
    mov [k_args + 16], rax
    
    mov eax, [seq_len]
    imul eax, [hidden_dim]
    push rax
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 8
    
    ; Dump layer 0
    cmp r14d, 0
    jne .skip_dump_layer0
    call cuda_ctx_synchronize
    mov rdi, out_debug_layer0
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax
    mov rdi, 0
    mov rsi, 2048
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov r15, rax
    mov rdi, r15
    mov rsi, [d_x]
    mov rdx, 2048
    call cuda_memcpy_dtoh
    mov rdi, [fd]
    mov rsi, r15
    mov rdx, 2048
    mov rax, 1
    syscall
    mov rdi, [fd]
    call sys_close
    
    mov rdi, r15
    mov rsi, 2048
    call sys_munmap
.skip_dump_layer0:
    
    inc r14d
    jmp .infer_layer

.infer_ln_f:
    ; ln_f
    mov rax, [f_ln]
    mov [k_desc + K_FUNC], rax
    mov dword [k_desc + K_GRID_X], 8 ; seq_len
    mov dword [k_desc + K_BLOCK_X], 32 ; whatever
    
    lea rax, [d_x]
    mov [k_args + 0], rax
    lea rax, [d_ln_f_w]
    mov [k_args + 8], rax
    lea rax, [d_ln_f_b]
    mov [k_args + 16], rax
    lea rax, [d_x_ln] ; output
    mov [k_args + 24], rax
    
    mov eax, 0x3727c5ac ; eps
    push rax
    mov rax, rsp
    mov [k_args + 48], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 32], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24

    ; lm_head
    ; x_ln is [seq_len, hidden_dim]
    ; wte is [vocab_size, hidden_dim]
    ; matmul_transb
    mov rax, [f_matmul_transb]
    mov [k_desc + K_FUNC], rax
    mov eax, [vocab_size]
    mov [k_desc + K_GRID_X], eax ; N_mat
    mov eax, [seq_len]
    mov [k_desc + K_GRID_Y], eax ; M
    mov dword [k_desc + K_BLOCK_X], 1
    
    lea rax, [d_x_ln]
    mov [k_args + 0], rax
    lea rax, [d_wte]
    mov [k_args + 8], rax
    lea rax, [d_x] ; reuse d_x for final logits
    mov [k_args + 16], rax
    
    push qword [vocab_size]
    mov rax, rsp
    mov [k_args + 40], rax
    push qword [hidden_dim]
    mov rax, rsp
    mov [k_args + 32], rax
    push qword [seq_len]
    mov rax, rsp
    mov [k_args + 24], rax
    
    lea rdi, [k_desc]
    lea rsi, [k_args]
    call tensor_launch_kernel
    add rsp, 24

    call cuda_ctx_synchronize

    ; 6. Dump output
    mov rdi, out_file
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [fd], rax

    ; map host mem for logits
    mov rdi, 0
    mov rsi, 2048 ; 8 * 64 * 4
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    mov r9, 0
    call sys_mmap
    mov r15, rax

    mov rdi, r15
    mov rsi, [d_x]
    mov rdx, 2048
    call cuda_memcpy_dtoh

    mov rdi, [fd]
    mov rsi, r15
    mov rdx, 2048
    mov rax, 1 ; SYS_WRITE
    syscall

    mov rdi, [fd]
    call sys_close

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print

    mov rdi, 0
    call sys_exit
