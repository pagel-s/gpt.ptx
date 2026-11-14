%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_pread
extern sys_pwrite
extern sys_write
extern sys_close
extern sys_print

%ifndef PLAN_ROWS
%define PLAN_ROWS 12
%endif
%define PLAN_FIELDS 15
%define PLAN_ROW_BYTES (PLAN_FIELDS * 8)
%ifndef GATE_DIM0
%define GATE_DIM0 12
%endif
%ifndef GATE_DIM1
%define GATE_DIM1 12
%endif
%ifndef GATE_VALUES
%define GATE_VALUES 144
%endif
%define GATE_BYTES (GATE_VALUES * 4)
%ifndef FACTOR_VALUES
%define FACTOR_VALUES 12
%endif
%define FACTOR_BYTES (FACTOR_VALUES * 4)
%ifndef GATE_POLAR_TALL
%define GATE_POLAR_TALL 0
%endif
%ifndef GATE_VARIANCE_TALL
%define GATE_VARIANCE_TALL 1
%endif
%ifndef LARGE_DIM
%define LARGE_DIM 1536
%endif
%define LARGE_VALUES (LARGE_DIM * LARGE_DIM)
%define LARGE_BYTES (LARGE_VALUES * 4)
%define LARGE_FACTOR_BYTES (LARGE_DIM * 4)
%ifndef MAX_DIM
%define MAX_DIM 6144
%endif
%define MAX_VALUES (MAX_DIM * LARGE_DIM)
%define MAX_BYTES (MAX_VALUES * 4)
%define MAX_FACTOR_BYTES (MAX_DIM * 4)
%ifndef MATRIX_PLAN_ROWS
%define MATRIX_PLAN_ROWS 156
%endif
%define SCHEDULE_FIELDS 7
%define SCHEDULE_GROUPS 10
%define SCHEDULE_GROUP_BYTES (SCHEDULE_FIELDS * 4)
%define SCHEDULE_STEP_BYTES (SCHEDULE_GROUPS * SCHEDULE_GROUP_BYTES)
%ifndef GROUP_ID
%define GROUP_ID 6
%endif
; >1 selects the resident multi-step path: the full param+momentum+factored-
; second optimizer state (~11GB) is held on the GPU across N steps and written
; to the checkpoint once at the end (default 1 = the original single-step,
; per-matrix disk-carried path, byte-unchanged).
%ifndef MUON_RESIDENT_STEPS
%define MUON_RESIDENT_STEPS 1
%endif
; the resident block is assembled for multi-step resident runs AND for the K-loop
; (which drives one resident step per outer iteration).
%ifdef FUSE_KLOOP
%define MUON_RESIDENT_BLOCK 1
%elif MUON_RESIDENT_STEPS > 1
%define MUON_RESIDENT_BLOCK 1
%else
%define MUON_RESIDENT_BLOCK 0
%endif
%ifndef FUSE_KLOOP_STEPS
%define FUSE_KLOOP_STEPS 1
%endif
%ifdef FUSE_KLOOP
%ifdef FUSE_MUON
%define MUON_STEP_GRAPH 1
%define MUON_FUSED_POINTWISE 1
extern cuda_graph_region_begin
extern cuda_graph_region_end
extern cuda_graph_region_destroy
%endif
%endif

%ifndef MUON_GATE_PLAN_BIN
%define MUON_GATE_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_muon_gate_plan_i64.bin"
%endif
%ifndef MUON_MATRIX_PLAN_BIN
%define MUON_MATRIX_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_muon_matrix_plan_i64.bin"
%endif
%ifndef OPTIMIZER_SCHEDULE_BIN
%define OPTIMIZER_SCHEDULE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_schedule_f32.bin"
%endif
%ifndef PARAMETER_SOURCE_BIN
%define PARAMETER_SOURCE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_frontier_parameter_source_f32.bin"
%endif

%define PLAN_ORDINAL 0
%define PLAN_LAYER 1
%define PLAN_SOURCE_OFFSET 4
%define PLAN_GRADIENT_OFFSET 5
%define PLAN_MOMENTUM_OFFSET 6
%define PLAN_SECOND_OFFSET 7
%define PLAN_PARAMETER_COUNT 8
%define PLAN_FACTOR_COUNT 9
%define PLAN_DIM0 10
%define PLAN_DIM1 11
%define PLAN_GROUP 12
%define PLAN_POLAR_TALL 13
%define PLAN_VARIANCE_TALL 14

section .data
    msg_ok db "D24 Muon gate optimizer pass completed", 10
    msg_ok_len equ $ - msg_ok
%ifdef MUON_STEP_GRAPH
    muon_step_graph dq 0
%endif
%ifdef MUON_POLAR_GRAPHS
    ; Four shapes share persistent scratch, but have different kernel dimensions.
    ; These handles are invocation-local and destroyed before scratch is freed.
    muon_polar_graphs times 4 dq 0
%endif
    ptx_src incbin "ptx/kernels.ptx"
    db 0

    momentum_name db "muon_momentum_nesterov_f32", 0
%ifdef MUON_FUSED_POINTWISE
%ifdef MUON_STEP_GRAPH
    momentum_row_name db "muon_momentum_row_square_schedule_f32", 0
    apply_cautious_name db "muon_apply_variance_cautious_schedule_f32", 0
%else
    momentum_row_name db "muon_momentum_row_square_warp_f32", 0
    apply_cautious_name db "muon_apply_variance_cautious_f32", 0
%endif
%endif
    row_square_name db "muon_row_square_warp_f32", 0
    reduce_name db "muon_reduce_sum_warp_f32", 0
    normalize_name db "muon_normalize_f32", 0
    gram_name db "muon_gram_symmetric32_f32", 0
    gram_reduce32_name db "muon_tall_gram_reduce32_f32", 0
    gram_reduce32_k16_name db "muon_tall_gram_reduce32_k16_f32", 0
    gram_square_poly_name db "muon_gram_square_polynomial32_f32", 0
    gram_reduce16_name db "muon_tall_gram_reduce16_f32", 0
    gram_split4_tail_name db "muon_gram_split4_symmetric32_async_f32", 0
    gram_split4_name db "muon_gram_split4_symmetric64_async_f32", 0
    gram_split4_k16_name db "muon_gram_split4_symmetric64_k16_async_f32", 0
    gram_split4_small_name db "muon_gram_split4_symmetric32_f32", 0
    polynomial_reduce4_name db "muon_polynomial_reduce4_f32", 0
    gram_reduce4_name db "muon_gram_reduce4_f32", 0
    gram64_name db "muon_gram_wide64_f32", 0
    gram_tall64_name db "muon_gram_tall64_f32", 0
    matmul_name db "muon_product32_f32", 0
    matmul_square_split4_name db "muon_product64x64_split4_async_f32", 0
    matmul_wide_split4_name db "muon_product128x32_split4_async_f32", 0
    matmul_split4_name db "muon_product64x32_split4_async_f32", 0
    matmul64_name db "muon_product64x32_async_f32", 0
    matmul128_name db "muon_product128x32_async_f32", 0
    matmul_async32_name db "muon_product32_async_f32", 0
    matmul_square64_name db "muon_product64x64_async_f32", 0
    combine_name db "muon_polar_combine_f32", 0
    polar_update_name db "muon_polar_update_f32", 0
    variance_name db "muon_factored_variance_f32", 0
    variance_columns_name db "muon_factored_variance_columns_f32", 0
    variance_row_name db "muon_factored_variance_row_f32", 0
%ifdef MUON_STEP_GRAPH
    variance_update_name db "muon_variance_update_schedule_f32", 0
%else
    variance_update_name db "muon_variance_update_f32", 0
%endif
    apply_variance_name db "muon_apply_variance_f32", 0
    cautious_name db "muon_cautious_update_f32", 0

    gate_plan_in incbin MUON_GATE_PLAN_BIN
    matrix_plan_in incbin MUON_MATRIX_PLAN_BIN
    ; One compiled schedule is shared with AdamW and the resume validator.
%ifdef FUSE_KLOOP
    global training_schedule, training_schedule_bytes
training_schedule:
%endif
    optimizer_schedule_in incbin OPTIMIZER_SCHEDULE_BIN
%ifdef FUSE_KLOOP
training_schedule_bytes dq $ - optimizer_schedule_in
%endif
    parameter_source_file db PARAMETER_SOURCE_BIN, 0
    gradient_file db "tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_f32.bin", 0
    param_out_file db "tests/benchmark_schedule/d24_muon_gate_param_gpu_f32.bin", 0
    momentum_out_file db "tests/benchmark_schedule/d24_muon_gate_momentum_gpu_f32.bin", 0
    second_out_file db "tests/benchmark_schedule/d24_muon_gate_second_gpu_f32.bin", 0
    update_out_file db "tests/benchmark_schedule/d24_muon_gate_update_gpu_f32.bin", 0
    large_param_out_file db "tests/benchmark_schedule/d24_muon_large_param_gpu_f32.bin", 0
    large_momentum_out_file db "tests/benchmark_schedule/d24_muon_large_momentum_gpu_f32.bin", 0
    large_second_out_file db "tests/benchmark_schedule/d24_muon_large_second_gpu_f32.bin", 0
    large_update_out_file db "tests/benchmark_schedule/d24_muon_large_update_gpu_f32.bin", 0
    muon_step_file db "tests/benchmark_schedule/d24_muon_step_i64.bin", 0
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; multi-step carry: read prior param+momentum+second from this checkpoint
    ; instead of the frontier source / zeros, so momentum accumulates across
    ; steps (the base path zeros momentum every step -> single-step-from-zero).
    carried_checkpoint_in_file db MUON_CARRIED_CHECKPOINT_BIN, 0
%endif
%ifdef MUON_CHECKPOINT_OUT_BIN
    checkpoint_out_file db MUON_CHECKPOINT_OUT_BIN, 0
%else
    checkpoint_out_file db "tests/benchmark_schedule/d24_muon_gate_optimizer_checkpoint_f32.bin", 0
%endif

section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_momentum resq 1
%ifdef MUON_FUSED_POINTWISE
    f_momentum_row resq 1
    f_apply_cautious resq 1
%endif
    f_row_square resq 1
    f_reduce resq 1
    f_normalize resq 1
    f_gram resq 1
    f_gram_reduce32 resq 1
    f_gram_reduce32_k16 resq 1
    f_gram_square_poly resq 1
    f_gram_reduce16 resq 1
    f_gram_split4_tail resq 1
    f_gram_split4 resq 1
    f_gram_split4_k16 resq 1
    f_gram_split4_small resq 1
    f_polynomial_reduce4 resq 1
    f_gram_reduce4 resq 1
    f_gram64 resq 1
    f_gram_tall64 resq 1
    f_matmul resq 1
    f_matmul_square_split4 resq 1
    f_matmul_wide_split4 resq 1
    f_matmul_split4 resq 1
    f_matmul64 resq 1
    f_matmul128 resq 1
    f_matmul_async32 resq 1
    f_matmul_square64 resq 1
    f_combine resq 1
    f_polar_update resq 1
    f_variance resq 1
    f_variance_columns resq 1
    f_variance_row resq 1
    f_variance_update resq 1
    f_apply_variance resq 1
    f_cautious resq 1
    kernel_args resq 16
    d_ptrs resq 16
    d_resident_grad resq 1
    source_fd resq 1
    gradient_fd resq 1
    output_fd resq 1
    checkpoint_fd resq 1
    muon_step_value resq 1
    schedule_step_base resq 1
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    checkpoint_in_fd resq 1
    h_moment resb GATE_BYTES
    h_second_carry resb FACTOR_BYTES
    h_large_moment resb MAX_BYTES
    h_large_second_carry resb MAX_FACTOR_BYTES
%endif
    current_row resq 1
    current_value_bytes resq 1
    current_factor_bytes resq 1
    muon_lr_bits resq 1
    muon_momentum_bits resq 1
    muon_beta2_bits resq 1
    muon_weight_decay_bits resq 1
%ifdef MUON_STEP_GRAPH
    d_muon_step_schedule resq 1
    d_muon_group_schedule resq 1
    muon_step_inputs resb (8 + SCHEDULE_STEP_BYTES)
%endif
    h_param resb GATE_BYTES
    h_grad resb GATE_BYTES
    h_zero resb GATE_BYTES
    h_param_out resb (PLAN_ROWS * GATE_BYTES)
    h_momentum_out resb (PLAN_ROWS * GATE_BYTES)
    h_second_out resb (PLAN_ROWS * FACTOR_BYTES)
    h_update_out resb (PLAN_ROWS * GATE_BYTES)
    h_large_param resb MAX_BYTES
    h_large_grad resb MAX_BYTES
    h_large_zero resb MAX_BYTES
    h_large_param_out resb LARGE_BYTES
    h_large_momentum_out resb LARGE_BYTES
    h_large_second_out resb LARGE_FACTOR_BYTES
    h_large_update_out resb LARGE_BYTES
    h_current_factor resb MAX_FACTOR_BYTES
    ; resident multi-step state (only used when MUON_RESIDENT_STEPS > 1)
    d_state resq 1
    resident_step resq 1
    max_checkpoint_end resq 1
    current_source_off resq 1
    current_param_off resq 1
    current_grad_off resq 1
    current_momentum_off resq 1
    current_second_off resq 1
    ; packed resident d_state: the checkpoint layout reserves a gradient slot and a
    ; full-second slot that the resident optimizer never touches (~5.4GB of gaps at
    ; seq2048). d_state is packed to [param | momentum | factored-second] contiguous;
    ; momentum/second are shifted down by these constants for DEVICE indexing, while
    ; the checkpoint FILE writeback keeps the original offsets (byte-identical output).
    current_packed_momentum_off resq 1
    current_packed_second_off resq 1
    muon_mom_shift resq 1
    muon_sec_shift resq 1
    muon_packed_state_size resq 1
    res_param_end resq 1
    res_mom_start resq 1
    res_mom_end resq 1
    res_sec_start resq 1
    res_sec_end resq 1

section .text
%ifdef FUSE_MUON
global muon_fused_entry
extern fuse_ctx
extern fuse_module
extern fuse_grad_devptr
%ifdef FUSE_KLOOP
; K-loop: after the resident step, overlay updated matrix params into the runtime's
; resident frontier source and jmp back to re-run the forward for the next step.
extern d_frontier_source
extern kloop_step
extern training_update_offset, training_muon_ptr
extern kloop_reenter
extern kloop_training_complete
%ifdef FUSE_PROFILE
extern kloop_prof_mark
%endif
%endif
%elifdef COMBINED_OPTIMIZER
global muon_optimizer_entry
%else
global _start
%endif

%macro GET_FUNC 2
    lea rdi, [%1]
    mov rsi, [cu_module]
    lea rdx, [%2]
    call cuda_module_get_function
%endmacro

%macro ALLOC_EMPTY 2
    lea rdi, [d_ptrs + %1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

%macro SET_PTR_ARG 2
%ifdef MUON_FUSED_POINTWISE
%if %2 = 8
%ifdef MUON_STEP_GRAPH
    lea rax, [current_grad_off]
%else
    lea rax, [d_resident_grad]
%endif
%else
    lea rax, [d_ptrs + %2]
%endif
%else
    lea rax, [d_ptrs + %2]
%endif
    mov [kernel_args + %1], rax
%endmacro

%macro PUSH_ARG 2
    push %2
    mov rax, rsp
    mov [kernel_args + %1], rax
%endmacro

%macro LAUNCH 6
    mov rdi, [%1]
    mov rsi, %2
    mov rdx, %3
    mov rcx, 1
    mov r8, %4
    mov r9, %5
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %6
%ifndef FUSE_MUON
    call cuda_ctx_synchronize
%endif
%endmacro

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [output_fd], rax
    mov rdi, rax
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [output_fd]
    call sys_close
%endmacro

; ---- resident multi-step helpers (expand to nothing unless invoked) ----
; Load the current matrix row's byte offsets, counts and value/factor byte sizes
; into bss (survives the register-clobbering cuda calls). No cuda calls itself.
%macro RES_EXTRACT_MATRIX 0
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [matrix_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail
    mov rax, [matrix_plan_in + r14 + PLAN_PARAMETER_COUNT * 8]
    shl rax, 2
    cmp rax, MAX_BYTES
    ja fail
    mov [current_value_bytes], rax
    mov rax, [matrix_plan_in + r14 + PLAN_FACTOR_COUNT * 8]
    shl rax, 2
    cmp rax, MAX_FACTOR_BYTES
    ja fail
    mov [current_factor_bytes], rax
    mov rax, [matrix_plan_in + r14 + PLAN_SOURCE_OFFSET * 8]
    mov [current_source_off], rax
    mov rax, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    mov [current_param_off], rax
    mov [current_grad_off], rax
    mov rax, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    mov [current_momentum_off], rax
    mov rax, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    mov [current_second_off], rax
    ; packed device offsets = checkpoint offset - reclaimed gap (shift 0 => no-op)
    mov rax, [current_momentum_off]
    sub rax, [muon_mom_shift]
    mov [current_packed_momentum_off], rax
    mov rax, [current_second_off]
    sub rax, [muon_sec_shift]
    mov [current_packed_second_off], rax
%endmacro

; Load lr/momentum/beta2/weight-decay bit cells for the current step + the group
; index passed in rax (mirrors the file-carried matrix loop's schedule read).
%macro RES_SET_SCALARS 0
    imul rax, SCHEDULE_GROUP_BYTES
%ifdef MUON_STEP_GRAPH
    mov rdx, [d_muon_step_schedule]
    add rdx, 8
    add rdx, rax
    mov [d_muon_group_schedule], rdx
%endif
    add rax, [schedule_step_base]
    mov edx, [optimizer_schedule_in + rax + 0]
    mov [muon_lr_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 4]
    mov [muon_momentum_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 8]
    mov [muon_beta2_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 16]
    mov [muon_weight_decay_bits], rdx
%endmacro

; Copy the current row's resident param/momentum/second slices out to the
; checkpoint at their (checkpoint == gradient) byte offsets. All state in bss.
%macro RES_WRITEBACK 0
    lea rdi, [h_large_param]
%ifdef FUSE_KLOOP
    mov rsi, [d_frontier_source]    ; param lives here (dedup), not in d_state
%else
    mov rsi, [d_state]
%endif
    add rsi, [current_param_off]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [current_param_off]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    lea rdi, [h_large_grad]
    mov rsi, [d_state]
    add rsi, [current_packed_momentum_off]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [current_momentum_off]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    lea rdi, [h_current_factor]
    mov rsi, [d_state]
    add rsi, [current_packed_second_off]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [checkpoint_fd]
    lea rsi, [h_current_factor]
    mov rdx, [current_factor_bytes]
    mov rcx, [current_second_off]
    call sys_pwrite
    cmp rax, [current_factor_bytes]
    jne fail
%endmacro

%include "muon.inc"

%ifdef FUSE_MUON
muon_fused_entry:
    ; reuse the runtime's live CUDA context + module (kernels.ptx already holds
    ; the Muon kernels); the reduced gradient is resident at fuse_grad_devptr.
    mov rax, [fuse_ctx]
    mov [cu_ctx], rax
    mov rax, [fuse_module]
    mov [cu_module], rax
%elifdef COMBINED_OPTIMIZER
muon_optimizer_entry:
    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create
    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data
%else
_start:
    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create
    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data
%endif

    GET_FUNC f_momentum, momentum_name
%ifdef MUON_FUSED_POINTWISE
    GET_FUNC f_momentum_row, momentum_row_name
    GET_FUNC f_apply_cautious, apply_cautious_name
%endif
    GET_FUNC f_row_square, row_square_name
    GET_FUNC f_reduce, reduce_name
    GET_FUNC f_normalize, normalize_name
    GET_FUNC f_gram, gram_name
    GET_FUNC f_gram_reduce32, gram_reduce32_name
    GET_FUNC f_gram_reduce32_k16, gram_reduce32_k16_name
    GET_FUNC f_gram_square_poly, gram_square_poly_name
    GET_FUNC f_gram_reduce16, gram_reduce16_name
    GET_FUNC f_gram_split4_tail, gram_split4_tail_name
    GET_FUNC f_gram_split4, gram_split4_name
    GET_FUNC f_gram_split4_k16, gram_split4_k16_name
    GET_FUNC f_gram_split4_small, gram_split4_small_name
    GET_FUNC f_polynomial_reduce4, polynomial_reduce4_name
    GET_FUNC f_gram_reduce4, gram_reduce4_name
    GET_FUNC f_gram64, gram64_name
    GET_FUNC f_gram_tall64, gram_tall64_name
    GET_FUNC f_matmul, matmul_name
    GET_FUNC f_matmul_square_split4, matmul_square_split4_name
    GET_FUNC f_matmul_wide_split4, matmul_wide_split4_name
    GET_FUNC f_matmul_split4, matmul_split4_name
    GET_FUNC f_matmul64, matmul64_name
    GET_FUNC f_matmul128, matmul128_name
    GET_FUNC f_matmul_async32, matmul_async32_name
    GET_FUNC f_matmul_square64, matmul_square64_name
    GET_FUNC f_combine, combine_name
    GET_FUNC f_polar_update, polar_update_name
    GET_FUNC f_variance, variance_name
    GET_FUNC f_variance_columns, variance_columns_name
    GET_FUNC f_variance_row, variance_row_name
    GET_FUNC f_variance_update, variance_update_name
    GET_FUNC f_apply_variance, apply_variance_name
    GET_FUNC f_cautious, cautious_name

%ifdef FUSE_KLOOP
    ; K-loop: the d_ptrs slots (resized to MAX_BYTES by the resident path on step
    ; 1) persist across outer steps — skip re-allocating them (at the small entry
    ; sizes) on later steps, which would otherwise leave slot 8 too small for the
    ; large-matrix gradient copy.
    cmp qword [kloop_step], 1
    jne .kloop_entry_allocs_done
%endif
    ALLOC_EMPTY 0, GATE_BYTES
    ALLOC_EMPTY 8, GATE_BYTES
    ALLOC_EMPTY 16, GATE_BYTES
    ALLOC_EMPTY 24, FACTOR_BYTES
    ALLOC_EMPTY 32, GATE_BYTES
    ALLOC_EMPTY 40, GATE_BYTES
    ALLOC_EMPTY 48, FACTOR_BYTES
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, GATE_BYTES
    ALLOC_EMPTY 72, GATE_BYTES
    ALLOC_EMPTY 80, GATE_BYTES
    ALLOC_EMPTY 88, GATE_BYTES
    ALLOC_EMPTY 96, FACTOR_BYTES
    ALLOC_EMPTY 104, FACTOR_BYTES
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4
%ifdef FUSE_KLOOP
.kloop_entry_allocs_done:
    ; File handles belong to the whole native invocation. Later entries reuse
    ; them; reopening the checkpoint would truncate it and leak prior handles.
    cmp qword [kloop_step], 1
    jne .kloop_entry_files_done
%endif

    mov rdi, parameter_source_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [source_fd], rax
%ifndef FUSE_MUON
    mov rdi, gradient_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [gradient_fd], rax
%endif
    mov rdi, checkpoint_out_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_fd], rax
%ifdef FUSE_KLOOP
.kloop_entry_files_done:
%endif

%ifdef FUSE_KLOOP
    mov rax, [kloop_step]
    add rax, [training_update_offset]
    mov [muon_step_value], rax
%else
    ; select the optimizer schedule step (missing step file => step 1 => base 0,
    ; byte-identical to the original single-step behaviour)
    mov rdi, muon_step_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .muon_step_default
    mov r15, rax
    mov rdi, rax
    lea rsi, [muon_step_value]
    mov rdx, 8
    xor rcx, rcx
    call sys_pread
    cmp rax, 8
    jne fail
    mov rdi, r15
    call sys_close
    cmp qword [muon_step_value], 1
    jl fail
    jmp .muon_step_ready
.muon_step_default:
    mov qword [muon_step_value], 1
.muon_step_ready:
%endif
    mov rax, [muon_step_value]
    dec rax
    imul rax, SCHEDULE_STEP_BYTES
    mov [schedule_step_base], rax
%if MUON_RESIDENT_STEPS > 1
    jmp .muon_resident_run
%endif
%ifdef FUSE_KLOOP
    jmp .muon_resident_run             ; K-loop always uses the resident path
%endif
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, carried_checkpoint_in_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_in_fd], rax
%endif

    mov rbx, [schedule_step_base]
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 0]
    mov [muon_lr_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 4]
    mov [muon_momentum_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 8]
    mov [muon_beta2_bits], rax
    mov eax, [optimizer_schedule_in + rbx + GROUP_ID * SCHEDULE_GROUP_BYTES + 16]
    mov [muon_weight_decay_bits], rax

    mov qword [current_row], 0
.row_loop:
    mov r15, [current_row]
    cmp r15, PLAN_ROWS
    jge .row_done
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [gate_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_PARAMETER_COUNT * 8], GATE_VALUES
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_FACTOR_COUNT * 8], FACTOR_VALUES
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_DIM0 * 8], GATE_DIM0
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_DIM1 * 8], GATE_DIM1
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_GROUP * 8], GROUP_ID
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_POLAR_TALL * 8], GATE_POLAR_TALL
    jne fail
    cmp qword [gate_plan_in + r14 + PLAN_VARIANCE_TALL * 8], GATE_VARIANCE_TALL
    jne fail

%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; carry: param comes from the prior checkpoint (stored at GRADIENT_OFFSET)
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [gradient_fd]
    lea rsi, [h_grad]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, GATE_BYTES
    jne fail

    mov rdi, [d_ptrs + 0]
    lea rsi, [h_param]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_grad]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    ; carry: momentum + factored second from the prior checkpoint
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_moment]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, GATE_BYTES
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_second_carry]
    mov rdx, FACTOR_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, FACTOR_BYTES
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_moment]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_second_carry]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_zero]
    mov rdx, GATE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_zero]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_htod
%endif

    MUON_RUN_STEP GATE_DIM0, GATE_DIM1, GATE_POLAR_TALL, GATE_VARIANCE_TALL

    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_param_out + rax]
    mov rsi, [d_ptrs + 0]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_momentum_out + rax]
    mov rsi, [d_ptrs + 16]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, FACTOR_BYTES
    lea rdi, [h_second_out + rax]
    mov rsi, [d_ptrs + 24]
    mov rdx, FACTOR_BYTES
    call cuda_memcpy_dtoh
    mov r15, [current_row]
    mov rax, r15
    imul rax, GATE_BYTES
    lea rdi, [h_update_out + rax]
    mov rsi, [d_ptrs + 40]
    mov rdx, GATE_BYTES
    call cuda_memcpy_dtoh

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, GATE_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_param_out + rax]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, GATE_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_momentum_out + rax]
    mov rdx, GATE_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, GATE_BYTES
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, r15
    imul rax, FACTOR_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_second_out + rax]
    mov rdx, FACTOR_BYTES
    mov rcx, [gate_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, FACTOR_BYTES
    jne fail

    inc qword [current_row]
    jmp .row_loop
.row_done:
    xor r12, r12
.free_gate_loop:
    cmp r12, 16
    jge .free_gate_done
    mov rdi, [d_ptrs + r12 * 8]
    call cuda_mem_free
    inc r12
    jmp .free_gate_loop
.free_gate_done:
    ALLOC_EMPTY 0, MAX_BYTES
    ALLOC_EMPTY 8, MAX_BYTES
    ALLOC_EMPTY 16, MAX_BYTES
    ALLOC_EMPTY 24, MAX_FACTOR_BYTES
    ALLOC_EMPTY 32, MAX_BYTES
    ALLOC_EMPTY 40, MAX_BYTES
    ALLOC_EMPTY 48, MAX_FACTOR_BYTES
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, LARGE_BYTES
    ALLOC_EMPTY 72, LARGE_BYTES
    ALLOC_EMPTY 80, LARGE_BYTES
    ALLOC_EMPTY 88, (MAX_BYTES * 4)
    ALLOC_EMPTY 96, MAX_FACTOR_BYTES
    ALLOC_EMPTY 104, MAX_FACTOR_BYTES
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4

    cmp qword [matrix_plan_in + PLAN_PARAMETER_COUNT * 8], LARGE_VALUES
    jne fail
    cmp qword [matrix_plan_in + PLAN_FACTOR_COUNT * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_DIM0 * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_DIM1 * 8], LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + PLAN_VARIANCE_TALL * 8], 1
    jne fail
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [gradient_fd]
    lea rsi, [h_large_grad]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_large_param]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_large_grad]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_moment]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_second_carry]
    mov rdx, LARGE_FACTOR_BYTES
    mov rcx, [matrix_plan_in + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, LARGE_FACTOR_BYTES
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_moment]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_second_carry]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_zero]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_zero]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_htod
%endif

    MUON_RUN_STEP LARGE_DIM, LARGE_DIM, 0, 1

    lea rdi, [h_large_param_out]
    mov rsi, [d_ptrs + 0]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_momentum_out]
    mov rsi, [d_ptrs + 16]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_second_out]
    mov rsi, [d_ptrs + 24]
    mov rdx, LARGE_FACTOR_BYTES
    call cuda_memcpy_dtoh
    lea rdi, [h_large_update_out]
    mov rsi, [d_ptrs + 40]
    mov rdx, LARGE_BYTES
    call cuda_memcpy_dtoh

    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_param_out]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_momentum_out]
    mov rdx, LARGE_BYTES
    mov rcx, [matrix_plan_in + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_BYTES
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_second_out]
    mov rdx, LARGE_FACTOR_BYTES
    mov rcx, [matrix_plan_in + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, LARGE_FACTOR_BYTES
    jne fail

    mov qword [current_row], 1
.matrix_row_loop:
    mov r15, [current_row]
    cmp r15, MATRIX_PLAN_ROWS
    jge .matrix_rows_done
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    cmp [matrix_plan_in + r14 + PLAN_ORDINAL * 8], r15
    jne fail

    mov rax, [matrix_plan_in + r14 + PLAN_PARAMETER_COUNT * 8]
    shl rax, 2
    mov [current_value_bytes], rax
    cmp rax, MAX_BYTES
    ja fail
    mov rax, [matrix_plan_in + r14 + PLAN_FACTOR_COUNT * 8]
    shl rax, 2
    mov [current_factor_bytes], rax
    cmp rax, MAX_FACTOR_BYTES
    ja fail

    mov rax, [matrix_plan_in + r14 + PLAN_GROUP * 8]
    cmp rax, SCHEDULE_GROUPS
    jae fail
    imul rax, SCHEDULE_GROUP_BYTES
    add rax, [schedule_step_base]
    mov edx, [optimizer_schedule_in + rax + 0]
    mov [muon_lr_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 4]
    mov [muon_momentum_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 8]
    mov [muon_beta2_bits], rdx
    mov edx, [optimizer_schedule_in + rax + 16]
    mov [muon_weight_decay_bits], rdx

%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
%else
    mov rdi, [source_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SOURCE_OFFSET * 8]
    call sys_pread
%endif
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [gradient_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail

    mov rdi, [d_ptrs + 0]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
%ifdef MUON_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_moment]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_large_second_carry]
    mov rdx, [current_factor_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pread
    cmp rax, [current_factor_bytes]
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_moment]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_second_carry]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
%else
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_large_zero]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_large_zero]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
%endif

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, [matrix_plan_in + r14 + PLAN_DIM0 * 8]
    mov rcx, [matrix_plan_in + r14 + PLAN_DIM1 * 8]
    cmp rax, GATE_DIM0
    jne .matrix_not_gate
    cmp rcx, GATE_DIM1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], GATE_POLAR_TALL
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], GATE_VARIANCE_TALL
    jne fail
    MUON_RUN_STEP GATE_DIM0, GATE_DIM1, GATE_POLAR_TALL, GATE_VARIANCE_TALL
    jmp .matrix_step_done
.matrix_not_gate:
    cmp rax, LARGE_DIM
    jne .matrix_tall
    cmp rcx, LARGE_DIM
    jne .matrix_wide
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP LARGE_DIM, LARGE_DIM, 0, 1
    jmp .matrix_step_done
.matrix_wide:
    cmp rcx, MAX_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 0
    jne fail
    MUON_RUN_STEP LARGE_DIM, MAX_DIM, 0, 0
    jmp .matrix_step_done
.matrix_tall:
    cmp rax, MAX_DIM
    jne fail
    cmp rcx, LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP MAX_DIM, LARGE_DIM, 1, 1
.matrix_step_done:
    lea rdi, [h_large_param]
    mov rsi, [d_ptrs + 0]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    lea rdi, [h_large_grad]
    mov rsi, [d_ptrs + 16]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtoh
    lea rdi, [h_current_factor]
    mov rsi, [d_ptrs + 24]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_dtoh

    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_value_bytes]
    jne fail
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rdi, [checkpoint_fd]
    lea rsi, [h_current_factor]
    mov rdx, [current_factor_bytes]
    mov rcx, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_factor_bytes]
    jne fail

    inc qword [current_row]
    jmp .matrix_row_loop
.matrix_rows_done:

    mov rdi, [source_fd]
    call sys_close
%ifndef FUSE_MUON
    mov rdi, [gradient_fd]
    call sys_close
%endif
    mov rdi, [checkpoint_fd]
    call sys_close

    WRITE_OUTPUT param_out_file, h_param_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT momentum_out_file, h_momentum_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT second_out_file, h_second_out, (PLAN_ROWS * FACTOR_BYTES)
    WRITE_OUTPUT update_out_file, h_update_out, (PLAN_ROWS * GATE_BYTES)
    WRITE_OUTPUT large_param_out_file, h_large_param_out, LARGE_BYTES
    WRITE_OUTPUT large_momentum_out_file, h_large_momentum_out, LARGE_BYTES
    WRITE_OUTPUT large_second_out_file, h_large_second_out, LARGE_FACTOR_BYTES
    WRITE_OUTPUT large_update_out_file, h_large_update_out, LARGE_BYTES

    xor r12, r12
.free_loop:
    cmp r12, 16
    jge .free_done
    mov rdi, [d_ptrs + r12 * 8]
    call cuda_mem_free
    inc r12
    jmp .free_loop
.free_done:
    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit

%if MUON_RESIDENT_BLOCK
; ============================================================================
; Resident multi-step Muon (Phase 2 Step 2)
; ----------------------------------------------------------------------------
; Holds the full param+momentum+factored-second optimizer state (~11GB) on the
; GPU across MUON_RESIDENT_STEPS optimizer steps and writes the checkpoint once
; at the end, instead of round-tripping the whole checkpoint through disk every
; step.
;
; The gate plan is a byte-exact subset of the matrix plan: every gate_plan row
; shares its param/momentum/second offsets, source offset, dims and optimizer
; group (6) with a gate-shaped matrix_plan row. In the file-carried path the
; gate loop and the matrix loop therefore compute identical results (from the
; same step-start state, gradients and schedule) and write identical bytes to
; the same checkpoint offsets; the matrix loop runs last, so the matrix pass
; alone fixes the final checkpoint. Driving the matrix plan in place is thus
; byte-identical to the full gate+matrix pass, and -- unlike replaying both
; loops on shared resident slices -- avoids double-updating the gate params.
; So the resident path drives the matrix plan only. The 156 non-gate matrix
; regions are mutually disjoint, so the single-buffer in-place update is safe.
;
; All loop state lives in bss and is reloaded after every cuda call (the cuda
; wrappers clobber caller-saved registers). d_ptrs slots 0/16/24 (param /
; momentum / factored-second) are aimed at the resident d_state slices for the
; current matrix; slot 8 is the streamed per-step gradient; slots 32-120 are
; the Newton-Schulz / variance scratch allocated once. Verified byte-identical
; to the same number of sequential carried steps.
.muon_resident_run:
%ifdef FUSE_KLOOP
    ; K-loop: on outer steps > 1 the resident state (d_state + scratch) persists
    ; from the previous step — skip the alloc + init and go straight to one step.
    cmp qword [kloop_step], 1
    jne .res_init_done
%endif
    ; ---- size the resident blob. Track each block's [start,end] so momentum/second
    ; can be packed against the two reserved-but-unused checkpoint gaps (gradient slot
    ; and full-second slot). max_checkpoint_end stays = the FILE span (writeback bounds).
    mov qword [max_checkpoint_end], 0
    mov qword [res_param_end], 0
    mov qword [res_mom_end], 0
    mov qword [res_sec_end], 0
    mov qword [res_mom_start], -1
    mov qword [res_sec_start], -1
    xor r12, r12
.res_size_loop:
    cmp r12, MATRIX_PLAN_ROWS
    jge .res_size_done
    mov r14, r12
    imul r14, PLAN_ROW_BYTES
    mov r10, [matrix_plan_in + r14 + PLAN_PARAMETER_COUNT * 8]
    shl r10, 2
    mov r11, [matrix_plan_in + r14 + PLAN_FACTOR_COUNT * 8]
    shl r11, 2
    mov rax, [matrix_plan_in + r14 + PLAN_GRADIENT_OFFSET * 8]
    add rax, r10
    cmp rax, [max_checkpoint_end]
    jbe .rs_param_end
    mov [max_checkpoint_end], rax
.rs_param_end:
    cmp rax, [res_param_end]
    jbe .res_size_mom
    mov [res_param_end], rax
.res_size_mom:
    mov rax, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    cmp rax, [res_mom_start]
    jae .rs_mom_end
    mov [res_mom_start], rax
.rs_mom_end:
    mov rax, [matrix_plan_in + r14 + PLAN_MOMENTUM_OFFSET * 8]
    add rax, r10
    cmp rax, [max_checkpoint_end]
    jbe .rs_mom_end2
    mov [max_checkpoint_end], rax
.rs_mom_end2:
    cmp rax, [res_mom_end]
    jbe .res_size_sec
    mov [res_mom_end], rax
.res_size_sec:
    mov rax, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    cmp rax, [res_sec_start]
    jae .rs_sec_end
    mov [res_sec_start], rax
.rs_sec_end:
    mov rax, [matrix_plan_in + r14 + PLAN_SECOND_OFFSET * 8]
    add rax, r11
    cmp rax, [max_checkpoint_end]
    jbe .rs_sec_end2
    mov [max_checkpoint_end], rax
.rs_sec_end2:
    cmp rax, [res_sec_end]
    jbe .res_size_next
    mov [res_sec_end], rax
.res_size_next:
    inc r12
    jmp .res_size_loop
.res_size_done:
    ; momentum shift = mom_start - param_end (clamp >=0 so a gap-free layout is a no-op).
    ; FUSE_KLOOP: param is NOT stored in d_state (it lives in d_frontier_source, updated
    ; in place), so momentum packs to offset 0 and d_state shrinks by the param span.
    mov rax, [res_mom_start]
%ifndef FUSE_KLOOP
    sub rax, [res_param_end]
%endif
    jns .mom_shift_ok
    xor rax, rax
.mom_shift_ok:
    mov [muon_mom_shift], rax
    ; second shift = sec_start - (mom_end - mom_shift)  (packed momentum end)
    mov rbx, [res_mom_end]
    sub rbx, rax
    mov rax, [res_sec_start]
    sub rax, rbx
    jns .sec_shift_ok
    xor rax, rax
.sec_shift_ok:
    mov [muon_sec_shift], rax
    ; packed d_state size = sec_end - sec_shift (contiguous param|momentum|factsec)
    mov rax, [res_sec_end]
    sub rax, [muon_sec_shift]
    mov [muon_packed_state_size], rax

    ; ---- allocate the resident state (PACKED: reclaims the reserved gradient +
    ; full-second gaps) + the shared Newton-Schulz scratch once
    lea rdi, [d_state]
    mov rsi, [muon_packed_state_size]
    call cuda_mem_alloc
%ifdef MUON_STEP_GRAPH
    lea rdi, [d_muon_step_schedule]
    mov esi, (8 + SCHEDULE_STEP_BYTES)
    call cuda_mem_alloc
%endif
    ALLOC_EMPTY 8, MAX_BYTES
    ALLOC_EMPTY 32, MAX_BYTES
    ALLOC_EMPTY 40, MAX_BYTES
    ALLOC_EMPTY 48, MAX_FACTOR_BYTES
    ALLOC_EMPTY 56, 4
    ALLOC_EMPTY 64, LARGE_BYTES
    ALLOC_EMPTY 72, LARGE_BYTES
    ALLOC_EMPTY 80, LARGE_BYTES
    ALLOC_EMPTY 88, (MAX_BYTES * 4)
    ALLOC_EMPTY 96, MAX_FACTOR_BYTES
    ALLOC_EMPTY 104, MAX_FACTOR_BYTES
    ALLOC_EMPTY 112, 4
    ALLOC_EMPTY 120, 4

    ; ---- init: resident param <- frontier source, momentum/second <- zero ----
    mov qword [current_row], 0
.res_init_loop:
    mov r15, [current_row]
    cmp r15, MATRIX_PLAN_ROWS
    jge .res_init_done
    RES_EXTRACT_MATRIX
%ifdef FUSE_KLOOP
    cmp qword [training_muon_ptr], 0
    jne .res_restore
%endif
%ifndef FUSE_KLOOP
    ; non-kloop: param lives in d_state; load it from the source. (FUSE_KLOOP keeps the
    ; param in d_frontier_source and never allocates a d_state param slice.)
    mov rdi, [source_fd]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    mov rcx, [current_source_off]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail
    mov rdi, [d_state]
    add rdi, [current_param_off]
    lea rsi, [h_large_param]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
%endif
    mov rdi, [d_state]
    add rdi, [current_packed_momentum_off]
    lea rsi, [h_large_zero]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_second_off]
    lea rsi, [h_large_zero]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
    jmp .res_init_next
%ifdef FUSE_KLOOP
.res_restore:
    mov rdi, [d_state]
    add rdi, [current_packed_momentum_off]
    mov rsi, [training_muon_ptr]
    add rsi, [current_momentum_off]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_second_off]
    mov rsi, [training_muon_ptr]
    add rsi, [current_second_off]
    mov rdx, [current_factor_bytes]
    call cuda_memcpy_htod
%endif
.res_init_next:
    inc qword [current_row]
    jmp .res_init_loop
.res_init_done:

    ; ---- K optimizer steps; state stays resident on the GPU across steps ----
%ifdef FUSE_KLOOP
    ; K-loop: one step per outer iteration, indexed by the shared outer counter.
    mov rax, [kloop_step]
    add rax, [training_update_offset]
    mov [resident_step], rax
%else
    mov qword [resident_step], 1
%endif
.res_step_loop:
    mov rax, [resident_step]
%ifndef FUSE_KLOOP
    cmp rax, MUON_RESIDENT_STEPS
    jg .res_steps_done
%endif
    dec rax
    imul rax, SCHEDULE_STEP_BYTES
    mov [schedule_step_base], rax
%ifdef MUON_STEP_GRAPH
    ; The reduced-gradient allocation may move between steps. Capture offsets,
    ; and refresh its base together with every optimizer group's scalar values.
    mov rdx, [fuse_grad_devptr]
    mov [muon_step_inputs], rdx
    lea rdi, [muon_step_inputs + 8]
    lea rsi, [optimizer_schedule_in + rax]
    mov ecx, (SCHEDULE_STEP_BYTES / 8)
    cld
    rep movsq
    mov rdi, [d_muon_step_schedule]
    lea rsi, [muon_step_inputs]
    mov edx, (8 + SCHEDULE_STEP_BYTES)
    call cuda_memcpy_htod
    lea rdi, [muon_step_graph]
    call cuda_graph_region_begin
    test eax, eax
    jz .res_step_submitted
.res_step_launches:
%endif
    mov qword [current_row], 0
.res_matrix_loop:
    mov r15, [current_row]
    cmp r15, MATRIX_PLAN_ROWS
    jge .res_matrix_done
    RES_EXTRACT_MATRIX
    ; per-matrix optimizer scalars for this step + the matrix's group
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, [matrix_plan_in + r14 + PLAN_GROUP * 8]
    cmp rax, SCHEDULE_GROUPS
    jae fail
    RES_SET_SCALARS
    ; stream this matrix's gradient into slot 8
%ifdef FUSE_MUON
    ; fused: the reduced gradient is already resident (runtime's d_reduced, same
    ; frontier layout as the disk file). The K-loop reads its immutable slice
    ; directly; d_ptrs[8] still owns its allocation for ordinary cleanup.
%ifdef FUSE_KLOOP
    mov rax, [fuse_grad_devptr]
    add rax, [current_grad_off]
    mov [d_resident_grad], rax
%else
    mov rdi, [d_ptrs + 8]
    mov rsi, [fuse_grad_devptr]
    add rsi, [current_grad_off]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_dtod
%endif
%else
    mov rdi, [gradient_fd]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    mov rcx, [current_grad_off]
    call sys_pread
    cmp rax, [current_value_bytes]
    jne fail
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_large_grad]
    mov rdx, [current_value_bytes]
    call cuda_memcpy_htod
%endif
    ; aim the param / momentum / second slots at the resident state slices.
    ; FUSE_KLOOP: the param slot points straight at d_frontier_source (the forward's
    ; buffer) -- Muon updates it in place, so no d_state param copy and no promote.
%ifdef FUSE_KLOOP
    mov rax, [d_frontier_source]
%else
    mov rax, [d_state]
%endif
    add rax, [current_param_off]
    mov [d_ptrs + 0], rax
    mov rax, [d_state]
    add rax, [current_packed_momentum_off]
    mov [d_ptrs + 16], rax
    mov rax, [d_state]
    add rax, [current_packed_second_off]
    mov [d_ptrs + 24], rax
    ; shape dispatch (reload r14; matches the file-carried matrix loop)
    mov r15, [current_row]
    mov r14, r15
    imul r14, PLAN_ROW_BYTES
    mov rax, [matrix_plan_in + r14 + PLAN_DIM0 * 8]
    mov rcx, [matrix_plan_in + r14 + PLAN_DIM1 * 8]
    cmp rax, GATE_DIM0
    jne .res_not_gate
    cmp rcx, GATE_DIM1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], GATE_POLAR_TALL
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], GATE_VARIANCE_TALL
    jne fail
    MUON_RUN_STEP GATE_DIM0, GATE_DIM1, GATE_POLAR_TALL, GATE_VARIANCE_TALL
    jmp .res_step_next
.res_not_gate:
    cmp rax, LARGE_DIM
    jne .res_tall
    cmp rcx, LARGE_DIM
    jne .res_wide
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP LARGE_DIM, LARGE_DIM, 0, 1
    jmp .res_step_next
.res_wide:
    cmp rcx, MAX_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 0
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 0
    jne fail
    MUON_RUN_STEP LARGE_DIM, MAX_DIM, 0, 0
    jmp .res_step_next
.res_tall:
    cmp rax, MAX_DIM
    jne fail
    cmp rcx, LARGE_DIM
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_POLAR_TALL * 8], 1
    jne fail
    cmp qword [matrix_plan_in + r14 + PLAN_VARIANCE_TALL * 8], 1
    jne fail
    MUON_RUN_STEP MAX_DIM, LARGE_DIM, 1, 1
.res_step_next:
    inc qword [current_row]
    jmp .res_matrix_loop
.res_matrix_done:
%ifdef MUON_STEP_GRAPH
    call cuda_graph_region_end
    test eax, eax
    jnz .res_step_launches           ; failed capture: execute the full step directly
.res_step_submitted:
%endif
%ifdef FUSE_KLOOP
    ; ---- K-loop: the param dedup makes the promote a no-op. Muon's param slot points
    ; straight at d_frontier_source (matrix_plan GRADIENT_OFFSET == frontier stream
    ; CHECKPOINT_BYTE_OFFSET), so this step's cautious update already wrote the updated
    ; params into the runtime's resident frontier source in place -- no copy needed,
    ; and no 2.53GB d_state param duplicate. Then loop to the next outer step or finish.
.kloop_promote_done:
%ifdef FUSE_PROFILE
    mov dil, 'M'
    call kloop_prof_mark
%endif
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jge .res_steps_done                ; final step: writeback + free + exit below
    inc qword [kloop_step]
    jmp kloop_reenter                  ; runtime re-runs fwd/bwd/reduce -> optimizers
%else
    inc qword [resident_step]
    jmp .res_step_loop
%endif
.res_steps_done:
%ifdef MUON_STEP_GRAPH
    lea rdi, [muon_step_graph]
    call cuda_graph_region_destroy
%endif
%ifdef MUON_POLAR_GRAPHS
    lea rdi, [muon_polar_graphs + 0 * 8]
    call cuda_graph_region_destroy
    lea rdi, [muon_polar_graphs + 1 * 8]
    call cuda_graph_region_destroy
    lea rdi, [muon_polar_graphs + 2 * 8]
    call cuda_graph_region_destroy
    lea rdi, [muon_polar_graphs + 3 * 8]
    call cuda_graph_region_destroy
%endif

    ; ---- write the resident state to the checkpoint once ----
    mov qword [current_row], 0
.res_wb_loop:
    mov r15, [current_row]
    cmp r15, MATRIX_PLAN_ROWS
    jge .res_wb_done
    RES_EXTRACT_MATRIX
    RES_WRITEBACK
    inc qword [current_row]
    jmp .res_wb_loop
.res_wb_done:

    mov rdi, [source_fd]
    call sys_close
%ifndef FUSE_MUON
    mov rdi, [gradient_fd]
    call sys_close
%endif
    mov rdi, [checkpoint_fd]
    call sys_close
    test rax, rax
    js fail
%ifdef FUSE_KLOOP
    call kloop_training_complete
%endif

    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 32]
    call cuda_mem_free
    mov rdi, [d_ptrs + 40]
    call cuda_mem_free
    mov rdi, [d_ptrs + 48]
    call cuda_mem_free
    mov rdi, [d_ptrs + 56]
    call cuda_mem_free
    mov rdi, [d_ptrs + 64]
    call cuda_mem_free
    mov rdi, [d_ptrs + 72]
    call cuda_mem_free
    mov rdi, [d_ptrs + 80]
    call cuda_mem_free
    mov rdi, [d_ptrs + 88]
    call cuda_mem_free
    mov rdi, [d_ptrs + 96]
    call cuda_mem_free
    mov rdi, [d_ptrs + 104]
    call cuda_mem_free
    mov rdi, [d_ptrs + 112]
    call cuda_mem_free
    mov rdi, [d_ptrs + 120]
    call cuda_mem_free
    mov rdi, [d_state]
    call cuda_mem_free
%ifdef MUON_STEP_GRAPH
    mov rdi, [d_muon_step_schedule]
    call cuda_mem_free
%endif
    mov rdi, [cu_module]
    call cuda_module_unload
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit
%endif

fail:
    mov rdi, 1
    call sys_exit
