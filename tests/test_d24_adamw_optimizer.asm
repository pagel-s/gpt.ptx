%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_open
extern sys_pread
extern sys_pwrite
extern sys_ftruncate
extern sys_write
extern sys_close
extern sys_print

%ifndef ADAMW_ROWS
%define ADAMW_ROWS 19
%endif
%define ADAMW_FIELDS 13
%define ADAMW_ROW_BYTES (ADAMW_FIELDS * 8)
%ifndef ADAMW_CHUNK_ROWS
%define ADAMW_CHUNK_ROWS 89
%endif
%define ADAMW_CHUNK_FIELDS 13
%define ADAMW_CHUNK_ROW_BYTES (ADAMW_CHUNK_FIELDS * 8)
%define REDUCE_FIELDS 11
%define REDUCE_ROW_BYTES (REDUCE_FIELDS * 8)
%define COVERAGE_FIELDS 13
%define COVERAGE_ROW_BYTES (COVERAGE_FIELDS * 8)
%define CHUNK_COVERAGE_FIELDS 15
%define CHUNK_COVERAGE_ROW_BYTES (CHUNK_COVERAGE_FIELDS * 8)
%define SCHEDULE_FIELDS 7
%define SCHEDULE_GROUP_BYTES (SCHEDULE_FIELDS * 4)
%define SCHEDULE_GROUPS 10
%define SCHEDULE_STEP_BYTES (SCHEDULE_GROUPS * SCHEDULE_GROUP_BYTES)
%ifndef SAMPLE_VALUES
%define SAMPLE_VALUES 9437184
%endif
%define SAMPLE_BYTES (SAMPLE_VALUES * 4)
%ifndef CONTRIBUTIONS
%define CONTRIBUTIONS 32
%endif
%ifndef ADAMW_GRAD_ACCUM
%define ADAMW_GRAD_ACCUM 4
%endif
%ifndef ADAMW_WORLD_SIZE
%define ADAMW_WORLD_SIZE 8
%endif
; >1 selects the resident multi-step path: the full param+first+second state is
; held on the GPU across N steps and checkpointed once at the end (default 1 =
; the original single-step, per-chunk disk-streaming path, unchanged).
%ifndef ADAMW_RESIDENT_STEPS
%define ADAMW_RESIDENT_STEPS 1
%endif
%ifndef FUSE_KLOOP_STEPS
%define FUSE_KLOOP_STEPS 1
%endif
; the resident path is used for multi-step resident runs AND for the K-loop
; (one resident step per outer iteration).
%ifdef FUSE_KLOOP
%define ADAMW_RESIDENT_BLOCK 1
%elif ADAMW_RESIDENT_STEPS > 1
%define ADAMW_RESIDENT_BLOCK 1
%else
%define ADAMW_RESIDENT_BLOCK 0
%endif
%define SUMMARY_FIELDS 7
%define SUMMARY_ROW_BYTES (SUMMARY_FIELDS * 8)

%define PLAN_TOPOLOGY_ROW 1
%define PLAN_KIND 3
%define PLAN_PARAM_OFFSET 5
%define PLAN_GRAD_OFFSET 6
%define PLAN_FIRST_OFFSET 7
%define PLAN_SECOND_OFFSET 8
%define PLAN_PARAMETER_COUNT 9
%define PLAN_GROUP 12

%define CHUNK_ADAMW_ORDINAL 1
%define CHUNK_TOPOLOGY_ROW 2
%define CHUNK_KIND 3
%define CHUNK_VALUE_OFFSET 5
%define CHUNK_VALUE_COUNT 6
%define CHUNK_PARAM_OFFSET 7
%define CHUNK_GRAD_OFFSET 8
%define CHUNK_FIRST_OFFSET 9
%define CHUNK_SECOND_OFFSET 10
%define CHUNK_OUTPUT_OFFSET 11
%define CHUNK_GROUP 12

%define REDUCE_ADAMW_ORDINAL 1
%define REDUCE_TOPOLOGY_ROW 2
%define REDUCE_OFFSET 4
%define REDUCE_VALUE_COUNT 5
%define REDUCE_BYTE_COUNT 6
%define REDUCE_GRAD_ACCUM 7
%define REDUCE_WORLD_SIZE 8
%define REDUCE_CONTRIBUTIONS 9
%define REDUCE_DIVISOR 10

%define COVERAGE_ADAMW_ORDINAL 0
%define COVERAGE_TOPOLOGY_ROW 1
%define COVERAGE_KIND 2
%define COVERAGE_VALUE_COUNT 4
%define COVERAGE_REAL_COUNT 5
%define COVERAGE_ZERO_COUNT 6
%define COVERAGE_FIXTURE_COUNT 7
%define COVERAGE_SOURCE_KIND 8
%define COVERAGE_SOURCE_ID 9
%define COVERAGE_SOURCE_COLUMN 10
%define COVERAGE_SOURCE_VALUE_OFFSET 11
%define COVERAGE_SOURCE_VALUE_COUNT 12

%define CHUNK_COVERAGE_CHUNK_ORDINAL 0
%define CHUNK_COVERAGE_ADAMW_ORDINAL 1
%define CHUNK_COVERAGE_TOPOLOGY_ROW 2
%define CHUNK_COVERAGE_KIND 3
%define CHUNK_COVERAGE_LAYER 4
%define CHUNK_COVERAGE_VALUE_OFFSET 5
%define CHUNK_COVERAGE_VALUE_COUNT 6
%define CHUNK_COVERAGE_REAL_COUNT 7
%define CHUNK_COVERAGE_ZERO_COUNT 8
%define CHUNK_COVERAGE_FIXTURE_COUNT 9
%define CHUNK_COVERAGE_SOURCE_KIND 10
%define CHUNK_COVERAGE_SOURCE_ID 11
%define CHUNK_COVERAGE_SOURCE_COLUMN 12
%define CHUNK_COVERAGE_SOURCE_VALUE_OFFSET 13
%define CHUNK_COVERAGE_SOURCE_VALUE_COUNT 14

%define ADAMW_COVERAGE_FIXTURE 0
%define ADAMW_COVERAGE_TRANSITION_SCALAR 1
%define ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE 2
%define ADAMW_COVERAGE_VALUE_STREAM_SAMPLE 3
%define ADAMW_COVERAGE_LM_HEAD_SAMPLE 4
%define ADAMW_SOURCE_TRANSITION_SCALARS 0
%define ADAMW_SOURCE_BACKWARD_X0 1
%define ADAMW_SOURCE_BACKWARD_VALUE_STREAM 2
%define ADAMW_SOURCE_BACKWARD_LM_HEAD 3
%ifndef D24_MODEL_DIM
%define D24_MODEL_DIM 1536
%endif
%ifndef D24_BOUNDED_TOKEN_ROWS
%define D24_BOUNDED_TOKEN_ROWS 2
%endif
%ifdef TOKEN_EMBEDDINGS
%ifndef D24_VOCAB_SIZE
%error TOKEN_EMBEDDINGS requires D24_VOCAB_SIZE
%endif
%define D24_VALUE_STREAM_ROW_VALUES (D24_VOCAB_SIZE * D24_MODEL_DIM)
extern ve_table_fd
extern ve_active
%else
%define D24_VALUE_STREAM_ROW_VALUES (D24_BOUNDED_TOKEN_ROWS * D24_MODEL_DIM)
%endif

%ifndef ADAMW_PLAN_BIN
%define ADAMW_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_plan_i64.bin"
%endif
%ifndef ADAMW_CHUNK_PLAN_BIN
%define ADAMW_CHUNK_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_chunk_plan_i64.bin"
%endif
%ifndef ADAMW_REDUCTION_PLAN_BIN
%define ADAMW_REDUCTION_PLAN_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_gradient_reduction_plan_i64.bin"
%endif
%ifndef ADAMW_COVERAGE_BIN
%define ADAMW_COVERAGE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_gradient_coverage_i64.bin"
%endif
%ifndef ADAMW_CHUNK_COVERAGE_BIN
%define ADAMW_CHUNK_COVERAGE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_chunk_coverage_i64.bin"
%endif
%ifndef OPTIMIZER_SCHEDULE_BIN
%define OPTIMIZER_SCHEDULE_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_optimizer_schedule_f32.bin"
%endif
%ifndef CONTRIBUTION_SCALES_BIN
%define CONTRIBUTION_SCALES_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_gradient_contribution_scales_f32.bin"
%endif
%ifndef ADAMW_SEED_PARAM_BIN
%define ADAMW_SEED_PARAM_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_seed_param_f32.bin"
%endif
%ifndef ADAMW_SEED_GRAD_BIN
%define ADAMW_SEED_GRAD_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_seed_grad_f32.bin"
%endif
%ifndef ADAMW_SEED_ZERO_BIN
%define ADAMW_SEED_ZERO_BIN "tests/benchmark_schedule/nanochat_d24_speedrun_adamw_seed_zero_f32.bin"
%endif

;  in: rax = a checkpoint (chunk) offset; out: rax = its packed offset =
;  sum of every chunk region (param/first/second) whose offset < target.
%macro ADAMW_PACK_OFF 0
    mov [pack_target], rax
    xor rax, rax
    xor r9, r9
%%pl:
    cmp r9, ADAMW_CHUNK_ROWS
    jge %%pd
    mov r8, r9
    imul r8, ADAMW_CHUNK_ROW_BYTES
    mov r10, [adamw_chunk_plan_in + r8 + CHUNK_VALUE_COUNT * 8]
    shl r10, 2
    mov rcx, [adamw_chunk_plan_in + r8 + CHUNK_PARAM_OFFSET * 8]
    cmp rcx, [pack_target]
    jae %%p1
    add rax, r10
%%p1:
    mov rcx, [adamw_chunk_plan_in + r8 + CHUNK_FIRST_OFFSET * 8]
    cmp rcx, [pack_target]
    jae %%p2
    add rax, r10
%%p2:
    mov rcx, [adamw_chunk_plan_in + r8 + CHUNK_SECOND_OFFSET * 8]
    cmp rcx, [pack_target]
    jae %%p3
    add rax, r10
%%p3:
    inc r9
    jmp %%pl
%%pd:
%endmacro

section .data
    msg_ok db "D24 AdamW bounded optimizer pass completed", 10
    msg_ok_len equ $ - msg_ok

    ptx_src incbin "ptx/kernels.ptx"
    db 0

    adamw_name db "adamw_update", 0
%ifdef FUSE_PROFILE
    dbg_step_label db "GX0STEP ", 0
    dbg_step_label_len equ $ - dbg_step_label - 1
    dbg_bits_label db "GX0BITS ", 0
    dbg_bits_label_len equ $ - dbg_bits_label - 1
    dbg_upd_label db "UPDGRAD ", 0
    dbg_upd_label_len equ $ - dbg_upd_label - 1
    dbg_m_label db "M_AT_ENTRY ", 0
    dbg_m_label_len equ $ - dbg_m_label - 1
%endif
    scalar_mul_name db "scalar_mul", 0
%ifdef FUSE_ADAMW
    scale_store_name db "scale_store_f32", 0
    scale_accum_name db "scale_accum_f32", 0
%endif
    accum_name db "accum_add_div_f32", 0
    adamw_plan_in incbin ADAMW_PLAN_BIN
    adamw_chunk_plan_in incbin ADAMW_CHUNK_PLAN_BIN
    adamw_reduction_plan_in incbin ADAMW_REDUCTION_PLAN_BIN
    adamw_coverage_in incbin ADAMW_COVERAGE_BIN
    adamw_chunk_coverage_in incbin ADAMW_CHUNK_COVERAGE_BIN
    ; The full multi-step optimizer schedule stays on disk; the active step's
    ; group rows are selected at runtime from the step file, so switching
    ; optimizer steps needs no rebuild and no sliced step files.
    optimizer_schedule_file db OPTIMIZER_SCHEDULE_BIN, 0
    adamw_step_file db "tests/benchmark_schedule/d24_adamw_step_i64.bin", 0
    contribution_scales_in incbin CONTRIBUTION_SCALES_BIN
    seed_param_in incbin ADAMW_SEED_PARAM_BIN
    seed_grad_in incbin ADAMW_SEED_GRAD_BIN
    seed_zero_in incbin ADAMW_SEED_ZERO_BIN
; with gradient accumulation the build script points these at the runtime's
; per-step mean gradient files instead of the single-microstep outputs
%ifndef ADAMW_TRANSITION_GRAD_BIN
%define ADAMW_TRANSITION_GRAD_BIN "tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_f32.bin"
%endif
%ifndef ADAMW_X0_GRAD_BIN
%define ADAMW_X0_GRAD_BIN "tests/benchmark_schedule/d24_frontier_backward_x0_f32.bin"
%endif
%ifndef ADAMW_VALUE_STREAM_GRAD_BIN
%define ADAMW_VALUE_STREAM_GRAD_BIN "tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_f32.bin"
%endif
%ifndef ADAMW_LM_HEAD_GRAD_BIN
%define ADAMW_LM_HEAD_GRAD_BIN "tests/benchmark_schedule/d24_lm_head_weight_grad_sample_f32.bin"
%endif
    transition_scalar_grad_in incbin ADAMW_TRANSITION_GRAD_BIN
    transition_scalar_grad_in_size equ $ - transition_scalar_grad_in
    x0_grad_in incbin ADAMW_X0_GRAD_BIN
    x0_grad_in_size equ $ - x0_grad_in
    value_stream_grad_in incbin ADAMW_VALUE_STREAM_GRAD_BIN
    value_stream_grad_in_size equ $ - value_stream_grad_in
    lm_head_grad_in incbin ADAMW_LM_HEAD_GRAD_BIN
    lm_head_grad_in_size equ $ - lm_head_grad_in
%ifdef FUSE_ADAMW_CHAIN
    ; The fused runtime supplies live mean-gradient buffers directly; these
    ; compile-time file images remain the standalone optimizer's inputs.
    fresh_x0_grad_path db "tests/benchmark_schedule/d24_frontier_backward_x0_mean_f32.bin", 0
    fresh_transition_grad_path db "tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_mean_f32.bin", 0
    fresh_value_stream_grad_path db "tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_mean_f32.bin", 0
    fresh_lm_head_grad_path db "tests/benchmark_schedule/d24_lm_head_weight_grad_mean_f32.bin", 0
%endif

    param_out_file db "tests/benchmark_schedule/d24_adamw_param_gpu_f32.bin", 0
    first_out_file db "tests/benchmark_schedule/d24_adamw_first_gpu_f32.bin", 0
    second_out_file db "tests/benchmark_schedule/d24_adamw_second_gpu_f32.bin", 0
    summary_out_file db "tests/benchmark_schedule/d24_adamw_summary_i64.bin", 0
    parameter_file db "tests/benchmark_schedule/d24_adamw_parameter_source_f32.bin", 0
    gradient_file db "tests/benchmark_schedule/d24_adamw_reduced_parameter_grads_f32.bin", 0
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    checkpoint_in_file db ADAMW_CARRIED_CHECKPOINT_BIN, 0
%endif
%ifdef ADAMW_CHECKPOINT_OUT_BIN
    checkpoint_out_file db ADAMW_CHECKPOINT_OUT_BIN, 0
%else
    checkpoint_out_file db "tests/benchmark_schedule/d24_adamw_optimizer_checkpoint_f32.bin", 0
%endif

section .bss
    optimizer_schedule_in resb SCHEDULE_STEP_BYTES
    adamw_step_value resq 1
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    f_adamw resq 1
    f_scalar_mul resq 1
    f_accum resq 1
%ifdef FUSE_ADAMW
    f_scale_store resq 1
    f_scale_accum resq 1
    d_chunk_grad resq 1
%endif
    kernel_args resq 16
    d_ptrs resq 4
    d_resident_grad resq 1
    output_fd resq 1
    param_out_fd resq 1
    first_out_fd resq 1
    second_out_fd resq 1
    parameter_fd resq 1
    out_open_flags resq 1
    gradient_fd resq 1
    checkpoint_fd resq 1
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    checkpoint_in_fd resq 1
%endif
    current_sample_count resq 1
    current_sample_bytes resq 1
    current_group resq 1
    current_topology resq 1
    current_param_offset resq 1
    current_grad_offset resq 1
    current_first_offset resq 1
    current_second_offset resq 1
    ; packed resident d_state: the on-disk checkpoint layout reserves a gradient slot
    ; (grad offset == param offset) so param/first blocks carry ~5GB of interleaved gaps
    ; the resident optimizer never touches. Pack d_state to contiguous used regions;
    ; each chunk region's packed offset = bytes of all regions below it (generic, gap-
    ; agnostic). The checkpoint FILE writeback keeps the original chunk offsets.
    current_packed_param_offset resq 1
    current_packed_first_offset resq 1
    current_packed_second_offset resq 1
    adamw_packed_state_size resq 1
    pack_target resq 1
    contribution_idx resq 1
    fail_code resq 1
    max_parameter_end resq 1
    max_gradient_end resq 1
    max_checkpoint_end resq 1
    d_state resq 1
%ifdef FUSE_KLOOP
    kloop_seed_row resq 1       ; seed-feedback loop counter (bss: cuda calls clobber regs)
    adamw_kloop_d_state resq 1  ; published copy of d_state for the runtime's ve gather
    global adamw_kloop_d_wte
    global adamw_kloop_d_lm_head
    adamw_kloop_d_wte resq 1
    adamw_kloop_d_lm_head resq 1
%endif
%ifdef FUSE_ADAMW
    ; Phase 3 S3 (3b): resident on-device buffer holding the assembled reduced
    ; gradient, so the resident optimizer reads its grad slices device-to-device
    ; instead of round-tripping d24_adamw_reduced through disk every step.
    d_adamw_grad resq 1
%endif
    slice_ptrs resq 4
    current_output_offset resq 1
    resident_step resq 1
    ; #2b real head training: the wte(kind0)/lm_head(kind1) checkpoint block bases +
    ; byte sizes, scanned from adamw_plan once, so res_init can seed d_state.head from
    ; the REAL init (lm_head_seed_in) instead of the 0.75 fixture. Both head kinds init
    ; from lm_head_seed_in (the runtime ties wte==lm_head==lm_head_seed_in).
    head_wte_base resq 1
    head_wte_bytes resq 1
    head_lmh_base resq 1
    head_lmh_bytes resq 1
%ifdef FUSE_PROFILE
    dbg_grad_probe resd 1
%endif
    resident_chunk resq 1
    schedule_fd resq 1
    h_param resb SAMPLE_BYTES
    h_grad resb SAMPLE_BYTES
    d_chunk_source resq 1
    h_summary resq (ADAMW_CHUNK_ROWS * SUMMARY_FIELDS)

section .text
%ifdef FUSE_ADAMW_CHAIN
; chained into the fused runtime process: reuse its context/module and, when done,
; jmp to the resident Muon phase (which also reuses the shared context).
global adamw_fused_entry
extern fuse_ctx
extern fuse_module
; the runtime's live host grad-mean buffers (in-process handoff, no disk round-trip)
extern adamw_x0_grad_accum
extern adamw_transition_scalar_accum
extern adamw_value_stream_accum_ptr
extern adamw_lm_head_grad_accum_ptr
extern muon_fused_entry
%ifdef FUSE_KLOOP
extern runtime_wte_mean_device, runtime_ve_mean_device, runtime_lm_mean_device
extern kloop_step               ; shared outer-step counter (1..K)
extern training_update_offset, training_adamw_ptr, training_schedule
%ifdef FUSE_PROFILE
extern kloop_prof_mark
extern print_uint
%endif
; K-loop: after each step, dtoh the updated seed-kind params from d_state into the
; runtime's seed buffers (keyed by the plan's PLAN_KIND) so the next forward uses
; the updated embeddings/head/lambdas. The head is UNTIED: wte (kind 0) goes to
; its own runtime buffer, lm_head (kind 1) to the incbin seed.
extern lm_head_seed_in
extern kloop_wte_seed_ptr
extern kloop_resident_seed_mode
extern resid_lambda_seed_in
extern x0_lambda_seed_in
; the runtime's per-window value-embed gather reads the kind-9 tables straight
; from the resident state, so publish its device pointer.
global adamw_kloop_d_state
%define ADAMW_KIND_WTE 0
%define ADAMW_KIND_LM_HEAD 1
%define ADAMW_KIND_RESID_LAMBDAS 10
%define ADAMW_KIND_X0_LAMBDAS 11
%endif
%else
global _start
%ifdef COMBINED_OPTIMIZER
extern muon_optimizer_entry
%endif
%endif

%macro WRITE_OUTPUT 3
    mov rdi, %1
    mov rsi, 577
    mov rdx, 420
    call sys_open
    mov [output_fd], rax
    mov rdi, [output_fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    mov rdi, [output_fd]
    call sys_close
%endmacro

%macro ALLOC_EMPTY 2
    lea rdi, [d_ptrs + %1]
    mov rsi, %2
    call cuda_mem_alloc
%endmacro

%macro OPEN_STREAM_OUTPUT 2
    mov rdi, %1
    mov rsi, [out_open_flags]
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [%2], rax
%endmacro

%macro COPY_SEED 2
    mov rdi, [d_ptrs + %1]
    lea rsi, [%2]
    mov rdx, SAMPLE_BYTES
    call cuda_memcpy_htod
%endmacro

%macro SET_PTR_ARG 2
    lea rax, [d_ptrs + %2]
    mov [kernel_args + %1], rax
%endmacro

%macro LAUNCH_1D 2
    mov rdi, [%1]
    mov rsi, [current_sample_count]
    add rsi, 255
    shr rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, %2
%ifndef FUSE_ADAMW
    call cuda_ctx_synchronize
%endif
%endmacro

%macro PUSH_ARG 2
    push %2
    mov rax, rsp
    mov [kernel_args + %1], rax
%endmacro

%ifdef FUSE_ADAMW_CHAIN
adamw_fused_entry:
%else
_start:
%endif
    mov qword [fail_code], 1
%ifdef FUSE_KLOOP
    mov rax, [kloop_step]
    add rax, [training_update_offset]
    dec rax
    imul rax, SCHEDULE_STEP_BYTES
    lea rsi, [training_schedule + rax]
    lea rdi, [optimizer_schedule_in]
    mov ecx, SCHEDULE_STEP_BYTES / 8
    rep movsq
%else
    ; runtime optimizer-schedule step selection (missing step file = step 1)
    mov rdi, adamw_step_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .schedule_step_default
    mov r15, rax
    mov rdi, rax
    lea rsi, [adamw_step_value]
    mov rdx, 8
    xor rcx, rcx
    call sys_pread
    cmp rax, 8
    jne fail
    mov rdi, r15
    call sys_close
    cmp qword [adamw_step_value], 1
    jl fail
    jmp .schedule_step_ready
.schedule_step_default:
    mov qword [adamw_step_value], 1
.schedule_step_ready:
    mov rdi, optimizer_schedule_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r15, rax
    mov rdi, rax
    lea rsi, [optimizer_schedule_in]
    mov rdx, SCHEDULE_STEP_BYTES
    mov rcx, [adamw_step_value]
    dec rcx
    imul rcx, SCHEDULE_STEP_BYTES
    call sys_pread
    cmp rax, SCHEDULE_STEP_BYTES
    jne fail
    mov rdi, r15
    call sys_close
%endif

%ifdef FUSE_ADAMW_CHAIN
    ; reuse the runtime's live CUDA context + module (kernels.ptx holds the AdamW
    ; kernels too); don't create/destroy — the Muon phase runs after us on it.
    mov rax, [fuse_ctx]
    mov [cu_ctx], rax
    mov rax, [fuse_module]
    mov [cu_module], rax
    ; Chunk assembly reads the runtime's immutable mean-gradient buffers
    ; directly. They remain live until both optimizers finish this step.
%ifdef FUSE_PROFILE
%ifdef FUSE_KLOOP
    ; DIAGNOSTIC: chunk 0 of the AdamW plan is sourced from the x0 mean
    ; (BACKWARD_X0, 3072 real values). Print its first float's bit pattern per
    ; outer step to see whether reload_fresh_grad got a fresh step-1 mean.
    lea rdi, [dbg_step_label]
    mov rsi, dbg_step_label_len
    call sys_print
    mov rdi, [kloop_step]
    call print_uint
    lea rdi, [dbg_bits_label]
    mov rsi, dbg_bits_label_len
    call sys_print
    mov rax, [adamw_x0_grad_accum]
    mov edi, dword [rax]
    call print_uint
%endif
    mov dil, 'R'                        ; fresh mean-gradient reload from disk
    call kloop_prof_mark
%endif
%else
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
    lea rdi, [f_adamw]
    mov rsi, [cu_module]
    lea rdx, [adamw_name]
    call cuda_module_get_function
    lea rdi, [f_scalar_mul]
    mov rsi, [cu_module]
    lea rdx, [scalar_mul_name]
    call cuda_module_get_function
    lea rdi, [f_accum]
    mov rsi, [cu_module]
    lea rdx, [accum_name]
    call cuda_module_get_function

%ifdef FUSE_ADAMW
    lea rdi, [f_scale_store]
    mov rsi, [cu_module]
    lea rdx, [scale_store_name]
    call cuda_module_get_function
    lea rdi, [f_scale_accum]
    mov rsi, [cu_module]
    lea rdx, [scale_accum_name]
    call cuda_module_get_function
%endif

    ALLOC_EMPTY 0, SAMPLE_BYTES
    ALLOC_EMPTY 8, SAMPLE_BYTES
    ALLOC_EMPTY 16, SAMPLE_BYTES
    ALLOC_EMPTY 24, SAMPLE_BYTES

%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    mov rdi, checkpoint_in_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_in_fd], rax
%endif

    ; O_TRUNC on the multi-GB outputs (parameter source 5.5GB, gradient 2.8GB,
    ; checkpoint 13.9GB, three stream outputs) releases their extents. Under the
    ; K-loop this entry runs every outer step, so truncate only on the first;
    ; afterwards every byte is rewritten at the same offsets and the holes stay
    ; holes.
    mov qword [out_open_flags], O_WRONLY | O_CREAT | O_TRUNC
%ifdef FUSE_KLOOP
    cmp qword [kloop_step], 1
    je .kloop_open_flags_done
    mov qword [out_open_flags], O_WRONLY | O_CREAT
.kloop_open_flags_done:
%endif
    mov rdi, parameter_file
    mov rsi, [out_open_flags]
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [parameter_fd], rax
    mov qword [max_parameter_end], 0

    mov rdi, gradient_file
    mov rsi, [out_open_flags]
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [gradient_fd], rax
    mov qword [max_gradient_end], 0

    xor r12, r12
.source_fixture_loop:
    mov qword [fail_code], 10
    cmp r12, ADAMW_ROWS
    jge .source_fixture_done
    mov r13, r12
    imul r13, ADAMW_ROW_BYTES
    mov r14, r12
    imul r14, REDUCE_ROW_BYTES
    mov r15, r12
    imul r15, COVERAGE_ROW_BYTES
    cmp [adamw_reduction_plan_in + r14], r12
    jne fail
    cmp [adamw_reduction_plan_in + r14 + REDUCE_ADAMW_ORDINAL * 8], r12
    jne fail
    cmp [adamw_coverage_in + r15 + COVERAGE_ADAMW_ORDINAL * 8], r12
    jne fail
    mov rax, [adamw_plan_in + r13 + PLAN_TOPOLOGY_ROW * 8]
    cmp rax, [adamw_reduction_plan_in + r14 + REDUCE_TOPOLOGY_ROW * 8]
    jne fail
    cmp rax, [adamw_coverage_in + r15 + COVERAGE_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [adamw_plan_in + r13 + PLAN_KIND * 8]
    cmp rax, [adamw_coverage_in + r15 + COVERAGE_KIND * 8]
    jne fail
    mov rax, [adamw_plan_in + r13 + PLAN_GRAD_OFFSET * 8]
    cmp rax, [adamw_reduction_plan_in + r14 + REDUCE_OFFSET * 8]
    jne fail
    mov rax, [adamw_plan_in + r13 + PLAN_PARAMETER_COUNT * 8]
    cmp rax, [adamw_reduction_plan_in + r14 + REDUCE_VALUE_COUNT * 8]
    jne fail
    cmp rax, [adamw_coverage_in + r15 + COVERAGE_VALUE_COUNT * 8]
    jne fail
    mov r11, [adamw_coverage_in + r15 + COVERAGE_REAL_COUNT * 8]
    add r11, [adamw_coverage_in + r15 + COVERAGE_ZERO_COUNT * 8]
    add r11, [adamw_coverage_in + r15 + COVERAGE_FIXTURE_COUNT * 8]
    cmp r11, rax
    jne fail
    shl rax, 2
    cmp rax, [adamw_reduction_plan_in + r14 + REDUCE_BYTE_COUNT * 8]
    jne fail
    cmp qword [adamw_reduction_plan_in + r14 + REDUCE_GRAD_ACCUM * 8], ADAMW_GRAD_ACCUM
    jne fail
    cmp qword [adamw_reduction_plan_in + r14 + REDUCE_WORLD_SIZE * 8], ADAMW_WORLD_SIZE
    jne fail
    cmp qword [adamw_reduction_plan_in + r14 + REDUCE_CONTRIBUTIONS * 8], CONTRIBUTIONS
    jne fail
    cmp qword [adamw_reduction_plan_in + r14 + REDUCE_DIVISOR * 8], CONTRIBUTIONS
    jne fail
    mov r10, [adamw_plan_in + r13 + PLAN_PARAMETER_COUNT * 8]
    mov rax, r10
    shl rax, 2
    add rax, [adamw_plan_in + r13 + PLAN_PARAM_OFFSET * 8]
    cmp rax, [max_parameter_end]
    jle .parameter_max_ready
    mov [max_parameter_end], rax
.parameter_max_ready:
    mov rax, r10
    shl rax, 2
    add rax, [adamw_plan_in + r13 + PLAN_GRAD_OFFSET * 8]
    cmp rax, [max_gradient_end]
    jle .gradient_max_ready
    mov [max_gradient_end], rax
.gradient_max_ready:
    ; full param+first+second span (checkpoint blob size) for the resident alloc
    mov rax, r10
    shl rax, 2
    add rax, [adamw_plan_in + r13 + PLAN_SECOND_OFFSET * 8]
    cmp rax, [max_checkpoint_end]
    jle .checkpoint_max_ready
    mov [max_checkpoint_end], rax
.checkpoint_max_ready:
    mov qword [fail_code], 11
    inc r12
    jmp .source_fixture_loop
.source_fixture_done:
%ifdef FUSE_ADAMW
    ; allocate the resident reduced-gradient buffer now that max_gradient_end is
    ; final; the source loop below device-copies each assembled chunk grad into it.
    ; K-loop: freed at the end of each non-final step (see .kloop_seed_done) so it
    ; never coexists with the runtime's d_reduced_anchor -- the seq2048 fused run is
    ; ~2.9GB over the A6000's 49,140MiB when both are resident. Re-zeroed on every
    ; allocation, so hole regions still read as 0 exactly as before.
    cmp qword [d_adamw_grad], 0
    jne .adamw_grad_buffer_ready
    lea rdi, [d_adamw_grad]
    mov rsi, [max_gradient_end]
    call cuda_mem_alloc
    ; zero it so hole regions (chunk slots the source loop leaves unwritten) read
    ; as 0 — matching the fresh/ftruncated disk file the golden path reads.
    mov rdi, [d_adamw_grad]
    xor rsi, rsi
    mov rdx, [max_gradient_end]
    call cuda_mem_set_d8
.adamw_grad_buffer_ready:
%endif
    xor r12, r12
.chunk_source_loop:
    ; The default source is owned staging. Full resident mean slices may bind
    ; directly for this chunk without changing ownership or subsequent writes.
    mov rax, [d_ptrs + 0]
    mov [d_chunk_source], rax
    mov qword [fail_code], 31
    cmp r12, ADAMW_CHUNK_ROWS
    jge .chunk_source_done
    mov r15, r12
    imul r15, ADAMW_CHUNK_ROW_BYTES
    mov r13, r12
    imul r13, CHUNK_COVERAGE_ROW_BYTES

    cmp [adamw_chunk_plan_in + r15], r12
    jne fail
    cmp [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_CHUNK_ORDINAL * 8], r12
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_ADAMW_ORDINAL * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ADAMW_ORDINAL * 8]
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_TOPOLOGY_ROW * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_KIND * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_KIND * 8]
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_VALUE_OFFSET * 8]
    jne fail
    mov r10, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_COUNT * 8]
    cmp r10, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_VALUE_COUNT * 8]
    jne fail
    cmp r10, SAMPLE_VALUES
    jg fail
    mov r11, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_REAL_COUNT * 8]
    add r11, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ZERO_COUNT * 8]
    add r11, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8]
    cmp r11, r10
    jne fail

    mov [current_sample_count], r10
    mov rax, r10
    shl rax, 2
    mov [current_sample_bytes], rax
%ifdef FUSE_KLOOP
    ; the ~5.5GB parameter source is read only by .resident_init, which runs on
    ; the first outer step; d_state carries the params from then on
    cmp qword [kloop_step], 1
    jne .chunk_param_source_done
%endif
    mov rdi, [parameter_fd]
    lea rsi, [seed_param_in]
    mov rdx, [current_sample_bytes]
    mov rcx, [adamw_chunk_plan_in + r15 + CHUNK_PARAM_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
.chunk_param_source_done:

    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_KIND * 8]
    cmp rax, ADAMW_COVERAGE_FIXTURE
    je .prepare_chunk_fixture_gradient
    cmp rax, ADAMW_COVERAGE_TRANSITION_SCALAR
    je .prepare_chunk_transition_scalar_gradient
    cmp rax, ADAMW_COVERAGE_X0_EMBEDDING_SAMPLE
    je .prepare_chunk_x0_embedding_gradient
    cmp rax, ADAMW_COVERAGE_VALUE_STREAM_SAMPLE
    je .prepare_chunk_value_stream_gradient
    cmp rax, ADAMW_COVERAGE_LM_HEAD_SAMPLE
    je .prepare_chunk_lm_head_gradient
    jmp fail
.prepare_chunk_fixture_gradient:
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_VALUE_COUNT * 8]
    je .prepare_chunk_fixture_seed
    cmp rax, 0
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ZERO_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_VALUE_COUNT * 8]
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.prepare_chunk_fixture_seed:
    mov rdi, [d_ptrs + 0]
    lea rsi, [seed_grad_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.prepare_chunk_x0_embedding_gradient:
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_ID * 8], ADAMW_SOURCE_BACKWARD_X0
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_REAL_COUNT * 8]
    jne fail
    cmp rax, 0
    jne .chunk_x0_embedding_has_real
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8], 0
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ZERO_COUNT * 8]
    cmp rax, [current_sample_count]
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.chunk_x0_embedding_has_real:
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
    sub rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    cmp rax, 0
    jl fail
    mov r11, rax
    add rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    jg fail
    ; Complete source coverage can be uploaded without a seeded host scratch.
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    je .chunk_x0_embedding_direct
    cld
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8], 0
    jne .chunk_x0_embedding_seed_fixture
    lea rsi, [seed_zero_in]
    jmp .chunk_x0_embedding_seed_ready
.chunk_x0_embedding_seed_fixture:
    lea rsi, [seed_grad_in]
.chunk_x0_embedding_seed_ready:
    lea rdi, [h_grad]
    mov rcx, [current_sample_count]
    rep movsd
    ; The covered source interval is contiguous; copy its exact F32 bits.
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    imul rdx, D24_MODEL_DIM
    add rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_wte_mean_device]
    test rsi, rsi
    jz .resident_wte_partial_host
    lea rsi, [rsi + rdx * 4]
    lea rdi, [h_grad + r11 * 4]
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    jmp .chunk_x0_embedding_gradient_done
.resident_wte_partial_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_x0_grad_accum]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [x0_grad_in + rdx * 4]
%endif
    lea rdi, [h_grad + r11 * 4]
    mov rcx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    rep movsd
    jmp .chunk_x0_embedding_gradient_done
.chunk_x0_embedding_direct:
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    imul rdx, D24_MODEL_DIM
    add rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_wte_mean_device]
    test rsi, rsi
    jz .resident_wte_direct_host
    lea rsi, [rsi + rdx * 4]
    mov [d_chunk_source], rsi
    jmp .chunk_gradient_source_ready
.resident_wte_direct_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_x0_grad_accum]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [x0_grad_in + rdx * 4]
%endif
    mov rdi, [d_ptrs + 0]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.chunk_x0_embedding_gradient_done:
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.prepare_chunk_value_stream_gradient:
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_ID * 8], ADAMW_SOURCE_BACKWARD_VALUE_STREAM
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_REAL_COUNT * 8]
    jne fail
    cmp rax, 0
    jne .chunk_value_stream_has_real
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8], 0
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ZERO_COUNT * 8]
    cmp rax, [current_sample_count]
    jne fail
    mov rdi, [d_ptrs + 0]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.chunk_value_stream_has_real:
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
    sub rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    cmp rax, 0
    jl fail
    mov r11, rax
    add rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    jg fail
    ; Complete source coverage can be uploaded without a seeded host scratch.
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    je .chunk_value_stream_direct
    cld
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8], 0
    jne .chunk_value_stream_seed_fixture
    lea rsi, [seed_zero_in]
    jmp .chunk_value_stream_seed_ready
.chunk_value_stream_seed_fixture:
    lea rsi, [seed_grad_in]
.chunk_value_stream_seed_ready:
    lea rdi, [h_grad]
    mov rcx, [current_sample_count]
    rep movsd
    ; The covered source interval is contiguous; copy its exact F32 bits.
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    imul rdx, D24_VALUE_STREAM_ROW_VALUES
    add rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_ve_mean_device]
    test rsi, rsi
    jz .resident_ve_partial_host
    lea rsi, [rsi + rdx * 4]
    lea rdi, [h_grad + r11 * 4]
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    jmp .chunk_value_stream_gradient_done
.resident_ve_partial_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_value_stream_accum_ptr]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [value_stream_grad_in + rdx * 4]
%endif
    lea rdi, [h_grad + r11 * 4]
    mov rcx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    rep movsd
    jmp .chunk_value_stream_gradient_done
.chunk_value_stream_direct:
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    imul rdx, D24_VALUE_STREAM_ROW_VALUES
    add rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_ve_mean_device]
    test rsi, rsi
    jz .resident_ve_direct_host
    lea rsi, [rsi + rdx * 4]
    mov [d_chunk_source], rsi
    jmp .chunk_gradient_source_ready
.resident_ve_direct_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_value_stream_accum_ptr]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [value_stream_grad_in + rdx * 4]
%endif
    mov rdi, [d_ptrs + 0]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.chunk_value_stream_gradient_done:
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.prepare_chunk_lm_head_gradient:
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_ID * 8], ADAMW_SOURCE_BACKWARD_LM_HEAD
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_REAL_COUNT * 8]
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
    sub rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    cmp rax, 0
    jl fail
    mov r11, rax
    add rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    jg fail
    ; Complete source coverage can be uploaded without a seeded host scratch.
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    je .chunk_lm_head_direct
    cld
    lea rsi, [seed_grad_in]
    lea rdi, [h_grad]
    mov rcx, [current_sample_count]
    rep movsd
    ; The covered source interval is contiguous; copy its exact F32 bits.
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_lm_mean_device]
    test rsi, rsi
    jz .resident_lm_partial_host
    lea rsi, [rsi + rdx * 4]
    lea rdi, [h_grad + r11 * 4]
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    jmp .chunk_lm_head_gradient_done
.resident_lm_partial_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_lm_head_grad_accum_ptr]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [lm_head_grad_in + rdx * 4]
%endif
    lea rdi, [h_grad + r11 * 4]
    mov rcx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    rep movsd
    jmp .chunk_lm_head_gradient_done
.chunk_lm_head_direct:
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_OFFSET * 8]
%ifdef FUSE_KLOOP
    mov rsi, [runtime_lm_mean_device]
    test rsi, rsi
    jz .resident_lm_direct_host
    lea rsi, [rsi + rdx * 4]
    mov [d_chunk_source], rsi
    jmp .chunk_gradient_source_ready
.resident_lm_direct_host:
%endif
%ifdef FUSE_ADAMW_CHAIN
    mov rsi, [adamw_lm_head_grad_accum_ptr]
    lea rsi, [rsi + rdx * 4]
%else
    lea rsi, [lm_head_grad_in + rdx * 4]
%endif
    mov rdi, [d_ptrs + 0]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.chunk_lm_head_gradient_done:
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .chunk_gradient_source_ready
.prepare_chunk_transition_scalar_gradient:
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_ID * 8], ADAMW_SOURCE_TRANSITION_SCALARS
    jne fail
    cmp qword [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_FIXTURE_COUNT * 8], 0
    jne fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    cmp rax, 0
    jl fail
    cmp rax, 1
    jg fail
    mov rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_REAL_COUNT * 8]
    jne fail
    mov r11, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_ZERO_COUNT * 8]
    mov rax, r11
    add rax, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    cmp rax, [current_sample_count]
    jg fail
    cld
    lea rsi, [seed_zero_in]
    lea rdi, [h_grad]
    mov rcx, [current_sample_count]
    rep movsd
    xor r14, r14
.chunk_scalar_gradient_loop:
    cmp r14, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_VALUE_COUNT * 8]
    jge .chunk_scalar_gradient_done
    mov rdx, [adamw_chunk_coverage_in + r13 + CHUNK_COVERAGE_SOURCE_COLUMN * 8]
    shl rdx, 2
%ifdef FUSE_ADAMW_CHAIN
    lea rax, [adamw_transition_scalar_accum]
    add rax, rdx
    mov eax, [rax + r14 * 8]
%else
    mov eax, [transition_scalar_grad_in + rdx + r14 * 8]
%endif
    mov rdx, r11
    add rdx, r14
    mov [h_grad + rdx * 4], eax
    inc r14
    jmp .chunk_scalar_gradient_loop
.chunk_scalar_gradient_done:
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
.chunk_gradient_source_ready:
%ifdef FUSE_ADAMW
    ; Reduce directly into the persistent gradient slice. The first contribution
    ; adds to positive zero in its kernel, so neither a zero upload nor the
    ; per-contribution scalar scratch or final device copy is needed.
    mov rax, [d_adamw_grad]
    add rax, [adamw_chunk_plan_in + r15 + CHUNK_GRAD_OFFSET * 8]
    mov [d_chunk_grad], rax
    mov qword [contribution_idx], 0
.chunk_resident_contribution_loop:
    mov r14, [contribution_idx]
    cmp r14, CONTRIBUTIONS
    jge .chunk_gradient_contributions_done
    lea rax, [d_chunk_grad]
    mov [kernel_args + 0], rax
    lea rax, [d_chunk_source]
    mov [kernel_args + 8], rax
    mov eax, [contribution_scales_in + r14 * 4]
    PUSH_ARG 16, rax
    mov rax, CONTRIBUTIONS
    PUSH_ARG 24, rax
    mov rax, [current_sample_count]
    PUSH_ARG 32, rax
    test r14, r14
    jnz .chunk_resident_accumulate
    LAUNCH_1D f_scale_store, 24
    jmp .chunk_resident_contribution_next
.chunk_resident_accumulate:
    LAUNCH_1D f_scale_accum, 24
.chunk_resident_contribution_next:
    inc qword [contribution_idx]
    jmp .chunk_resident_contribution_loop
%else
    mov rdi, [d_ptrs + 8]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov qword [contribution_idx], 0
.chunk_gradient_contribution_loop:
    mov r14, [contribution_idx]
    cmp r14, CONTRIBUTIONS
    jge .chunk_gradient_contributions_done
    SET_PTR_ARG 0, 0
    SET_PTR_ARG 8, 16
    mov eax, [contribution_scales_in + r14 * 4]
    PUSH_ARG 16, rax
    mov rax, [current_sample_count]
    PUSH_ARG 24, rax
    LAUNCH_1D f_scalar_mul, 16
    SET_PTR_ARG 0, 8
    SET_PTR_ARG 8, 16
    mov rax, CONTRIBUTIONS
    PUSH_ARG 16, rax
    mov rax, [current_sample_count]
    PUSH_ARG 24, rax
    LAUNCH_1D f_accum, 16
    inc qword [contribution_idx]
    jmp .chunk_gradient_contribution_loop
%endif
.chunk_gradient_contributions_done:
    mov qword [fail_code], 12
%ifdef FUSE_ADAMW
%ifdef FUSE_KLOOP
    ; K-loop: the assembled gradient is consumed on-device from d_adamw_grad; the
    ; ~2.82GB DtoH + pwrite only exists so external consumers can read the last
    ; step's gradient. Emit on the final step only, exactly as the runtime does
    ; for its own reduced-gradient image.
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jl .chunk_gradient_emit_done
%endif
%endif
    lea rdi, [h_grad]
%ifdef FUSE_ADAMW
    mov rsi, [d_chunk_grad]
%else
    mov rsi, [d_ptrs + 8]
%endif
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [gradient_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [adamw_chunk_plan_in + r15 + CHUNK_GRAD_OFFSET * 8]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
.chunk_gradient_emit_done:

    inc r12
    jmp .chunk_source_loop
.chunk_source_done:
%ifdef FUSE_PROFILE
    mov dil, 'S'                        ; gradient assembly (host loops + HtoD)
    call kloop_prof_mark
%endif
    mov qword [fail_code], 13
    mov rdi, [parameter_fd]
    mov rsi, [max_parameter_end]
    call sys_ftruncate
    cmp rax, 0
    jne fail
    mov rdi, [parameter_fd]
    call sys_close

    mov rdi, [gradient_fd]
    mov rsi, [max_gradient_end]
    call sys_ftruncate
    cmp rax, 0
    jne fail
    mov rdi, [gradient_fd]
    call sys_close

    mov rdi, gradient_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [gradient_fd], rax

    mov rdi, parameter_file
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    mov rsi, 2
%else
    mov rsi, O_RDONLY
%endif
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [parameter_fd], rax

    mov rdi, checkpoint_out_file
    mov rsi, [out_open_flags]
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [checkpoint_fd], rax
%if ADAMW_RESIDENT_BLOCK == 0
    ; single-step path rebuilds this max in .row_loop; the resident path needs
    ; the value already computed in the source-fixture validation loop (it sizes
    ; the d_state allocation), so don't reset it there.
    mov qword [max_checkpoint_end], 0
%endif
    OPEN_STREAM_OUTPUT param_out_file, param_out_fd
    OPEN_STREAM_OUTPUT first_out_file, first_out_fd
    OPEN_STREAM_OUTPUT second_out_file, second_out_fd
%if ADAMW_RESIDENT_BLOCK
    jmp .resident_run
%endif
    xor r12, r12
.row_loop:
    mov qword [fail_code], 20
    cmp r12, ADAMW_CHUNK_ROWS
    jge .rows_done

    mov r15, r12
    imul r15, ADAMW_CHUNK_ROW_BYTES
    mov r13, [adamw_chunk_plan_in + r15 + CHUNK_ADAMW_ORDINAL * 8]
    imul r13, ADAMW_ROW_BYTES
    mov r10, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_COUNT * 8]
    cmp r10, SAMPLE_VALUES
    jg fail
    mov r11, [adamw_chunk_plan_in + r15 + CHUNK_GROUP * 8]
    cmp r11, SCHEDULE_GROUPS
    jae fail
    mov [current_sample_count], r10
    mov rax, r10
    shl rax, 2
    mov [current_sample_bytes], rax
    mov [current_group], r11
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_TOPOLOGY_ROW * 8]
    cmp rax, [adamw_plan_in + r13 + PLAN_TOPOLOGY_ROW * 8]
    jne fail
    mov [current_topology], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_KIND * 8]
    cmp rax, [adamw_plan_in + r13 + PLAN_KIND * 8]
    jne fail
    mov rax, [adamw_plan_in + r13 + PLAN_GROUP * 8]
    cmp rax, [current_group]
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    add rax, [current_sample_count]
    cmp rax, [adamw_plan_in + r13 + PLAN_PARAMETER_COUNT * 8]
    jg fail
    mov rax, [adamw_plan_in + r13 + PLAN_PARAM_OFFSET * 8]
    mov rdx, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    shl rdx, 2
    add rax, rdx
    cmp rax, [adamw_chunk_plan_in + r15 + CHUNK_PARAM_OFFSET * 8]
    jne fail
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_PARAM_OFFSET * 8]
    mov [current_param_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_GRAD_OFFSET * 8]
    mov [current_grad_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_FIRST_OFFSET * 8]
    mov [current_first_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_SECOND_OFFSET * 8]
    mov [current_second_offset], rax
    mov rax, [adamw_plan_in + r13 + PLAN_PARAMETER_COUNT * 8]
    shl rax, 2
    add rax, [adamw_plan_in + r13 + PLAN_SECOND_OFFSET * 8]
    cmp rax, [max_checkpoint_end]
    jle .max_checkpoint_ready
    mov [max_checkpoint_end], rax
.max_checkpoint_ready:

    mov qword [fail_code], 19
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [parameter_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
%else
    COPY_SEED 0, seed_param_in
    mov rdi, [parameter_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
%endif
    mov rdi, [d_ptrs + 0]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov qword [fail_code], 21
    mov rdi, [gradient_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_grad_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_first_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [d_ptrs + 16]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov rdi, [checkpoint_in_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_second_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [d_ptrs + 24]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
%else
    COPY_SEED 16, seed_zero_in
    COPY_SEED 24, seed_zero_in
%endif

    SET_PTR_ARG 0, 0
    mov qword [fail_code], 22
    SET_PTR_ARG 8, 8
    SET_PTR_ARG 16, 16
    SET_PTR_ARG 24, 24

    mov rax, [current_sample_count]
    PUSH_ARG 32, rax
    mov r14, [current_group]
    imul r14, SCHEDULE_GROUP_BYTES
    mov eax, [optimizer_schedule_in + r14 + 0 * 4]
    PUSH_ARG 40, rax
    mov eax, [optimizer_schedule_in + r14 + 1 * 4]
    PUSH_ARG 48, rax
    mov eax, [optimizer_schedule_in + r14 + 2 * 4]
    PUSH_ARG 56, rax
    mov eax, [optimizer_schedule_in + r14 + 3 * 4]
    PUSH_ARG 64, rax
    mov eax, [optimizer_schedule_in + r14 + 4 * 4]
    PUSH_ARG 72, rax
    mov eax, [optimizer_schedule_in + r14 + 5 * 4]
    PUSH_ARG 80, rax
    mov eax, [optimizer_schedule_in + r14 + 6 * 4]
    PUSH_ARG 88, rax

    mov rdi, [f_adamw]
    mov qword [fail_code], 23
    mov rsi, [current_sample_count]
    add rsi, 255
    shr rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 64
%ifndef FUSE_ADAMW
    call cuda_ctx_synchronize
%endif

    mov qword [fail_code], 24
    mov r14, [adamw_chunk_plan_in + r15 + CHUNK_OUTPUT_OFFSET * 8]
    shl r14, 2

    lea rdi, [h_param]
    mov rsi, [d_ptrs + 0]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [param_out_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, r14
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail

    lea rdi, [h_grad]
    mov rsi, [d_ptrs + 16]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [first_out_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, r14
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_first_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail

    lea rdi, [h_grad]
    mov rsi, [d_ptrs + 24]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [second_out_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, r14
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_second_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail

    mov r14, r12
    imul r14, SUMMARY_ROW_BYTES
    mov [h_summary + r14 + 0], r12
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_ADAMW_ORDINAL * 8]
    mov [h_summary + r14 + 8], rax
    mov rax, [current_topology]
    mov [h_summary + r14 + 16], rax
    mov rax, [current_group]
    mov [h_summary + r14 + 24], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    mov [h_summary + r14 + 32], rax
    mov rax, [current_sample_count]
    mov [h_summary + r14 + 40], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_OUTPUT_OFFSET * 8]
    mov [h_summary + r14 + 48], rax

    inc r12
    jmp .row_loop

.rows_done:
    mov qword [fail_code], 30
    mov rdi, [checkpoint_fd]
    mov rsi, [max_checkpoint_end]
    call sys_ftruncate
    cmp rax, 0
    jne fail
    mov rdi, [checkpoint_fd]
    call sys_close
    test rax, rax
    js fail
    mov rdi, [parameter_fd]
    call sys_close
    mov rdi, [gradient_fd]
    call sys_close
    mov rdi, [param_out_fd]
    call sys_close
    mov rdi, [first_out_fd]
    call sys_close
    mov rdi, [second_out_fd]
    call sys_close
%ifdef ADAMW_CARRIED_CHECKPOINT_BIN
    mov rdi, [checkpoint_in_fd]
    call sys_close
%endif

    WRITE_OUTPUT summary_out_file, h_summary, (ADAMW_CHUNK_ROWS * SUMMARY_ROW_BYTES)

    mov rdi, [d_ptrs + 0]
    call cuda_mem_free
    mov rdi, [d_ptrs + 8]
    call cuda_mem_free
    mov rdi, [d_ptrs + 16]
    call cuda_mem_free
    mov rdi, [d_ptrs + 24]
    call cuda_mem_free
%ifndef FUSE_ADAMW_CHAIN
    mov rdi, [cu_ctx]
    call cuda_ctx_destroy
%endif

    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
%ifdef FUSE_ADAMW_CHAIN
    ; AdamW phase done; context stays alive for the resident Muon phase
%ifdef FUSE_PROFILE
    mov dil, 'A'
    call kloop_prof_mark
%endif
    jmp muon_fused_entry
%elifdef COMBINED_OPTIMIZER
    ; AdamW phase done + context destroyed; fall through to the resident Muon phase
    jmp muon_optimizer_entry
%else
    xor rdi, rdi
    call sys_exit
%endif

%if ADAMW_RESIDENT_BLOCK
; Resident multi-step path: allocate the full param+first+second blob on the GPU
; once, initialise it from the seed params (moments zeroed), apply ADAMW_RESIDENT_STEPS
; optimizer steps in place (state never leaves the GPU between steps), then write
; the checkpoint + output files once. Gradients still arrive per step (streamed
; here from the fixed reduced-grad file; in a merged loop they'd come straight
; from the on-GPU backward). Verified bit-identical to the same number of
; sequential file-carried steps.
.resident_run:
    mov qword [fail_code], 40
%ifdef FUSE_KLOOP
    ; K-loop: d_state + schedule fd persist across outer steps — set up only on
    ; step 1, then reuse the resident state and step once per outer iteration.
    cmp qword [kloop_step], 1
    jne .resident_init_done
%endif
    ; PACKED resident d_state: reclaim the reserved gradient/gap regions the checkpoint
    ; layout carries (~5GB). packed size = all chunk regions below the file span end.
    mov rax, [max_checkpoint_end]
    ADAMW_PACK_OFF
    mov [adamw_packed_state_size], rax
    lea rdi, [d_state]
    mov rsi, [adamw_packed_state_size]
    call cuda_mem_alloc
%ifdef FUSE_KLOOP
    mov rax, [d_state]
    mov [adamw_kloop_d_state], rax
%endif

%ifndef FUSE_KLOOP
    mov rdi, optimizer_schedule_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    cmp rax, 0
    jl fail
    mov [schedule_fd], rax
%endif

    ; ---- init: seed params into resident state, zero the moments ----
    ; K-loop: adamw_fused_entry is re-entered on every outer step, but d_state
    ; persists. Re-running this reseeds the params AND zeroes first/second, i.e.
    ; throws the AdamW moments away every step -- the K-loop would not be doing
    ; multi-step AdamW at all. Init once.
    ; (kloop_verify could not catch this: at step 1 both paths start from
    ; m = v = 0, so step 1's update matches and step 2's *gradient* is
    ; byte-identical, which is all that harness compares. The divergence is in
    ; step 2's *update*.)
    mov qword [fail_code], 41
%ifdef FUSE_KLOOP
    cmp qword [kloop_step], 1
    jne .resident_init_done
%endif
%ifdef FUSE_KLOOP_REAL_HEAD
    ; #2b: scan adamw_plan once for the wte(0)/lm_head(1) block base + byte size so
    ; res_init can seed d_state.head from the real init instead of the 0.75 fixture.
    mov qword [head_wte_base], -1
    mov qword [head_lmh_base], -1
    xor r12, r12
.head_scan_loop:
    cmp r12, ADAMW_ROWS
    jge .head_scan_done
    mov r13, r12
    imul r13, ADAMW_ROW_BYTES
    mov rax, [adamw_plan_in + r13 + PLAN_KIND * 8]
    mov rbx, [adamw_plan_in + r13 + PLAN_PARAM_OFFSET * 8]
    mov rcx, [adamw_plan_in + r13 + PLAN_PARAMETER_COUNT * 8]
    shl rcx, 2
    cmp rax, ADAMW_KIND_WTE
    jne .head_scan_lmh
    mov [head_wte_base], rbx
    mov [head_wte_bytes], rcx
    jmp .head_scan_next
.head_scan_lmh:
    cmp rax, ADAMW_KIND_LM_HEAD
    jne .head_scan_next
    mov [head_lmh_base], rbx
    mov [head_lmh_bytes], rcx
.head_scan_next:
    inc r12
    jmp .head_scan_loop
.head_scan_done:
%endif
    mov qword [resident_chunk], 0
.resident_init:
    mov rax, [resident_chunk]
    cmp rax, ADAMW_CHUNK_ROWS
    jge .resident_init_done
    call resident_extract
%ifdef FUSE_KLOOP
    cmp qword [training_adamw_ptr], 0
    jne .resident_restore
%endif
%ifdef TOKEN_EMBEDDINGS
    ; The runtime manifest selects a full parameter image with the SAME file
    ; offsets as the AdamW plan. Use actual WTE/head/scalars/VE initial values
    ; for every chunk; fixture parameter_fd values are not native model state.
    cmp byte [ve_active], 1
    jne fail
    mov rdi, [ve_table_fd]
    test rdi, rdi
    js fail
%else
    mov rdi, [parameter_fd]
%endif
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [d_state]
    add rdi, [current_packed_param_offset]
    lea rsi, [h_param]
%ifdef FUSE_KLOOP_REAL_HEAD
%ifndef TOKEN_EMBEDDINGS
    ; #2b: for a head chunk (param offset inside the wte or lm_head block), seed from
    ; the REAL init lm_head_seed_in[param_offset - block_base] instead of the fixture.
    mov rax, [current_param_offset]
    ; wte block?
    mov r10, [head_wte_base]
    cmp r10, -1
    je .rh_try_lmh
    cmp rax, r10
    jb .rh_try_lmh
    mov r11, r10
    add r11, [head_wte_bytes]
    cmp rax, r11
    jae .rh_try_lmh
    sub rax, r10
    lea rsi, [lm_head_seed_in]
    add rsi, rax
    jmp .rh_src_ready
.rh_try_lmh:
    mov rax, [current_param_offset]
    mov r10, [head_lmh_base]
    cmp r10, -1
    je .rh_src_ready
    cmp rax, r10
    jb .rh_src_ready
    mov r11, r10
    add r11, [head_lmh_bytes]
    cmp rax, r11
    jae .rh_src_ready
    sub rax, r10
    lea rsi, [lm_head_seed_in]
    add rsi, rax
.rh_src_ready:
%endif
%endif
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_first_offset]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_second_offset]
    lea rsi, [seed_zero_in]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    jmp .resident_init_next
%ifdef FUSE_KLOOP
.resident_restore:
    mov rdi, [d_state]
    add rdi, [current_packed_param_offset]
    mov rsi, [training_adamw_ptr]
    add rsi, [current_param_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_first_offset]
    mov rsi, [training_adamw_ptr]
    add rsi, [current_first_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
    mov rdi, [d_state]
    add rdi, [current_packed_second_offset]
    mov rsi, [training_adamw_ptr]
    add rsi, [current_second_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
%endif
.resident_init_next:
    inc qword [resident_chunk]
    jmp .resident_init
.resident_init_done:
%ifdef FUSE_PROFILE
    mov dil, 'I'                        ; resident state init (step 1 only)
    call kloop_prof_mark
%endif

    ; ---- K optimizer steps; the state stays resident across steps ----
%ifdef FUSE_KLOOP
    ; K-loop: one step per outer iteration, indexed by the shared outer counter.
    mov rax, [kloop_step]
    add rax, [training_update_offset]
    mov [resident_step], rax
%else
    mov qword [resident_step], 1
%endif
.resident_step_loop:
    mov rax, [resident_step]
%ifndef FUSE_KLOOP
    cmp rax, ADAMW_RESIDENT_STEPS
    jg .resident_steps_done
%endif
    mov qword [fail_code], 42
%ifdef FUSE_KLOOP
    mov rax, [resident_step]
    dec rax
    imul rax, SCHEDULE_STEP_BYTES
    lea rsi, [training_schedule + rax]
    lea rdi, [optimizer_schedule_in]
    mov ecx, SCHEDULE_STEP_BYTES / 8
    rep movsq
%else
    mov rdi, [schedule_fd]
    lea rsi, [optimizer_schedule_in]
    mov rdx, SCHEDULE_STEP_BYTES
    mov rcx, [resident_step]
    dec rcx
    imul rcx, SCHEDULE_STEP_BYTES
    call sys_pread
    cmp rax, SCHEDULE_STEP_BYTES
    jne fail
%endif
    mov qword [resident_chunk], 0
.resident_chunk_loop:
    mov rax, [resident_chunk]
    cmp rax, ADAMW_CHUNK_ROWS
    jge .resident_chunk_done
    call resident_extract
    mov qword [fail_code], 43
%ifdef FUSE_ADAMW
    ; The assembled gradient is immutable throughout the update. Bind the
    ; chunk's resident slice directly without staging a duplicate device copy.
    mov rax, [d_adamw_grad]
    add rax, [current_grad_offset]
    mov [d_resident_grad], rax
%ifdef FUSE_PROFILE
%ifdef FUSE_KLOOP
    ; DIAGNOSTIC: chunk 0's gradient as the update sees it, and the first
    ; moment already resident in d_state at this step's entry.
    cmp qword [resident_chunk], 0
    jne .dbg_upd_skip
    lea rdi, [dbg_grad_probe]
    mov rsi, [d_state]
    add rsi, [current_packed_first_offset]
    mov rdx, 4
    call cuda_memcpy_dtoh
    lea rdi, [dbg_m_label]
    mov rsi, dbg_m_label_len
    call sys_print
    mov edi, dword [dbg_grad_probe]
    call print_uint
    lea rdi, [dbg_grad_probe]
    mov rsi, [d_resident_grad]
    mov rdx, 4
    call cuda_memcpy_dtoh
    lea rdi, [dbg_upd_label]
    mov rsi, dbg_upd_label_len
    call sys_print
    mov edi, dword [dbg_grad_probe]
    call print_uint
.dbg_upd_skip:
%endif
%endif
%else
    mov rdi, [gradient_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_grad_offset]
    call sys_pread
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [d_ptrs + 8]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_htod
%endif
    ; adamw_update in place on the resident slices
    mov rax, [d_state]
    add rax, [current_packed_param_offset]
    mov [slice_ptrs + 0], rax
    lea rax, [slice_ptrs + 0]
    mov [kernel_args + 0], rax
%ifdef FUSE_ADAMW
    lea rax, [d_resident_grad]
%else
    lea rax, [d_ptrs + 8]
%endif
    mov [kernel_args + 8], rax
    mov rax, [d_state]
    add rax, [current_packed_first_offset]
    mov [slice_ptrs + 8], rax
    lea rax, [slice_ptrs + 8]
    mov [kernel_args + 16], rax
    mov rax, [d_state]
    add rax, [current_packed_second_offset]
    mov [slice_ptrs + 16], rax
    lea rax, [slice_ptrs + 16]
    mov [kernel_args + 24], rax
    mov rax, [current_sample_count]
    PUSH_ARG 32, rax
    mov r14, [current_group]
    imul r14, SCHEDULE_GROUP_BYTES
    mov eax, [optimizer_schedule_in + r14 + 0 * 4]
    PUSH_ARG 40, rax
    mov eax, [optimizer_schedule_in + r14 + 1 * 4]
    PUSH_ARG 48, rax
    mov eax, [optimizer_schedule_in + r14 + 2 * 4]
    PUSH_ARG 56, rax
    mov eax, [optimizer_schedule_in + r14 + 3 * 4]
    PUSH_ARG 64, rax
    mov eax, [optimizer_schedule_in + r14 + 4 * 4]
    PUSH_ARG 72, rax
    mov eax, [optimizer_schedule_in + r14 + 5 * 4]
    PUSH_ARG 80, rax
    mov eax, [optimizer_schedule_in + r14 + 6 * 4]
    PUSH_ARG 88, rax
    mov rdi, [f_adamw]
    mov rsi, [current_sample_count]
    add rsi, 255
    shr rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 64
%ifndef FUSE_ADAMW
    call cuda_ctx_synchronize
%endif
    inc qword [resident_chunk]
    jmp .resident_chunk_loop
.resident_chunk_done:
%ifdef FUSE_PROFILE
    mov dil, 'U'                        ; the actual adamw_update chunks
    call kloop_prof_mark
%endif
%ifdef FUSE_KLOOP
    ; K-loop: push this step's updated seed-kind params (lm_head/head, resid & x0
    ; lambdas) from d_state into the runtime's seed buffers so the next forward
    ; trains on them. d_state is still resident here (freed only on the final step).
    mov qword [kloop_seed_row], 0
%ifndef FUSE_KLOOP_PUBLISH_FIXTURE_HEAD
%ifndef FUSE_KLOOP_REAL_HEAD    ; #2b: REAL_HEAD publishes the (now real-seeded) head
    ; The bounded kloop AdamW loads a 0.75 FIXTURE for the seed-kind params
    ; (wte kind 0 / lm_head kind 1), NOT the real weights (d24_adamw_parameter_source
    ; is 0.75 everywhere vs the real -0.01.. init). Publishing them overwrites the
    ; forward's real-init head with 0.75 -> garbage logits -> 166 nats/token and a
    ; diverged kloop. Skip by default: the forward keeps its real-init head
    ; (lm_head_seed_in) and the matrices (Muon, real d_frontier_source params) train
    ; normally -> the loss descends. Define FUSE_KLOOP_PUBLISH_FIXTURE_HEAD only once
    ; the AdamW carries REAL head params + real head gradients.
    jmp .kloop_seed_done
%endif
%endif
.kloop_seed_loop:
    mov r13, [kloop_seed_row]      ; reload each iter — the dtoh call clobbers r13/r14
    cmp r13, ADAMW_ROWS
    jge .kloop_seed_done
    mov r14, r13
    imul r14, ADAMW_ROW_BYTES
    mov rax, [adamw_plan_in + r14 + PLAN_KIND * 8]
    cmp rax, ADAMW_KIND_WTE
    je .kloop_seed_wte
    cmp rax, ADAMW_KIND_LM_HEAD
    je .kloop_seed_lm_head
    cmp rax, ADAMW_KIND_RESID_LAMBDAS
    je .kloop_seed_resid
    cmp rax, ADAMW_KIND_X0_LAMBDAS
    je .kloop_seed_x0
    jmp .kloop_seed_next
.kloop_seed_wte:
    mov rax, [adamw_plan_in + r14 + PLAN_PARAM_OFFSET * 8]
    ADAMW_PACK_OFF
    add rax, [d_state]
    mov [adamw_kloop_d_wte], rax
    mov rdi, [kloop_wte_seed_ptr]
    jmp .kloop_seed_head_policy
.kloop_seed_lm_head:
    mov rax, [adamw_plan_in + r14 + PLAN_PARAM_OFFSET * 8]
    ADAMW_PACK_OFF
    add rax, [d_state]
    mov [adamw_kloop_d_lm_head], rax
    lea rdi, [lm_head_seed_in]
.kloop_seed_head_policy:
    ; The optimized runtime consumes resident WTE/head slices between steps.
    ; Keep final host publication and all diagnostic/nonresident behavior.
    cmp qword [kloop_resident_seed_mode], 0
    je .kloop_seed_copy
    cmp qword [kloop_step], FUSE_KLOOP_STEPS
    jl .kloop_seed_next
    jmp .kloop_seed_copy
.kloop_seed_resid:
    lea rdi, [resid_lambda_seed_in]
    jmp .kloop_seed_copy
.kloop_seed_x0:
    lea rdi, [x0_lambda_seed_in]
.kloop_seed_copy:
    ; publish this kind's updated param to the runtime seed. d_state is PACKED, so
    ; translate the plan (checkpoint) offset to the packed device offset first (the
    ; param is contiguous in packed space, so one dtoh of the whole count is correct).
    mov rax, [adamw_plan_in + r14 + PLAN_PARAM_OFFSET * 8]
    ADAMW_PACK_OFF
    mov rsi, [d_state]
    add rsi, rax
    mov rdx, [adamw_plan_in + r14 + PLAN_PARAMETER_COUNT * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
.kloop_seed_next:
    inc qword [kloop_seed_row]
    jmp .kloop_seed_loop
.kloop_seed_done:
    ; one step done. Final step falls through to writeback + free; earlier steps
    ; keep d_state + d_adamw_grad resident and jmp to the shared finalize (which
    ; frees the per-call scratch and chains to the Muon phase).
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jge .resident_steps_done
    ; release the 2.8GB assembled gradient before chaining to Muon: it is dead until
    ; the next step's source loop rebuilds it, and holding it across Muon's ~10.5GB
    ; resident-state allocation is what pushes this run over the device ceiling.
    mov rdi, [d_adamw_grad]
    call cuda_mem_free
    mov qword [d_adamw_grad], 0
    jmp .rows_done
%else
    inc qword [resident_step]
    jmp .resident_step_loop
%endif
.resident_steps_done:

    ; ---- writeback: resident state -> checkpoint + output files (once) ----
    mov qword [fail_code], 44
    mov qword [resident_chunk], 0
.resident_writeback:
    mov rax, [resident_chunk]
    cmp rax, ADAMW_CHUNK_ROWS
    jge .resident_writeback_done
    call resident_extract
    lea rdi, [h_param]
    mov rsi, [d_state]
    add rsi, [current_packed_param_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [param_out_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_output_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_param]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_param_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    lea rdi, [h_grad]
    mov rsi, [d_state]
    add rsi, [current_packed_first_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [first_out_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_output_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_first_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    lea rdi, [h_grad]
    mov rsi, [d_state]
    add rsi, [current_packed_second_offset]
    mov rdx, [current_sample_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [second_out_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_output_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov rdi, [checkpoint_fd]
    lea rsi, [h_grad]
    mov rdx, [current_sample_bytes]
    mov rcx, [current_second_offset]
    call sys_pwrite
    cmp rax, [current_sample_bytes]
    jne fail
    mov r15, [resident_chunk]
    imul r15, ADAMW_CHUNK_ROW_BYTES
    mov r14, [resident_chunk]
    imul r14, SUMMARY_ROW_BYTES
    mov rax, [resident_chunk]
    mov [h_summary + r14 + 0], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_ADAMW_ORDINAL * 8]
    mov [h_summary + r14 + 8], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_TOPOLOGY_ROW * 8]
    mov [h_summary + r14 + 16], rax
    mov rax, [current_group]
    mov [h_summary + r14 + 24], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_OFFSET * 8]
    mov [h_summary + r14 + 32], rax
    mov rax, [current_sample_count]
    mov [h_summary + r14 + 40], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_OUTPUT_OFFSET * 8]
    mov [h_summary + r14 + 48], rax
    inc qword [resident_chunk]
    jmp .resident_writeback
.resident_writeback_done:
%ifndef FUSE_KLOOP
    mov rdi, [schedule_fd]
    call sys_close
%endif
    mov rdi, [d_state]
    call cuda_mem_free
%ifdef FUSE_ADAMW
    cmp qword [d_adamw_grad], 0
    je .adamw_grad_already_freed
    mov rdi, [d_adamw_grad]
    call cuda_mem_free
    mov qword [d_adamw_grad], 0
.adamw_grad_already_freed:
%endif
    jmp .rows_done

; Extract the current chunk's offsets/count/group into the current_* bss slots
; (bss survives the cuda launch/copy calls, which clobber caller registers).
resident_extract:
    mov r15, [resident_chunk]
    imul r15, ADAMW_CHUNK_ROW_BYTES
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_VALUE_COUNT * 8]
    cmp rax, SAMPLE_VALUES
    jg fail
    mov [current_sample_count], rax
    shl rax, 2
    mov [current_sample_bytes], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_PARAM_OFFSET * 8]
    mov [current_param_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_GRAD_OFFSET * 8]
    mov [current_grad_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_FIRST_OFFSET * 8]
    mov [current_first_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_SECOND_OFFSET * 8]
    mov [current_second_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_OUTPUT_OFFSET * 8]
    shl rax, 2
    mov [current_output_offset], rax
    mov rax, [adamw_chunk_plan_in + r15 + CHUNK_GROUP * 8]
    cmp rax, SCHEDULE_GROUPS
    jae fail
    mov [current_group], rax
    ; packed device offsets for d_state indexing (file offsets stay on current_*_offset)
    mov rax, [current_param_offset]
    ADAMW_PACK_OFF
    mov [current_packed_param_offset], rax
    mov rax, [current_first_offset]
    ADAMW_PACK_OFF
    mov [current_packed_first_offset], rax
    mov rax, [current_second_offset]
    ADAMW_PACK_OFF
    mov [current_packed_second_offset], rax
    ret
%endif

fail:
    mov rdi, [fail_code]
    call sys_exit

%ifdef FUSE_ADAMW_CHAIN
%ifdef FUSE_KLOOP
global adamw_packed_parameter_offset
; Input/output rax: checkpoint-file offset -> resident d_state offset. Keeping
; this translation here prevents runtime VE gathers from drifting from packing.
adamw_packed_parameter_offset:
    ADAMW_PACK_OFF
    ret
%endif
; copy_fresh_grad(src=rdi, dst=rsi, bytes=rdx): in-process copy of a grad-mean buffer from the
; runtime's host memory over our incbin'd .data buffer. Replaces the disk round-trip that
; reload_fresh_grad did (the runtime writes the file, we read it straight back). Same bytes,
; no I/O. rep movsb: ~500MB at memory bandwidth (~0.05s) vs seconds of file I/O.
copy_fresh_grad:
    push rdi
    push rsi
    push rcx
    mov rcx, rdx
    xchg rdi, rsi                  ; rep movsb wants dst=rdi, src=rsi
    cld
    rep movsb
    pop rcx
    pop rsi
    pop rdi
    ret
; Reload a fresh grad-mean file over its incbin'd .data buffer (rdi=path, rsi=buf,
; rdx=byte size) so the fused AdamW trains on the runtime's per-step gradients.
; Host-only (sys_pread into .data); a short read or open failure jumps to fail.
; (Superseded by copy_fresh_grad in the fused path; kept for non-fused/debug use.)
reload_fresh_grad:
    push r12
    push r13
    push r14
    push r15
    mov r13, rsi
    mov r14, rdx
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r15, rax
    xor r12, r12
.rl_loop:
    cmp r12, r14
    jae .rl_done
    mov rdi, r15
    mov rsi, r13
    add rsi, r12
    mov rdx, r14
    sub rdx, r12
    mov rcx, r12
    call sys_pread
    test rax, rax
    jle fail
    add r12, rax
    jmp .rl_loop
.rl_done:
    mov rdi, r15
    call sys_close
    pop r15
    pop r14
    pop r13
    pop r12
    ret
%endif
