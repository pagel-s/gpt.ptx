%include "sys.inc"
%include "cuda.inc"
%include "token_shards.inc"
%include "finite.inc"
%include "token_embedding_scatter.inc"

extern sys_exit
extern cuda_report_launches
extern cuda_report_syncs
extern cuda_cache_enable
extern cuda_graph_walk_begin
extern cuda_graph_walk_end
extern cuda_graph_region_destroy
extern sys_open
extern sys_read
extern sys_pread
extern sys_pwrite
extern sys_write
extern sys_close
extern sys_lseek
extern sys_ftruncate
extern sys_mmap
extern sys_munmap
extern sys_print
extern print_uint

; Benchmark prefix is a build-time model selection (-DBENCHMARK_PREFIX=...);
; schedule/seed input paths are derived from it instead of rewriting this source.
%ifndef BENCHMARK_PREFIX
%define BENCHMARK_PREFIX nanochat_d24_speedrun
%endif
%defstr BENCHMARK_PREFIX_STR BENCHMARK_PREFIX
%macro SCHED_INCBIN 2
%strcat SCHED_INCBIN_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, %2
    %1: incbin SCHED_INCBIN_PATH
%endmacro

; Sparse score/dP tiles are safe only when their next consumer is the masked
; F32 register softmax. General, BF16, diagnostic and block-diagonal paths keep
; their complete output buffers. The full matrix indexing is unchanged.
%macro SELECT_WINDOW_SCORE_TILES 1
%ifdef FUSE_RACE
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0)
%ifndef D24_BF16_ACT
%ifndef D24_BLOCK_DIAG
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8], 128
    jbe %%done
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8], 2048
    ja %%done
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_THREAD_COUNT * 8], 32
    jne %%done
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    add rax, 63
    shr rax, 5
    cmp rsi, rax
    cmova rsi, rax
    mov rdi, [cu_func_%1]
%%done:
%endif
%endif
%endif
%endif
%endmacro

; The register products use the same 16x64 grid, with 64 threads. Their
; coalesced staging requires complete reduction chunks and head-dimension tiles.
; Keep the generic and BF16 entries for all other shapes and representations.
%macro ATTENTION_REGISTER_PRODUCT_DISPATCH 0
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8]
    cmp rax, 128
    jb %%done
    test rax, 31
    jnz %%done
    test qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8], 63
    jnz %%done
    cmp rdi, [cu_func_attention_value_tiled]
    je %%value
    cmp rdi, [cu_func_attention_backward_colreduce_tiled]
    jne %%done
    mov rdi, [cu_func_attention_colreduce_register]
%ifdef D24_BATCHED_TRAINING
%if (D24_BATCH_SIZE <= 4) && ((D24_BATCH_SIZE * D24_HEAD_COUNT) <= 16)
    ; Long full-window columns amortize the doubled shared-memory footprint.
    cmp rax, 2048
    jne %%selected
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8], 64
    jne %%selected
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8], 2047
    jb %%selected
    mov rdi, [cu_func_attention_colreduce_pipeline]
%endif
%endif
    jmp %%selected
%%value:
    mov rdi, [cu_func_attention_value_register]
%ifdef D24_BATCHED_TRAINING
%if (D24_BATCH_SIZE <= 8) && ((D24_BATCH_SIZE * D24_HEAD_COUNT) <= 32)
    ; Keep short windows and high-CTA batches on the smaller shared buffers.
    cmp rax, 2048
    ja %%selected
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8], 64
    jne %%selected
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8], 127
    jb %%selected
    mov rdi, [cu_func_attention_value_pipeline]
%endif
%endif
%%selected:
    mov r8, 64
%%done:
%endmacro

; Runtime manifest: frontier suffix state is selected at runtime from
; {prefix}_runtime_manifest.bin (written by build/manifest)
; instead of rebuilding with rewritten incbin paths. Layout:
;   8 bytes magic "D24RTMF1", 8 bytes entry count,
;   then 256-byte NUL-padded path entries (empty entry = keep incbin default):
;   0 frontier parameter stream (i64, exact incbin size, loaded over incbin)
;   1 frontier parameter source (f32, opened by path at runtime)
;   2 carried WTE seed            3 carried LM-head seed   (mmapped)
;   4 carried resid-lambda seed   5 carried x0-lambda seed (loaded over incbin)
;   6 layer3 value-stream seed (loaded over incbin)
;   7 value-embedding table (AdamW checkpoint parameter image; when present
;     the runtime gathers each window token's table row per layer instead of
;     consuming carried bounded seed slices)
;   8 value-embedding lookup plan (i64 rows of layer_idx, table float offset,
;     vocab rows, row dim, stream values; written from the AdamW plan)
;   9+i per-layer carried value-stream seed for layer i (legacy fallback)
%define MANIFEST_ENTRY_BYTES 256
%define MANIFEST_FIXED_ENTRIES 9
%define VE_LOOKUP_FIELDS 5
%define VE_LOOKUP_ROW_BYTES (VE_LOOKUP_FIELDS * 8)
%define VE_LOOKUP_LAYER_IDX 0
%define VE_LOOKUP_TABLE_FLOAT_OFFSET 1
%define VE_LOOKUP_VOCAB_ROWS 2
%define VE_LOOKUP_ROW_DIM 3
%define VE_LOOKUP_STREAM_VALUES 4
%define MANIFEST_ENTRIES (MANIFEST_FIXED_ENTRIES + D24_LAYER_COUNT)
%define MANIFEST_HEADER_BYTES 16
%define MANIFEST_BYTES (MANIFEST_HEADER_BYTES + MANIFEST_ENTRIES * MANIFEST_ENTRY_BYTES)
%define MANIFEST_ENTRY(n) (manifest_buf + MANIFEST_HEADER_BYTES + (n) * MANIFEST_ENTRY_BYTES)

; Dataloader manifest: when {prefix}_dataloader_manifest.bin exists (written by
; build/manifest), the runtime owns train dataloading: it
; reads every token/target directly from persistent binary shards at cursor +
; microbatch offset, and commits the advanced cursor after successful training.
; The fused loop advances only in memory until BOTH final optimizer checkpoints
; have been written and closed. No shard IDs are folded/modulo-mapped.
; Without the manifest the legacy corpus-file fixture path is used.
; Manifest: "D24DLMF2", vocab_size, window_size, stride, init_cursor,
; shard_count (all qwords), then 16 x 256-byte NUL-padded shard paths.
; Cursor file layout: magic "D24DLCUR", cursor_next, cursor_used, window_len,
; stream_len (all qwords).
%define DL_MAX_SHARDS 16
%define DL_MANIFEST_HEADER_QWORDS 6
%define DL_MANIFEST_SHARD_PATH_OFFSET (DL_MANIFEST_HEADER_QWORDS * 8)
%define DL_MANIFEST_BYTES (DL_MANIFEST_HEADER_QWORDS * 8 + DL_MAX_SHARDS * 256)
%define DL_CURSOR_BYTES (5 * 8)
%define DL_WINDOW_MAX 65536

; Generation manifest: when {prefix}_generation_manifest.bin exists (written by
; build/manifest), the runtime owns the autoregressive
; loop: after the LM head logits it selects the next token by greedy argmax,
; slides the bounded prompt window, and replays microbatch -> embedding ->
; frontier forward -> LM head inside this one process until max_new_tokens are
; generated. Token IDs land in {prefix}_generated_tokens_i64.bin and each
; step's final-row logits in {prefix}_generation_logits_f32.bin.
; ponytail: each step replays the bounded-window forward (the KV sidecar
; rebuilds and decodes the per-layer caches every pass); incremental
; single-token decode becomes worthwhile once a long-context profile exists.
; Manifest layout: magic "D24GENM2", max_new_tokens, argmax_vocab, top_k,
; temperature_f32_bits, rng_seed, flags (all qwords; flags bit0 = stochastic
; sampling). flags=0 selects greedy argmax; flags=1 samples from the top_k
; logits at the given temperature using xorshift64* seeded with rng_seed.
%define GEN_MANIFEST_BYTES (8 * 8)
%define GEN_TOP_K_MAX 64
%define GEN_MAX_TOKENS 4096
%define GEN_TOKENS_HEADER_BYTES 16

; KV-cache decode generation: resident per-layer weights are laid out as one
; device block, [Wq Wk Wv Wo | Wfc | Wproj | gate] per layer; K/V caches are
; token-major [context, heads, head_dim] like kv_cache_append expects
%define DEC_SQ_BYTES (D24_HIDDEN_DIM * D24_HIDDEN_DIM * 4)
%define DEC_STAGE4_OFF (4 * DEC_SQ_BYTES)
%define DEC_STAGE5_OFF (8 * DEC_SQ_BYTES)
%define DEC_STAGE6_OFF (12 * DEC_SQ_BYTES)
%define DEC_LAYER_WEIGHT_STRIDE (12 * DEC_SQ_BYTES + 4096)
%define DEC_KV_LAYER_BYTES (D24_BOUNDED_TOKEN_ROWS * D24_HIDDEN_DIM * 4)
%define DEC_ROW_BYTES (D24_HIDDEN_DIM * 4)
%define DEC_ROWS_INPUT_BATCH (23 * DEC_ROW_BYTES)
%define DEC_INPUT_BYTES ((2 + D24_LAYER_COUNT) * DEC_ROW_BYTES)
%define DEC_ROWS_X0 DEC_ROWS_INPUT_BATCH
%define DEC_ROWS_CUR (DEC_ROWS_INPUT_BATCH + DEC_ROW_BYTES)
%define DEC_ROWS_LN1 (2 * DEC_ROW_BYTES)
%define DEC_ROWS_Q (3 * DEC_ROW_BYTES)
%define DEC_ROWS_K (4 * DEC_ROW_BYTES)
%define DEC_ROWS_V (5 * DEC_ROW_BYTES)
%define DEC_ROWS_ATTN (6 * DEC_ROW_BYTES)
%define DEC_ROWS_PROJ (7 * DEC_ROW_BYTES)
%define DEC_ROWS_RES1 (8 * DEC_ROW_BYTES)
%define DEC_ROWS_LN2 (9 * DEC_ROW_BYTES)
%define DEC_ROWS_MLP (10 * DEC_ROW_BYTES)
%define DEC_ROWS_RES2 (11 * DEC_ROW_BYTES)
%define DEC_ROWS_VE (12 * DEC_ROW_BYTES)
%define DEC_ROWS_FC (13 * DEC_ROW_BYTES)
%define DEC_ROWS_ACT (17 * DEC_ROW_BYTES)
%define DEC_ROWS_ABF16 (21 * DEC_ROW_BYTES)
%define DEC_ROWS_VE_BATCH (DEC_ROWS_INPUT_BATCH + 2 * DEC_ROW_BYTES)
%define DEC_ROWS_TOTAL (DEC_ROWS_INPUT_BATCH + DEC_INPUT_BYTES)
%define DEC_DIM_MM_BLOCKS ((D24_HIDDEN_DIM + 15) / 16)
%define DEC_MLP_MM_BLOCKS ((4 * D24_HIDDEN_DIM + 15) / 16)
%define DEC_VOCAB_MM_BLOCKS ((LM_HEAD_BOUND_VOCAB + 15) / 16)
%define DEC_ROW_THREAD_BLOCKS ((D24_HIDDEN_DIM + 255) / 256)

; Carried lambda seeds come from optimizer checkpoints, so the baked-in
; probe bit patterns no longer apply; the manifest loader sets these flags.
%macro CHECK_LAMBDA_SEED_PROBES 1
    mov rax, [%1 + INTERLAYER_SCALAR_INDEX * 8]
    cmp byte [resid_lambda_carried], 0
    jne %%x0
    mov ebx, [resid_lambda_seed_in + rax * 4]
    cmp ebx, [%1 + INTERLAYER_RESID_SCALAR_F32_BITS * 8]
    jne fail
%%x0:
    cmp byte [x0_lambda_carried], 0
    jne %%done
    mov ebx, [x0_lambda_seed_in + rax * 4]
    cmp ebx, [%1 + INTERLAYER_X0_SCALAR_F32_BITS * 8]
    jne fail
%%done:
%endmacro

%define RUNTIME_POLICY_FIELDS 8
%define RUNTIME_POLICY_ROWS 4
%define RUNTIME_POLICY_ROW_BYTES (RUNTIME_POLICY_FIELDS * 8)
%ifndef TOPOLOGY_ROWS
%define TOPOLOGY_ROWS 175
%endif
%define CHECKPOINT_INDEX_FIELDS 11
%define CHECKPOINT_INDEX_ROWS (TOPOLOGY_ROWS * 3)
%define CHECKPOINT_INDEX_ROW_BYTES (CHECKPOINT_INDEX_FIELDS * 8)
%define CHECKPOINT_INDEX_BYTES (CHECKPOINT_INDEX_ROWS * CHECKPOINT_INDEX_ROW_BYTES)
%define DEVICE_SLOT_INDEX_FIELDS 5
%define PERSISTENT_PTR_SLOTS (TOPOLOGY_ROWS * DEVICE_SLOT_INDEX_FIELDS)
%ifndef ACTIVATION_WORKSPACE_PLAN_ROWS
%define ACTIVATION_WORKSPACE_PLAN_ROWS 67
%endif
%define TOTAL_PTR_SLOTS (PERSISTENT_PTR_SLOTS + ACTIVATION_WORKSPACE_PLAN_ROWS)

%define ALLOCATION_PLAN_FIELDS 14
%define ALLOCATION_PLAN_ROWS PERSISTENT_PTR_SLOTS
%define ALLOCATION_PLAN_ROW_BYTES (ALLOCATION_PLAN_FIELDS * 8)
%define ALLOCATION_PLAN_BYTES (ALLOCATION_PLAN_ROWS * ALLOCATION_PLAN_ROW_BYTES)
%define ALLOC_DEVICE_SLOT 4
%define ALLOC_COUNT 7
%define ALLOC_BYTE_COUNT 8
%define ALLOC_BUFFER_KIND_ID 1
%define ALLOC_TOPOLOGY_ROW 2
%define BUFFER_KIND_PARAM 0

%define CP_STATE_ID 1
%define CP_TOPOLOGY_ROW 2
%define CP_PARAM_OFFSET 3
%define CP_CHECKPOINT_OFFSET 4
%define CP_COUNT 5

%define ACTIVATION_WORKSPACE_PLAN_FIELDS 10
%define ACTIVATION_WORKSPACE_PLAN_ROW_BYTES (ACTIVATION_WORKSPACE_PLAN_FIELDS * 8)
%define ACTIVATION_WORKSPACE_PLAN_BYTES (ACTIVATION_WORKSPACE_PLAN_ROWS * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES)
%define ACT_BUFFER_KIND_ID 0
%define ACT_SCOPE_KIND_ID 1
%define ACT_LAYER_IDX 2
%define ACT_WORKSPACE_SLOT 3
%define ACT_ELEMENT_COUNT 4
%define ACT_BYTE_COUNT 5
%define ACT_DTYPE_ID 6
%define ACT_DIM0 7
%define ACT_DIM1 8
%define ACT_DIM2 9
%define ACT_TOKENS_ROW 0
%define ACT_TARGETS_ROW 1
%define ACT_SAVED_HIDDEN_KIND 4
%define ACT_LN1_KIND 6
%define ACT_Q_KIND 8
%define ACT_K_KIND 9
%define ACT_V_KIND 10
%define ACT_PROBS_KIND 13
%define ACT_ATTN_KIND 15
%define ACT_ATTN_PROJ_KIND 16
%define ACT_RES1_KIND 17
%define ACT_LN2_KIND 18
%define ACT_FC_KIND 19
%define ACT_MLP_ACT_KIND 20
%define ACT_MLP_OUT_KIND 21
%define ACT_RES2_KIND 22
%define ACT_SAVED_SCOPE 1
%define DTYPE_F32 0

%define LAYER_PARAM_INDEX_FIELDS 21
%ifndef LAYER_PARAM_INDEX_ROWS
%define LAYER_PARAM_INDEX_ROWS 24
%endif
%define LAYER_PARAM_INDEX_ROW_BYTES (LAYER_PARAM_INDEX_FIELDS * 8)
%define LAYER_PARAM_INDEX_BYTES (LAYER_PARAM_INDEX_ROWS * LAYER_PARAM_INDEX_ROW_BYTES)
%define LAYER_LAYER_IDX 0
%define LAYER_ATTENTION_WINDOW 1
%define LAYER_HAS_VALUE_EMBED 2
%define LAYER_Q_ROW 3
%define LAYER_K_ROW 4
%define LAYER_V_ROW 5
%define LAYER_PROJ_ROW 6
%define LAYER_VE_GATE_TOPOLOGY_ROW 7
%define LAYER_Q_SLOT 11
%define LAYER_K_SLOT 12
%define LAYER_V_SLOT 13
%define LAYER_PROJ_SLOT 14
%define LAYER_VALUE_EMBED_TOPOLOGY_ROW 10
%define LAYER_VE_GATE_SLOT 15
%define LAYER_MLP_FC_ROW 8
%define LAYER_MLP_FC_SLOT 16
%define LAYER_MLP_PROJ_ROW 9
%define LAYER_MLP_PROJ_SLOT 17
%define LAYER_VALUE_EMBED_SLOT 18

%define PARAMETER_PROBE_FIELDS 15
%define PARAMETER_PROBE_BYTES (PARAMETER_PROBE_FIELDS * 8)
%define PARAMETER_STAGE_PLAN_FIELDS 15
%ifndef PARAMETER_STAGE_PLAN_ROWS
%define PARAMETER_STAGE_PLAN_ROWS 17
%endif
%define PARAMETER_STAGE_PLAN_ROW_BYTES (PARAMETER_STAGE_PLAN_FIELDS * 8)
%define PARAMETER_STAGE_PLAN_BYTES (PARAMETER_STAGE_PLAN_ROWS * PARAMETER_STAGE_PLAN_ROW_BYTES)
%define PARAM_PROBE_TOPOLOGY_ROW 0
%define PARAM_PROBE_PARAM_ALLOCATION_ROW 1
%define PARAM_PROBE_SCRATCH_ALLOCATION_ROW 2
%define PARAM_PROBE_PARAM_SLOT 3
%define PARAM_PROBE_SCRATCH_SLOT 4
%define PARAM_PROBE_CHECKPOINT_ROW 5
%define PARAM_PROBE_CHECKPOINT_OFFSET 6
%define PARAM_PROBE_PARAM_OFFSET 7
%define PARAM_PROBE_COUNT 8
%define PARAM_PROBE_BYTE_COUNT 9
%define PARAM_PROBE_KIND_ID 10
%define PARAM_PROBE_DIM0 12
%define PARAM_PROBE_DIM1 13
%define PARAM_PROBE_VALUES 14

%define FRONTIER_PARAMETER_STREAM_FIELDS 11
%ifndef FRONTIER_PARAMETER_STREAM_ROWS
%define FRONTIER_PARAMETER_STREAM_ROWS 156
%endif
%define FRONTIER_PARAMETER_STREAM_ROW_BYTES (FRONTIER_PARAMETER_STREAM_FIELDS * 8)
%define FRONTIER_STREAM_VERSION 0
%define FRONTIER_STREAM_ORDINAL 1
%define FRONTIER_STREAM_LAYER_IDX 2
%define FRONTIER_STREAM_STAGE_ID 3
%define FRONTIER_STREAM_TOPOLOGY_ROW 4
%define FRONTIER_STREAM_LOGICAL_SLOT 5
%define FRONTIER_STREAM_PHYSICAL_ID 6
%define FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET 7
%define FRONTIER_STREAM_SOURCE_BYTE_OFFSET 8
%define FRONTIER_STREAM_PROBE_VALUES 9
%define FRONTIER_STREAM_PROBE_BYTE_COUNT 10
%define FRONTIER_STREAM_MAX_BYTES 37748736

%define BACKWARD_PLAN_FIELDS 49
%define BACKWARD_PLAN_ROW_BYTES (BACKWARD_PLAN_FIELDS * 8)
%define BACKWARD_PLAN_VERSION 0
%define BACKWARD_PLAN_REVERSE_ORDINAL 1
%define BACKWARD_PLAN_LAYER_IDX 2
%define BACKWARD_PLAN_FORWARD_ORDINAL 3
%define BACKWARD_PLAN_Q_SCRATCH_SLOT 20
%define BACKWARD_PLAN_K_SCRATCH_SLOT 21
%define BACKWARD_PLAN_V_SCRATCH_SLOT 22
%define BACKWARD_PLAN_PROJ_SCRATCH_SLOT 23
%define BACKWARD_PLAN_VE_GATE_SCRATCH_SLOT 24
%define BACKWARD_PLAN_MLP_FC_SCRATCH_SLOT 25
%define BACKWARD_PLAN_MLP_PROJ_SCRATCH_SLOT 26

%define LAYER_PROBE_FIELDS 19
%define LAYER_PROBE_BYTES (LAYER_PROBE_FIELDS * 8)
%define LAYER_PROBE_LAYER_IDX 0
%define LAYER_PROBE_LAYER_PARAM_ROW 1
%define LAYER_PROBE_ATTENTION_WINDOW 2
%define LAYER_PROBE_TOPOLOGY_ROW 3
%define LAYER_PROBE_PARAM_SLOT 4
%define LAYER_PROBE_ACTIVATION_ROW 5
%define LAYER_PROBE_ACTIVATION_SLOT 6
%define LAYER_PROBE_SCRATCH_SLOT 7
%define LAYER_PROBE_CHECKPOINT_OFFSET 8
%define LAYER_PROBE_COUNT 9
%define LAYER_PROBE_BYTE_COUNT 10
%define LAYER_PROBE_KIND_ID 11
%define LAYER_PROBE_HEAD_COUNT 12
%define LAYER_PROBE_GATE_CHANNELS 13
%define LAYER_PROBE_HEAD_DIM 14
%define LAYER_PROBE_VALUES 15
%define LAYER_PROBE_THREAD_COUNT 16
%define LAYER_PROBE_GRID_BLOCKS 17
%define LAYER_PROBE_STAGE_PLAN_ROW 18

%define VALUE_STREAM_FIELDS 92
%define VALUE_STREAM_BYTES (VALUE_STREAM_FIELDS * 8)
%define VALUE_STREAM_LAYER_IDX 0
%define VALUE_STREAM_LAYER_PARAM_ROW 1
%define VALUE_STREAM_TOPOLOGY_ROW 2
%define VALUE_STREAM_PARAM_SLOT 3
%define VALUE_STREAM_CHECKPOINT_OFFSET 4
%define VALUE_STREAM_PARAM_OFFSET 5
%define VALUE_STREAM_VOCAB_ROW 6
%define VALUE_STREAM_MODEL_DIM 7
%define VALUE_STREAM_SOURCE_VALUES 8
%define VALUE_STREAM_SOURCE_BYTE_COUNT 9
%define VALUE_STREAM_VALUES 10
%define VALUE_STREAM_BYTE_COUNT 11
%define VALUE_STREAM_WORKSPACE_ROW 12
%define VALUE_STREAM_SLOT 13
%define VALUE_STREAM_TILE_SLOT 14
%define VALUE_STREAM_OUTPUT_SLOT 15
%define VALUE_STREAM_THREAD_COUNT 16
%define VALUE_STREAM_GRID_BLOCKS 17
%define VALUE_STREAM_SOURCE_RESIDENT 18
%define VALUE_STREAM_ACCUM_ACTIVATION_ROW 19
%define VALUE_STREAM_ACCUM_ACTIVATION_SLOT 20
%define VALUE_STREAM_ACCUM_TOKEN_ROW 21
%define VALUE_STREAM_ACCUM_VALUES 22
%define VALUE_STREAM_ACCUM_BYTE_COUNT 23
%define VALUE_STREAM_ACCUM_VERIFY_SLOT 24
%define VALUE_STREAM_ACCUM_THREAD_COUNT 25
%define VALUE_STREAM_ACCUM_GRID_BLOCKS 26
%define VALUE_STREAM_ACCUM_TOKEN_ROWS 27
%define VALUE_STREAM_ACCUM_ROW_STRIDE 28
%define VALUE_STREAM_RESIDUAL_ATTENTION_ROW 29
%define VALUE_STREAM_RESIDUAL_ATTENTION_SLOT 30
%define VALUE_STREAM_RESIDUAL_OUTPUT_ROW 31
%define VALUE_STREAM_RESIDUAL_OUTPUT_SLOT 32
%define VALUE_STREAM_RESIDUAL_VERIFY_SLOT 33
%define VALUE_STREAM_RESIDUAL_VALUES 34
%define VALUE_STREAM_RESIDUAL_BYTE_COUNT 35
%define VALUE_STREAM_RESIDUAL_THREAD_COUNT 36
%define VALUE_STREAM_RESIDUAL_GRID_BLOCKS 37
%define VALUE_STREAM_RESIDUAL_TOKEN_ROWS 38
%define VALUE_STREAM_RESIDUAL_ROW_STRIDE 39
%define VALUE_STREAM_RMS_INPUT_ROW 40
%define VALUE_STREAM_RMS_INPUT_SLOT 41
%define VALUE_STREAM_RMS_OUTPUT_ROW 42
%define VALUE_STREAM_RMS_OUTPUT_SLOT 43
%define VALUE_STREAM_RMS_VALUES 44
%define VALUE_STREAM_RMS_BYTE_COUNT 45
%define VALUE_STREAM_RMS_THREAD_COUNT 46
%define VALUE_STREAM_RMS_GRID_BLOCKS 47
%define VALUE_STREAM_RMS_TOKEN_ROWS 48
%define VALUE_STREAM_RMS_ROW_STRIDE 49
%define VALUE_STREAM_RMS_EPSILON_F32_BITS 50
%define VALUE_STREAM_MLP_FC_TOPOLOGY_ROW 51
%define VALUE_STREAM_MLP_FC_PARAM_SLOT 52
%define VALUE_STREAM_MLP_FC_CHECKPOINT_OFFSET 53
%define VALUE_STREAM_MLP_FC_PARAM_OFFSET 54
%define VALUE_STREAM_MLP_FC_WEIGHT_VALUES 55
%define VALUE_STREAM_MLP_FC_WEIGHT_BYTE_COUNT 56
%define VALUE_STREAM_MLP_INPUT_ROW 57
%define VALUE_STREAM_MLP_INPUT_SLOT 58
%define VALUE_STREAM_MLP_FC_OUTPUT_ROW 59
%define VALUE_STREAM_MLP_FC_OUTPUT_SLOT 60
%define VALUE_STREAM_MLP_ACTIVATION_OUTPUT_ROW 61
%define VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT 62
%define VALUE_STREAM_MLP_TOKEN_ROWS 63
%define VALUE_STREAM_MLP_INPUT_DIM 64
%define VALUE_STREAM_MLP_OUTPUT_DIM 65
%define VALUE_STREAM_MLP_MATMUL_THREAD_X 66
%define VALUE_STREAM_MLP_MATMUL_GRID_X 67
%define VALUE_STREAM_MLP_ACTIVATION_THREAD_COUNT 68
%define VALUE_STREAM_MLP_ACTIVATION_GRID_BLOCKS 69
%define VALUE_STREAM_MLP_PROJ_TOPOLOGY_ROW 70
%define VALUE_STREAM_MLP_PROJ_PARAM_SLOT 71
%define VALUE_STREAM_MLP_PROJ_CHECKPOINT_OFFSET 72
%define VALUE_STREAM_MLP_PROJ_PARAM_OFFSET 73
%define VALUE_STREAM_MLP_PROJ_WEIGHT_VALUES 74
%define VALUE_STREAM_MLP_PROJ_WEIGHT_BYTE_COUNT 75
%define VALUE_STREAM_MLP_PROJ_INPUT_ROW 76
%define VALUE_STREAM_MLP_PROJ_INPUT_SLOT 77
%define VALUE_STREAM_MLP_PROJ_OUTPUT_ROW 78
%define VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT 79
%define VALUE_STREAM_MLP_RESIDUAL_INPUT_ROW 80
%define VALUE_STREAM_MLP_RESIDUAL_INPUT_SLOT 81
%define VALUE_STREAM_MLP_RES2_OUTPUT_ROW 82
%define VALUE_STREAM_MLP_RES2_OUTPUT_SLOT 83
%define VALUE_STREAM_MLP_PROJ_TOKEN_ROWS 84
%define VALUE_STREAM_MLP_PROJ_INPUT_DIM 85
%define VALUE_STREAM_MLP_PROJ_OUTPUT_DIM 86
%define VALUE_STREAM_MLP_PROJ_MATMUL_THREAD_X 87
%define VALUE_STREAM_MLP_PROJ_MATMUL_GRID_X 88
%define VALUE_STREAM_MLP_RESIDUAL_THREAD_COUNT 89
%define VALUE_STREAM_MLP_RESIDUAL_GRID_BLOCKS 90
%define VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES 91

%define INTERLAYER_FIELDS 30
%define INTERLAYER_SOURCE_LAYER_IDX 0
%define INTERLAYER_NEXT_LAYER_IDX 1
%define INTERLAYER_RESID_TOPOLOGY_ROW 2
%define INTERLAYER_RESID_PARAM_SLOT 3
%define INTERLAYER_RESID_CHECKPOINT_OFFSET 4
%define INTERLAYER_RESID_PARAM_OFFSET 5
%define INTERLAYER_X0_TOPOLOGY_ROW 6
%define INTERLAYER_X0_PARAM_SLOT 7
%define INTERLAYER_X0_CHECKPOINT_OFFSET 8
%define INTERLAYER_X0_PARAM_OFFSET 9
%define INTERLAYER_SCALAR_INDEX 10
%define INTERLAYER_RESID_SCALAR_F32_BITS 11
%define INTERLAYER_X0_SCALAR_F32_BITS 12
%define INTERLAYER_CURRENT_INPUT_ROW 13
%define INTERLAYER_CURRENT_INPUT_SLOT 14
%define INTERLAYER_X0_INPUT_ROW 15
%define INTERLAYER_X0_INPUT_SLOT 16
%define INTERLAYER_BLEND_OUTPUT_ROW 17
%define INTERLAYER_BLEND_OUTPUT_SLOT 18
%define INTERLAYER_NORM_OUTPUT_ROW 19
%define INTERLAYER_NORM_OUTPUT_SLOT 20
%define INTERLAYER_TOKEN_ROWS 21
%define INTERLAYER_ROW_STRIDE 22
%define INTERLAYER_VALUES 23
%define INTERLAYER_BYTE_COUNT 24
%define INTERLAYER_BLEND_THREAD_COUNT 25
%define INTERLAYER_BLEND_GRID_BLOCKS 26
%define INTERLAYER_NORM_THREAD_COUNT 27
%define INTERLAYER_NORM_GRID_BLOCKS 28
%define INTERLAYER_NORM_EPSILON_F32_BITS 29

%define ATTENTION_PROJECTION_FIELDS 32
%define ATTN_LAYER_IDX 0
%define ATTN_LAYER_PARAM_ROW 1
%define ATTN_INPUT_ROW 2
%define ATTN_INPUT_SLOT 3
%define ATTN_TOKEN_ROWS 4
%define ATTN_INPUT_DIM 5
%define ATTN_OUTPUT_DIM 6
%define ATTN_WEIGHT_VALUES 7
%define ATTN_WEIGHT_BYTE_COUNT 8
%define ATTN_MATMUL_THREAD_X 9
%define ATTN_MATMUL_GRID_X 10
%define ATTN_OUTPUT_VALUES 11
%define ATTN_HEAD_COUNT 12
%define ATTN_HEAD_DIM 13
%define ATTN_Q_TOPOLOGY_ROW 14
%define ATTN_Q_PARAM_SLOT 15
%define ATTN_Q_CHECKPOINT_OFFSET 16
%define ATTN_Q_PARAM_OFFSET 17
%define ATTN_Q_OUTPUT_ROW 18
%define ATTN_Q_OUTPUT_SLOT 19
%define ATTN_K_TOPOLOGY_ROW 20
%define ATTN_K_PARAM_SLOT 21
%define ATTN_K_CHECKPOINT_OFFSET 22
%define ATTN_K_PARAM_OFFSET 23
%define ATTN_K_OUTPUT_ROW 24
%define ATTN_K_OUTPUT_SLOT 25
%define ATTN_V_TOPOLOGY_ROW 26
%define ATTN_V_PARAM_SLOT 27
%define ATTN_V_CHECKPOINT_OFFSET 28
%define ATTN_V_PARAM_OFFSET 29
%define ATTN_V_OUTPUT_ROW 30
%define ATTN_V_OUTPUT_SLOT 31

%define VALUE_RESIDUAL_FIELDS 29
%define VR_LAYER_IDX 0
%define VR_LAYER_PARAM_ROW 1
%define VR_GATE_TOPOLOGY_ROW 2
%define VR_GATE_PARAM_SLOT 3
%define VR_GATE_CHECKPOINT_OFFSET 4
%define VR_GATE_PARAM_OFFSET 5
%define VR_GATE_WEIGHT_VALUES 6
%define VR_GATE_WEIGHT_BYTE_COUNT 7
%define VR_VALUE_EMBED_TOPOLOGY_ROW 8
%define VR_VALUE_EMBED_PARAM_SLOT 9
%define VR_VALUE_EMBED_CHECKPOINT_OFFSET 10
%define VR_VALUE_EMBED_PARAM_OFFSET 11
%define VR_VALUE_EMBED_SOURCE_VALUES 12
%define VR_VALUE_EMBED_SOURCE_BYTE_COUNT 13
%define VR_INPUT_ROW 14
%define VR_INPUT_SLOT 15
%define VR_V_OUTPUT_ROW 16
%define VR_V_OUTPUT_SLOT 17
%define VR_STREAM_WORKSPACE_ROW 18
%define VR_STREAM_WORKSPACE_SLOT 19
%define VR_TOKEN_ROWS 20
%define VR_HEAD_COUNT 21
%define VR_HEAD_DIM 22
%define VR_GATE_CHANNELS 23
%define VR_STREAM_VALUES 24
%define VR_STREAM_BYTE_COUNT 25
%define VR_THREAD_COUNT 26
%define VR_GRID_BLOCKS 27
%define VR_GATE_SCALE_F32_BITS 28

%define ROTARY_QK_FIELDS 18
%define ROTARY_LAYER_IDX 0
%define ROTARY_TOKEN_ROWS 1
%define ROTARY_HEAD_COUNT 2
%define ROTARY_HEAD_DIM 3
%define ROTARY_DIM 4
%define ROTARY_POSITION_COUNT 5
%define ROTARY_THETA_F32_BITS 6
%define ROTARY_Q_OUTPUT_ROW 7
%define ROTARY_Q_OUTPUT_SLOT 8
%define ROTARY_K_OUTPUT_ROW 9
%define ROTARY_K_OUTPUT_SLOT 10
%define ROTARY_TRIG_VALUES 11
%define ROTARY_TRIG_BYTE_COUNT 12
%define ROTARY_THREAD_COUNT 13
%define ROTARY_GRID_BLOCKS 14
%define ROTARY_EPSILON_F32_BITS 15
%define ROTARY_SCALE_F32_BITS 16
%define ROTARY_OUTPUT_VALUES 17

%define ATTENTION_SCORE_FIELDS 21
%define SCORE_LAYER_IDX 0
%define SCORE_LAYER_PARAM_ROW 1
%define SCORE_ATTENTION_WINDOW 2
%define SCORE_TOKEN_ROWS 3
%define SCORE_HEAD_COUNT 4
%define SCORE_HEAD_DIM 5
%define SCORE_Q_OUTPUT_ROW 6
%define SCORE_Q_OUTPUT_SLOT 7
%define SCORE_K_OUTPUT_ROW 8
%define SCORE_K_OUTPUT_SLOT 9
%define SCORE_WORKSPACE_ROW 10
%define SCORE_WORKSPACE_SLOT 11
%define SCORE_WORKSPACE_VALUES 12
%define SCORE_WORKSPACE_BYTE_COUNT 13
%define SCORE_PROBE_VALUES 14
%define SCORE_PROBE_BYTE_COUNT 15
%define SCORE_SCALE_F32_BITS 16
%define SCORE_MASKED_F32_BITS 17
%define SCORE_THREAD_COUNT 18
%define SCORE_GRID_BLOCKS 19
%define SCORE_CAUSAL 20

%define ATTENTION_VALUE_FIELDS 28
%define VALUE_LAYER_IDX 0
%define VALUE_TOKEN_ROWS 1
%define VALUE_HEAD_COUNT 2
%define VALUE_HEAD_DIM 3
%define VALUE_SCORE_PROBE_VALUES 4
%define VALUE_SCORE_PROBE_BYTE_COUNT 5
%define VALUE_PROBS_WORKSPACE_ROW 6
%define VALUE_PROBS_WORKSPACE_SLOT 7
%define VALUE_PROBS_WORKSPACE_VALUES 8
%define VALUE_PROBS_WORKSPACE_BYTE_COUNT 9
%define VALUE_PROBS_PROBE_VALUES 10
%define VALUE_PROBS_PROBE_BYTE_COUNT 11
%define VALUE_V_OUTPUT_ROW 12
%define VALUE_V_OUTPUT_SLOT 13
%define VALUE_ATTN_OUTPUT_ROW 14
%define VALUE_ATTN_OUTPUT_SLOT 15
%define VALUE_ATTN_WORKSPACE_VALUES 16
%define VALUE_ATTN_WORKSPACE_BYTE_COUNT 17
%define VALUE_OUTPUT_VALUES 18
%define VALUE_OUTPUT_BYTE_COUNT 19
%define VALUE_SOFTMAX_ROWS 20
%define VALUE_SOFTMAX_COLS 21
%define VALUE_SOFTMAX_THREAD_COUNT 22
%define VALUE_SOFTMAX_GRID_BLOCKS 23
%define VALUE_AGGREGATE_THREAD_COUNT 24
%define VALUE_AGGREGATE_GRID_BLOCKS 25
%define VALUE_MASKED_PROBABILITY_F32_BITS 26
%define VALUE_ROW_SUM_F32_BITS 27

%define ATTENTION_OUTPUT_FIELDS 24
%define OUTPUT_LAYER_IDX 0
%define OUTPUT_LAYER_PARAM_ROW 1
%define OUTPUT_PROJ_TOPOLOGY_ROW 2
%define OUTPUT_PROJ_PARAM_SLOT 3
%define OUTPUT_PROJ_CHECKPOINT_OFFSET 4
%define OUTPUT_PROJ_PARAM_OFFSET 5
%define OUTPUT_WEIGHT_VALUES 6
%define OUTPUT_WEIGHT_BYTE_COUNT 7
%define OUTPUT_INPUT_ROW 8
%define OUTPUT_INPUT_SLOT 9
%define OUTPUT_PROJECTION_ROW 10
%define OUTPUT_PROJECTION_SLOT 11
%define OUTPUT_RESIDUAL_INPUT_ROW 12
%define OUTPUT_RESIDUAL_INPUT_SLOT 13
%define OUTPUT_RES1_ROW 14
%define OUTPUT_RES1_SLOT 15
%define OUTPUT_TOKEN_ROWS 16
%define OUTPUT_INPUT_DIM 17
%define OUTPUT_DIM 18
%define OUTPUT_MATMUL_THREAD_X 19
%define OUTPUT_MATMUL_GRID_X 20
%define OUTPUT_RESIDUAL_THREAD_COUNT 21
%define OUTPUT_RESIDUAL_GRID_BLOCKS 22
%define OUTPUT_VALUES 23

%define BLOCK_MLP_FIELDS 44
%define BLOCK_LAYER_IDX 0
%define BLOCK_LAYER_PARAM_ROW 1
%define BLOCK_RES1_INPUT_ROW 2
%define BLOCK_RES1_INPUT_SLOT 3
%define BLOCK_LN2_OUTPUT_ROW 4
%define BLOCK_LN2_OUTPUT_SLOT 5
%define BLOCK_TOKEN_ROWS 6
%define BLOCK_MODEL_DIM 7
%define BLOCK_MODEL_VALUES 8
%define BLOCK_MODEL_BYTE_COUNT 9
%define BLOCK_NORM_EPSILON_F32_BITS 10
%define BLOCK_NORM_THREAD_COUNT 11
%define BLOCK_NORM_GRID_BLOCKS 12
%define BLOCK_FC_TOPOLOGY_ROW 13
%define BLOCK_FC_PARAM_SLOT 14
%define BLOCK_FC_CHECKPOINT_OFFSET 15
%define BLOCK_FC_PARAM_OFFSET 16
%define BLOCK_FC_WEIGHT_VALUES 17
%define BLOCK_FC_WEIGHT_BYTE_COUNT 18
%define BLOCK_FC_OUTPUT_ROW 19
%define BLOCK_FC_OUTPUT_SLOT 20
%define BLOCK_ACTIVATION_OUTPUT_ROW 21
%define BLOCK_ACTIVATION_OUTPUT_SLOT 22
%define BLOCK_MLP_DIM 23
%define BLOCK_MLP_VALUES 24
%define BLOCK_MLP_BYTE_COUNT 25
%define BLOCK_FC_MATMUL_THREAD_X 26
%define BLOCK_FC_MATMUL_GRID_X 27
%define BLOCK_ACTIVATION_THREAD_COUNT 28
%define BLOCK_ACTIVATION_GRID_BLOCKS 29
%define BLOCK_PROJ_TOPOLOGY_ROW 30
%define BLOCK_PROJ_PARAM_SLOT 31
%define BLOCK_PROJ_CHECKPOINT_OFFSET 32
%define BLOCK_PROJ_PARAM_OFFSET 33
%define BLOCK_PROJ_WEIGHT_VALUES 34
%define BLOCK_PROJ_WEIGHT_BYTE_COUNT 35
%define BLOCK_PROJ_OUTPUT_ROW 36
%define BLOCK_PROJ_OUTPUT_SLOT 37
%define BLOCK_RES2_OUTPUT_ROW 38
%define BLOCK_RES2_OUTPUT_SLOT 39
%define BLOCK_PROJ_MATMUL_THREAD_X 40
%define BLOCK_PROJ_MATMUL_GRID_X 41
%define BLOCK_RESIDUAL_THREAD_COUNT 42
%define BLOCK_RESIDUAL_GRID_BLOCKS 43

%define LAYER_FORWARD_PLAN_FIELDS 131
%define LAYER_FORWARD_PLAN_ROWS 2
%ifndef ALL_LAYER_FORWARD_PLAN_ROWS
%define ALL_LAYER_FORWARD_PLAN_ROWS 24
%endif
%define LAYER_FORWARD_PLAN_ROW_BYTES (LAYER_FORWARD_PLAN_FIELDS * 8)
%define FORWARD_PLAN_VERSION 0
%define FORWARD_PLAN_ORDINAL 1
%define FORWARD_PLAN_LAYER_IDX 2
%define FORWARD_PLAN_SOURCE_LAYER_IDX 3
%define FORWARD_PLAN_ATTENTION_WINDOW 4
%define FORWARD_PLAN_HAS_VALUE_EMBED 5
%define FORWARD_PLAN_SAVED_HIDDEN_ROW 6
%define FORWARD_PLAN_SAVED_HIDDEN_SLOT 7
%define FORWARD_PLAN_LN1_ROW 8
%define FORWARD_PLAN_LN1_SLOT 9
%define FORWARD_PLAN_Q_TOPOLOGY_ROW 10
%define FORWARD_PLAN_Q_PARAM_SLOT 11
%define FORWARD_PLAN_K_TOPOLOGY_ROW 12
%define FORWARD_PLAN_K_PARAM_SLOT 13
%define FORWARD_PLAN_V_TOPOLOGY_ROW 14
%define FORWARD_PLAN_V_PARAM_SLOT 15
%define FORWARD_PLAN_PROJ_TOPOLOGY_ROW 16
%define FORWARD_PLAN_PROJ_PARAM_SLOT 17
%define FORWARD_PLAN_VE_GATE_TOPOLOGY_ROW 18
%define FORWARD_PLAN_VE_GATE_PARAM_SLOT 19
%define FORWARD_PLAN_VALUE_EMBED_TOPOLOGY_ROW 20
%define FORWARD_PLAN_VALUE_EMBED_PARAM_SLOT 21
%define FORWARD_PLAN_MLP_FC_TOPOLOGY_ROW 22
%define FORWARD_PLAN_MLP_FC_PARAM_SLOT 23
%define FORWARD_PLAN_MLP_PROJ_TOPOLOGY_ROW 24
%define FORWARD_PLAN_MLP_PROJ_PARAM_SLOT 25
%define FORWARD_PLAN_RES2_ROW 26
%define FORWARD_PLAN_RES2_SLOT 27
%define FORWARD_PLAN_TOKEN_ROWS 28
%define FORWARD_PLAN_ROW_STRIDE 29
%define FORWARD_PLAN_NORM_EPSILON_F32_BITS 30
%define FORWARD_PLAN_NORM_THREAD_COUNT 31
%define FORWARD_PLAN_NORM_GRID_BLOCKS 32
%define FORWARD_PLAN_Q_OUTPUT_ROW 33
%define FORWARD_PLAN_Q_OUTPUT_SLOT 34
%define FORWARD_PLAN_K_OUTPUT_ROW 35
%define FORWARD_PLAN_K_OUTPUT_SLOT 36
%define FORWARD_PLAN_V_OUTPUT_ROW 37
%define FORWARD_PLAN_V_OUTPUT_SLOT 38
%define FORWARD_PLAN_PROJECTION_THREAD_X 39
%define FORWARD_PLAN_PROJECTION_GRID_X 40
%define FORWARD_PLAN_VALUE_STREAM_ROW 41
%define FORWARD_PLAN_VALUE_STREAM_SLOT 42
%define FORWARD_PLAN_HEAD_COUNT 43
%define FORWARD_PLAN_HEAD_DIM 44
%define FORWARD_PLAN_VALUE_GATE_CHANNELS 45
%define FORWARD_PLAN_VALUE_THREAD_COUNT 46
%define FORWARD_PLAN_VALUE_GRID_BLOCKS 47
%define FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS 48
%define FORWARD_PLAN_ROTARY_HEAD_COUNT 49
%define FORWARD_PLAN_ROTARY_HEAD_DIM 50
%define FORWARD_PLAN_ROTARY_DIM 51
%define FORWARD_PLAN_ROTARY_POSITION_COUNT 52
%define FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT 53
%define FORWARD_PLAN_ROTARY_THREAD_COUNT 54
%define FORWARD_PLAN_ROTARY_GRID_BLOCKS 55
%define FORWARD_PLAN_ROTARY_EPSILON_F32_BITS 56
%define FORWARD_PLAN_ROTARY_SCALE_F32_BITS 57
%define FORWARD_PLAN_SCORE_WORKSPACE_ROW 58
%define FORWARD_PLAN_SCORE_WORKSPACE_SLOT 59
%define FORWARD_PLAN_SCORE_PROBE_VALUES 60
%define FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT 61
%define FORWARD_PLAN_SCORE_SCALE_F32_BITS 62
%define FORWARD_PLAN_SCORE_MASKED_F32_BITS 63
%define FORWARD_PLAN_SCORE_THREAD_COUNT 64
%define FORWARD_PLAN_SCORE_GRID_BLOCKS 65
%define FORWARD_PLAN_SCORE_CAUSAL 66
%define FORWARD_PLAN_PROBS_WORKSPACE_ROW 67
%define FORWARD_PLAN_PROBS_WORKSPACE_SLOT 68
%define FORWARD_PLAN_PROBS_PROBE_VALUES 69
%define FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT 70
%define FORWARD_PLAN_ATTN_OUTPUT_ROW 71
%define FORWARD_PLAN_ATTN_OUTPUT_SLOT 72
%define FORWARD_PLAN_ATTN_OUTPUT_VALUES 73
%define FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT 74
%define FORWARD_PLAN_SOFTMAX_ROWS 75
%define FORWARD_PLAN_SOFTMAX_COLS 76
%define FORWARD_PLAN_SOFTMAX_THREAD_COUNT 77
%define FORWARD_PLAN_SOFTMAX_GRID_BLOCKS 78
%define FORWARD_PLAN_AGGREGATE_THREAD_COUNT 79
%define FORWARD_PLAN_AGGREGATE_GRID_BLOCKS 80
%define FORWARD_PLAN_ATTN_PROJECTION_ROW 81
%define FORWARD_PLAN_ATTN_PROJECTION_SLOT 82
%define FORWARD_PLAN_RES1_ROW 83
%define FORWARD_PLAN_RES1_SLOT 84
%define FORWARD_PLAN_ATTN_OUTPUT_WEIGHT_BYTE_COUNT 85
%define FORWARD_PLAN_ATTN_OUTPUT_MATMUL_THREAD_X 86
%define FORWARD_PLAN_ATTN_OUTPUT_MATMUL_GRID_X 87
%define FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT 88
%define FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS 89
%define FORWARD_PLAN_LN2_ROW 90
%define FORWARD_PLAN_LN2_SLOT 91
%define FORWARD_PLAN_MLP_DIM 92
%define FORWARD_PLAN_MLP_VALUES 93
%define FORWARD_PLAN_MLP_BYTE_COUNT 94
%define FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS 95
%define FORWARD_PLAN_MLP_NORM_THREAD_COUNT 96
%define FORWARD_PLAN_MLP_NORM_GRID_BLOCKS 97
%define FORWARD_PLAN_MLP_FC_WEIGHT_BYTE_COUNT 98
%define FORWARD_PLAN_MLP_FC_OUTPUT_ROW 99
%define FORWARD_PLAN_MLP_FC_OUTPUT_SLOT 100
%define FORWARD_PLAN_MLP_ACTIVATION_ROW 101
%define FORWARD_PLAN_MLP_ACTIVATION_SLOT 102
%define FORWARD_PLAN_MLP_FC_MATMUL_THREAD_X 103
%define FORWARD_PLAN_MLP_FC_MATMUL_GRID_X 104
%define FORWARD_PLAN_MLP_ACTIVATION_THREAD_COUNT 105
%define FORWARD_PLAN_MLP_ACTIVATION_GRID_BLOCKS 106
%define FORWARD_PLAN_MLP_PROJ_WEIGHT_BYTE_COUNT 107
%define FORWARD_PLAN_MLP_PROJ_OUTPUT_ROW 108
%define FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT 109
%define FORWARD_PLAN_MLP_PROJ_MATMUL_THREAD_X 110
%define FORWARD_PLAN_MLP_PROJ_MATMUL_GRID_X 111
%define FORWARD_PLAN_MLP_RESIDUAL_THREAD_COUNT 112
%define FORWARD_PLAN_MLP_RESIDUAL_GRID_BLOCKS 113
%define FORWARD_PLAN_HAS_SUCCESSOR 114
%define FORWARD_PLAN_SUCCESSOR_LAYER_IDX 115
%define FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT 116
%define FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT 117
%define FORWARD_PLAN_TRANSITION_SCALAR_INDEX 118
%define FORWARD_PLAN_TRANSITION_X0_INPUT_ROW 119
%define FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT 120
%define FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_ROW 121
%define FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT 122
%define FORWARD_PLAN_SUCCESSOR_LN1_ROW 123
%define FORWARD_PLAN_SUCCESSOR_LN1_SLOT 124
%define FORWARD_PLAN_TRANSITION_BLEND_THREAD_COUNT 125
%define FORWARD_PLAN_TRANSITION_BLEND_GRID_BLOCKS 126
%define FORWARD_PLAN_TRANSITION_NORM_THREAD_COUNT 127
%define FORWARD_PLAN_TRANSITION_NORM_GRID_BLOCKS 128
%define FORWARD_PLAN_TRANSITION_NORM_EPSILON_F32_BITS 129
%define FORWARD_PLAN_STAGE_MASK 130

%define FORWARD_RESIDENCY_FIELDS 29
%ifndef FORWARD_RESIDENCY_ROWS
%define FORWARD_RESIDENCY_ROWS 24
%endif
%define FORWARD_RESIDENCY_ROW_BYTES (FORWARD_RESIDENCY_FIELDS * 8)
%define FRONTIER_VERSION 0
%define FRONTIER_ORDINAL 1
%define FRONTIER_LAYER_IDX 2
%define FRONTIER_HIDDEN_PARITY 3
%define FRONTIER_Q_LOGICAL_SLOT 4
%define FRONTIER_K_LOGICAL_SLOT 5
%define FRONTIER_V_LOGICAL_SLOT 6
%define FRONTIER_OUTPUT_LOGICAL_SLOT 7
%define FRONTIER_MLP_FC_LOGICAL_SLOT 8
%define FRONTIER_MLP_PROJ_LOGICAL_SLOT 9
%define FRONTIER_VE_GATE_LOGICAL_SLOT 10
%define FRONTIER_Q_PHYSICAL_ID 11
%define FRONTIER_K_PHYSICAL_ID 12
%define FRONTIER_V_PHYSICAL_ID 13
%define FRONTIER_OUTPUT_PHYSICAL_ID 14
%define FRONTIER_MLP_FC_PHYSICAL_ID 15
%define FRONTIER_MLP_PROJ_PHYSICAL_ID 16
%define FRONTIER_VE_GATE_PHYSICAL_ID 17
%define FRONTIER_X0_HIDDEN_PHYSICAL_ID 18
%define FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID 19
%define FRONTIER_SUCCESSOR_HIDDEN_PHYSICAL_ID 20
%define FRONTIER_MODEL_MATRIX_BYTES 21
%define FRONTIER_MLP_MATRIX_BYTES 22
%define FRONTIER_VE_GATE_BYTES 23
%define FRONTIER_HIDDEN_BUFFER_BYTES 24
%define FRONTIER_ACTIVE_PARAMETER_BYTES 25
%define FRONTIER_PARAMETER_CAPACITY_BYTES 26
%define FRONTIER_HIDDEN_CAPACITY_BYTES 27
%define FRONTIER_CAPACITY_BYTES 28

%define MICRO_BATCH_FIELDS 12
%define MICRO_BATCH_ROW_BYTES (MICRO_BATCH_FIELDS * 8)
%ifndef MICRO_SMOKE_ROW
%define MICRO_SMOKE_ROW 31
%endif
%define MICRO_SPLIT_ID 0
%define MICRO_ORDINAL 1
%define MICRO_MICROSTEP 2
%define MICRO_RANK 3
%define MICRO_GLOBAL_TOKEN_OFFSET 4
%define MICRO_STREAM_TOKEN_OFFSET 5
%define MICRO_TARGET_TOKEN_OFFSET 6
%define MICRO_TOKEN_COUNT 7
%define MICRO_SEQUENCE_COUNT 9
%define MICRO_SEQ_LEN 10
%define MICRO_DEVICE_BATCH_SIZE 11
%ifndef MICRO_TOKEN_COUNT_VALUE
%define MICRO_TOKEN_COUNT_VALUE 32768
%endif
%define MICRO_SLICE_TOKENS (MICRO_TOKEN_COUNT_VALUE + 1)
%define MICRO_TOKEN_BYTES (MICRO_TOKEN_COUNT_VALUE * 4)
%define MICRO_SLICE_BYTES (MICRO_SLICE_TOKENS * 4)
%define MICRO_THREAD_COUNT 256
%define MICRO_GRID_BLOCKS ((MICRO_TOKEN_COUNT_VALUE + MICRO_THREAD_COUNT - 1) / MICRO_THREAD_COUNT)
%ifndef D24_LAYER_COUNT
%define D24_LAYER_COUNT 24
%endif
%ifndef D24_VALUE_EMBED_LAYERS
%define D24_VALUE_EMBED_LAYERS ((D24_LAYER_COUNT + 1) / 2)
%endif
%ifndef D24_BATCH_SIZE
%define D24_BATCH_SIZE 16
%endif
%ifndef D24_SEQ_LEN
%define D24_SEQ_LEN 2048
%endif
%ifndef D24_SHORT_WINDOW
%define D24_SHORT_WINDOW ((((D24_SEQ_LEN / 4) + 127) / 128) * 128)
%endif
%ifndef D24_HIDDEN_DIM
%define D24_HIDDEN_DIM 1536
%endif
%ifndef D24_FRONTIER_SEED_FROM_MICROBATCH
%define D24_FRONTIER_SEED_FROM_MICROBATCH 0
%endif
%ifndef D24_FORWARD_BF16
%define D24_FORWARD_BF16 0
%endif
%if D24_FORWARD_BF16
%if (D24_BOUNDED_TOKEN_ROWS % 16) != 0
%error "D24_FORWARD_BF16 requires token rows a multiple of 16 (wmma tile)"
%endif
%endif
; Tensor-core bf16 for the FRONTIER (streamed, tolerance-checked) Q/K/V forward
; projection. Gated on this flag AND forward_projection_frontier_mode at runtime,
; so base mode (bit-exact XOR gate) is never touched. Needs token rows and model
; dim multiples of 16 (wmma tile) -> seq768/seq1024 only.
%ifndef D24_FRONTIER_BF16
%define D24_FRONTIER_BF16 0
%endif
%if D24_FRONTIER_BF16
%if (D24_BOUNDED_TOKEN_ROWS % 16) != 0
%error "D24_FRONTIER_BF16 requires token rows a multiple of 16 (wmma tile)"
%endif
%if (D24_BOUNDED_TOKEN_ROWS % 64) != 0
%error "D24_FRONTIER_BF16 attention_value_mma requires token rows a multiple of 64 (kv contraction tile)"
%endif
%if (D24_HIDDEN_DIM % 16) != 0
%error "D24_FRONTIER_BF16 requires model dim a multiple of 16 (wmma tile)"
%endif
%endif
; ---- Phase 3 S1: in-runtime gradient reduction (env D24_INRUNTIME_REDUCE) ----
; When enabled, the runtime accumulates the reduced parameter gradient on-device
; across its microstep x rank passes, weighted by the SAME per-contribution
; scale/divisor as the standalone file reducer, and emits the reduced-grad file
; directly. It mirrors the reducer's exact f32 op sequence (scalar_mul then
; accum_add_div_f32) so the output is bit-identical. The reducer sums
; contributions in ordinal order 0..N-1; this runtime produces passes in
; order [smoke_row, 0, 1, ...] (the smoke row = highest ordinal is produced
; first), so the highest-ordinal (anchor) contribution is deferred into a second
; buffer and added LAST, restoring ordinal-order accumulation for bit-identity.
; Default 0 assembles NO new code -> the off binary is byte-identical to today's.
%ifndef D24_INRUNTIME_REDUCE
%define D24_INRUNTIME_REDUCE 0
%endif
; Data-parallel: D24_DP_WORLD>1 sums this rank's partial d_reduced across DP_WORLD
; processes (one per GPU) via a MAP_SHARED mmap + sense-reversing spin barrier, after
; the local reduce and before the optimizer handoff. Default 1 assembles NO new code
; (off binary byte-identical to single-GPU). DP requires D24_INRUNTIME_REDUCE=1.
%ifndef D24_DP_WORLD
%define D24_DP_WORLD 1
%endif
%ifndef D24_DP_RANK
%define D24_DP_RANK 0
%endif
; The AdamW-mean cross-rank all-reduce (divisor*world + dp_host_allreduce of the 4 feeds).
; ON by default in DP builds: verified on maddog GPU0+4 (Ada), all 4 mean feeds match the
; single-GPU golden (x0 1.4e-5, transition 2.8e-7, value_stream 9.0e-5, lm_head 2.9e-7). The
; earlier rank-1 SIGSEGV was DP_HOST_SLOT_BYTES < the 288MB value_stream feed (now sized to the
; max feed + in-runtime ftruncate). Set to 0 to disable (leaves embeddings/lm_head grads per-rank
; partial -- an INCORRECT DP mean, use only for isolating the frontier path).
%ifndef D24_DP_ADAMW_ALLREDUCE
%define D24_DP_ADAMW_ALLREDUCE 1
%endif
; DP_MARK: emit a debug phase-char to stderr when built with -DD24_DP_TRACE (else nothing).
%macro DP_MARK 1
%ifdef D24_DP_TRACE
    push rdi
    mov dil, %1
    call dp_trace
    pop rdi
%endif
%endmacro
%if D24_INRUNTIME_REDUCE
%ifdef FUSE_RACE
%define FUSE_RACE_DEVICE_LM_HEAD_ACCUM 1
%ifndef TOKEN_EMBEDDINGS
%define FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM 1
%endif
%define FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM 1
%endif
%endif
%ifdef FUSE_RACE
; RACE builds rely on default-stream ordering and synchronous copies/frees for
; required dependencies. Keep non-RACE diagnostics unchanged, but drop the
; per-launch context-wide barrier cost from the performance path.
%define cuda_ctx_synchronize cuda_ctx_synchronize_race_skip
%endif
; Phase 3 S3 Slice 3a-ii: the K-step resident training loop. FUSE_KLOOP_STEPS is
; the outer step count K (default 1 = one fused step = today's verified path).
%ifndef FUSE_KLOOP_STEPS
%define FUSE_KLOOP_STEPS 1
%endif
%if D24_INRUNTIME_REDUCE
%define REDUCE_CONTRIBUTION_FIELDS 8
%define REDUCE_CONTRIBUTION_ROW_BYTES (REDUCE_CONTRIBUTION_FIELDS * 8)
%define REDUCE_CONTRIBUTION_SCALE_BITS 6
%define REDUCE_CONTRIBUTION_DIVISOR 7
; Launch a 1D kernel over [reduce_value_count] elements (256-thread blocks),
; matching the file reducer's grid shape, then synchronize. kernel_args must be
; populated by the caller before invoking. Clobbers rax,rdi,rsi,rdx,rcx,r8,r9.
%macro REDUCE_LAUNCH_1D 1
    mov rdi, [%1]
    mov rsi, [reduce_value_count]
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
    call cuda_ctx_synchronize
%endmacro
; Accumulate one parameter-gradient slice into a resident reduced buffer, exactly
; mirroring the file reducer: d_reduce_scratch = grad * scale (scalar_mul), then
; dst[off..] += d_reduce_scratch / divisor (accum_add_div_f32). Caller sets
; reduce_grad_ptr (device grad ptr value), reduce_dst_base (reduced/anchor base
; devptr), reduce_dst_offset (byte offset), reduce_value_count, and the per-pass
; reduce_scale_bits / reduce_divisor. Clobbers many regs and kernel_args.
%macro REDUCE_ACCUMULATE_SLICE 0
    ; fused: dst[off..] += (grad * scale) / divisor in one pass (was scalar_mul->scratch
    ; then accum_add_div; byte-identical, half the launches + no scratch round-trip).
    mov rax, [reduce_dst_base]
    add rax, [reduce_dst_offset]
    mov [reduce_dst_ptr], rax
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 3 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 4 * 8], rax
    REDUCE_LAUNCH_1D cu_func_scale_accum
%endmacro
; microstep-0's deferred (highest-ordinal) contribution for one slice: compute
; scratch = grad*scale/divisor (same math the device anchor used), then dtoh it to
; the HOST anchor at reduce_dst_offset. No 2.72GB device anchor -> it never coexists
; with Muon's ~10.5GB resident state during the seq2048 K-loop (the OOM cause). The
; 156-row merge stages each row back through this same 36MB scratch. Caller sets
; reduce_grad_ptr, reduce_dst_offset, reduce_value_count, reduce_scale_bits, reduce_divisor.
%macro ANCHOR_STAGE_TO_HOST 0
    ; With one microstep there are no earlier contributions to order before
    ; the anchor. Accumulate directly into the zeroed final gradient, avoiding
    ; a full matrix-gradient round trip through host memory. Keep the deferred
    ; host path for multiple contributions, whose addition order is observable.
    cmp qword [train_microstep_count], 1
    jne %%defer_anchor
    mov rax, [d_reduced]
    mov [reduce_dst_base], rax
    REDUCE_ACCUMULATE_SLICE
    jmp %%done
%%defer_anchor:
    ; Small accumulated models retain the deferred contribution on device.
    ; It is still added last, with the same zero + scale/divide operation.
    mov rax, [d_reduced_anchor]
    test rax, rax
    jz %%host_anchor
    mov [reduce_dst_base], rax
    REDUCE_ACCUMULATE_SLICE
    jmp %%done
%%host_anchor:
    mov rdi, [d_reduce_scratch]
    xor rsi, rsi
    mov rdx, [reduce_value_count]
    shl rdx, 2
    call cuda_mem_set_d8
    lea rax, [d_reduce_scratch]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 3 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 4 * 8], rax
    REDUCE_LAUNCH_1D cu_func_scale_accum
    mov rdi, [h_reduced_anchor]
    add rdi, [reduce_dst_offset]
    mov rsi, [d_reduce_scratch]
    mov rdx, [reduce_value_count]
    shl rdx, 2
    call cuda_memcpy_dtoh
%%done:
%endmacro
%endif

; Shared bf16 scratch is sized for the LARGEST frontier GEMM operand: the MLP
; (fc/proj) use a 4x-expanded hidden dim, so weight <= 4*dim*dim and activation
; <= token_rows*4*dim. Q/K/V and attn-output use a subset of these buffers.
; (nanochat ReLU^2 MLP expansion factor is 4.)
%define FRONTIER_BF16_MLP_MULT 4
; The "weight" scratch also carries the backward's incoming gradient dC, whose
; largest shape is token_rows * mlp_dim. The old size (4*dim*dim) only covers
; that while dim >= token_rows -- true at seq512 (512 <= 1536), false at the full
; 2048 context, where f32_to_bf16 ran off the end of the buffer. Size it to
; whichever operand is bigger.
%define FRONTIER_BF16_WEIGHT_VALUES (FRONTIER_BF16_MLP_MULT * D24_HIDDEN_DIM * D24_HIDDEN_DIM)
%define FRONTIER_BF16_DC_VALUES (D24_BOUNDED_TOKEN_ROWS * FRONTIER_BF16_MLP_MULT * D24_HIDDEN_DIM)
%if FRONTIER_BF16_DC_VALUES > FRONTIER_BF16_WEIGHT_VALUES
%define FRONTIER_BF16_WEIGHT_BYTES (FRONTIER_BF16_DC_VALUES * 2)
%else
%define FRONTIER_BF16_WEIGHT_BYTES (FRONTIER_BF16_WEIGHT_VALUES * 2)
%endif
%define FRONTIER_BF16_ACT_BYTES (D24_BOUNDED_TOKEN_ROWS * FRONTIER_BF16_MLP_MULT * D24_HIDDEN_DIM * 2)
; Q/K for the bf16 scores kernel: token-major [rows, heads, head_dim], and
; heads * head_dim == D24_HIDDEN_DIM.
%define FRONTIER_BF16_QK_BYTES (D24_BOUNDED_TOKEN_ROWS * D24_HIDDEN_DIM * 2)
%define D24_POS_VALUES (D24_SEQ_LEN * D24_HIDDEN_DIM)
%define D24_POS_BYTES (D24_POS_VALUES * 4)
%define D24_EMBED_BLOCK_X 16
%define D24_EMBED_GRID_Y ((D24_HIDDEN_DIM + D24_EMBED_BLOCK_X - 1) / D24_EMBED_BLOCK_X)
%ifndef D24_BOUNDED_TOKEN_ROWS
%define D24_BOUNDED_TOKEN_ROWS 2
%endif
; Training matrices flatten [batch, sequence] into token rows. Attention keeps
; each sequence in its own compact [batch, head, sequence, sequence] slice.
; The bounded legacy fixtures may cover only a prefix of their full microbatch.
%if (D24_BATCH_SIZE > 1) && (D24_BOUNDED_TOKEN_ROWS = (D24_BATCH_SIZE * D24_SEQ_LEN))
%define D24_BATCHED_TRAINING 1
%if D24_FORWARD_BF16 || D24_FRONTIER_BF16
%error "Device batching requires F32 attention"
%endif
%ifdef D24_BF16_ACT
%error "Device batching requires F32 activations"
%endif
%ifdef D24_BLOCK_DIAG
%error "Device batching uses compact independent attention sequences"
%endif
%endif

; Kernel argument 3 is the sequence length for attention, while every GEMM
; continues to consume the complete flattened token-row count.
%macro BATCH_ATTENTION_ROWS 0
%ifdef D24_BATCHED_TRAINING
    lea rax, [attention_sequence_rows]
    mov [kernel_args + 3 * 8], rax
%endif
%endmacro

; Scalar diagnostics launch one independent sequence in each z plane.
%macro BATCH_SCALAR_ATTENTION_LAUNCH 1
%ifdef D24_BATCHED_TRAINING
    BATCH_ATTENTION_ROWS
%ifidni %1, score
    mov rsi, ((D24_HEAD_COUNT * D24_SEQ_LEN * D24_SEQ_LEN + 31) / 32)
%else
    mov rsi, ((D24_SEQ_LEN * D24_HIDDEN_DIM + 255) / 256)
%endif
    mov rcx, D24_BATCH_SIZE
%endif
%endmacro

; Tiled attention z planes combine sequence and head; x/y tiles stay local.
%macro BATCH_TILED_ATTENTION_LAUNCH 1
%ifdef D24_BATCHED_TRAINING
    BATCH_ATTENTION_ROWS
%ifidni %1, score
%ifdef D24_BATCH_REGISTER_SCORES
    mov r8, 64
%endif
    mov rdx, ((D24_SEQ_LEN + 31) / 32)
    cmp rsi, rdx
    cmova rsi, rdx
%else
    mov rdx, ((D24_SEQ_LEN + 15) / 16)
%endif
    mov rcx, (D24_BATCH_SIZE * D24_HEAD_COUNT)
%endif
%endmacro
%define D24_QKV_PROBE_TOKEN_ROWS D24_BOUNDED_TOKEN_ROWS
%define D24_QKV_PROBE_GRID_Y ((D24_QKV_PROBE_TOKEN_ROWS + D24_EMBED_BLOCK_X - 1) / D24_EMBED_BLOCK_X)
%ifndef D24_HEAD_DIM
%define D24_HEAD_DIM 128
%endif
%define D24_HEAD_COUNT (D24_HIDDEN_DIM / D24_HEAD_DIM)
%ifdef D24_BATCHED_TRAINING
%if (D24_SEQ_LEN >= 128) && ((D24_SEQ_LEN % 32) = 0) && ((D24_HEAD_DIM % 32) = 0)
%define D24_BATCH_REGISTER_SCORES 1
%endif
%endif
%define D24_VALUE_GATE_CHANNELS 12

; A resident parameter gradient can be accumulated in its product epilogue.
; Diagnostic and mixed-precision modes keep the ordinary scratch contract.
%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
%ifndef FUSE_KLOOP_DUMP
%ifndef D24_BF16_ACT
%if (D24_INRUNTIME_REDUCE = 1) && (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0)
%define FUSE_RACE_BACKWARD_REDUCE 1
%endif
%endif
%endif
%endif
%endif

%define SUMMARY_VALUES 1288
%define SUMMARY_BYTES (SUMMARY_VALUES * 8)
%define PTR_TABLE_BYTES (TOTAL_PTR_SLOTS * 8)
%define PSEUDO_BASE 0x100000000
%define PROBE_VALUES 8
%define PROBE_BYTES (PROBE_VALUES * 4)
; Token/target tensors contain one device microbatch. Valid short contexts
; can hold fewer than eight values, so the startup probe must fit both slots.
%if MICRO_TOKEN_COUNT_VALUE < PROBE_VALUES
%define TOKEN_PROBE_VALUE_COUNT MICRO_TOKEN_COUNT_VALUE
%else
%define TOKEN_PROBE_VALUE_COUNT PROBE_VALUES
%endif
%define TOKEN_PROBE_BYTE_COUNT (TOKEN_PROBE_VALUE_COUNT * 4)
; The parameter probe targets the per-layer residual scalars. Small models
; have fewer than eight scalars, so its transfers must fit that actual tensor.
%if D24_LAYER_COUNT < PROBE_VALUES
%define PARAMETER_PROBE_VALUE_COUNT D24_LAYER_COUNT
%else
%define PARAMETER_PROBE_VALUE_COUNT PROBE_VALUES
%endif
%define PARAMETER_PROBE_BYTE_COUNT (PARAMETER_PROBE_VALUE_COUNT * 4)
; Keep legacy probe bytes for up to twelve heads, and cover every configured
; head when wider supported models need more value-gate elements.
%if (D24_HEAD_COUNT * D24_VALUE_GATE_CHANNELS) > 144
%define LAYER_TILE_VALUES (D24_HEAD_COUNT * D24_VALUE_GATE_CHANNELS)
%else
%define LAYER_TILE_VALUES 144
%endif
%define LAYER_TILE_BYTES (LAYER_TILE_VALUES * 4)
%define RMS_PROBE_VALUES (D24_BOUNDED_TOKEN_ROWS * D24_HIDDEN_DIM)
%ifdef TOKEN_EMBEDDINGS
%ifndef D24_VOCAB_SIZE
%error TOKEN_EMBEDDINGS requires the actual D24_VOCAB_SIZE
%endif
%define ADAMW_X0_ACCUM_VALUES (D24_VOCAB_SIZE * D24_HIDDEN_DIM)
%else
%define ADAMW_X0_ACCUM_VALUES RMS_PROBE_VALUES
%endif
%define ADAMW_X0_ACCUM_BYTES (ADAMW_X0_ACCUM_VALUES * 4)
%define ADAMW_VE_ACCUM_VALUES (FORWARD_RESIDENCY_ROWS * ADAMW_X0_ACCUM_VALUES)
%define ADAMW_VE_ACCUM_BYTES (ADAMW_VE_ACCUM_VALUES * 4)
; Deterministic token-indexed device sums are optional and bounded. The ordinary
; CPU scatter remains available if optional allocation fails or the tables grow.
%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
%ifdef TOKEN_EMBEDDINGS
%if (D24_INRUNTIME_REDUCE = 1) && (((ADAMW_VE_ACCUM_VALUES + ADAMW_X0_ACCUM_VALUES) * 4) <= (64 * 1024 * 1024))
%define FUSE_RACE_DEVICE_TOKEN_ACCUM 1
%define TOKEN_ACCUM_BYTES ((ADAMW_VE_ACCUM_VALUES + ADAMW_X0_ACCUM_VALUES) * 4)
%define TOKEN_MAP_BYTES ((D24_VOCAB_SIZE + D24_BOUNDED_TOKEN_ROWS) * 4)
%endif
%endif
%endif
%endif
%define RMS_PROBE_BYTES (RMS_PROBE_VALUES * 4)
; F32 frontier training has a fixed launch shape and persistent workspaces.
; Capture only replay windows, after the borrowed embedding buffer is live.
%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
%ifndef FUSE_KLOOP_DUMP
%ifndef D24_BF16_ACT
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0) && D24_FRONTIER_SEED_FROM_MICROBATCH
%define FUSE_RACE_FORWARD_GRAPH 1
%endif
%endif
%endif
%endif
%endif
; Resident F32 training shapes can retain each layer's input hidden state.
; Existing shapes retain their 128 MiB bound. Physical F32 batches of up to
; 1024 positions and width 768 with 2..8 sequences may retain at most
; 320 MiB, with headroom.
%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
%ifndef D24_BF16_ACT
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0) && (((RMS_PROBE_BYTES * FORWARD_RESIDENCY_ROWS) <= (128 * 1024 * 1024)) || ((D24_BATCH_SIZE >= 2) && (D24_BATCH_SIZE <= 8) && (D24_BOUNDED_TOKEN_ROWS = (D24_BATCH_SIZE * D24_SEQ_LEN)) && (D24_SEQ_LEN <= 1024) && (D24_HIDDEN_DIM <= 768) && ((RMS_PROBE_BYTES * FORWARD_RESIDENCY_ROWS) <= (320 * 1024 * 1024))))
%define FUSE_RACE_HIDDEN_CACHE 1
%endif
%endif
%endif
%endif
%ifdef FUSE_RACE_HIDDEN_CACHE
; Keep activation/QKV admission unchanged when only the hidden cache grows.
%if (RMS_PROBE_BYTES * FORWARD_RESIDENCY_ROWS) <= (128 * 1024 * 1024)
; Snapshot the backward inputs that would otherwise require a full block replay.
; Physical batches can retain at most 3 GiB. Larger optional allocations
; require a separate free-memory reserve before any backward workspaces grow.
%define ACTIVATION_CACHE_LIMIT_BYTES (3 * 1024 * 1024 * 1024)
%ifdef D24_BATCHED_TRAINING
%define ACTIVATION_CACHE_PROBS_BYTES (D24_BATCH_SIZE * D24_SEQ_LEN * D24_SEQ_LEN * D24_HEAD_COUNT * 4)
%else
%define ACTIVATION_CACHE_PROBS_BYTES (D24_BOUNDED_TOKEN_ROWS * D24_BOUNDED_TOKEN_ROWS * D24_HEAD_COUNT * 4)
%endif
; Probability tails can leave a layer extent eight bytes off vector alignment.
%define ACTIVATION_CACHE_BASE_LAYER_BYTES ((10 * RMS_PROBE_BYTES + ACTIVATION_CACHE_PROBS_BYTES + 15) & ~15)
%define ACTIVATION_CACHE_LAYER_BYTES ACTIVATION_CACHE_BASE_LAYER_BYTES
; Retain the forward attention output when its extension fits the same
; budget. Prefer all seven attention slices. If only six fit, retain V and
; pre/post-rotary Q/K, and reconstruct LN1 from the saved hidden row. This
; avoids repeating five matrix products without increasing the memory cap.
%if ((ACTIVATION_CACHE_BASE_LAYER_BYTES + RMS_PROBE_BYTES) * FORWARD_RESIDENCY_ROWS) <= ACTIVATION_CACHE_LIMIT_BYTES
%define FUSE_RACE_ATTENTION_CACHE 1
%define ACTIVATION_CACHE_LAYER_BYTES (ACTIVATION_CACHE_BASE_LAYER_BYTES + RMS_PROBE_BYTES)
%if ((ACTIVATION_CACHE_BASE_LAYER_BYTES + 7 * RMS_PROBE_BYTES) * FORWARD_RESIDENCY_ROWS) <= ACTIVATION_CACHE_LIMIT_BYTES
%define FUSE_RACE_QKV_CACHE 1
%define ACTIVATION_CACHE_QKV_LN1_BYTES RMS_PROBE_BYTES
%define ACTIVATION_CACHE_LAYER_BYTES (ACTIVATION_CACHE_BASE_LAYER_BYTES + 7 * RMS_PROBE_BYTES)
%elif ((ACTIVATION_CACHE_BASE_LAYER_BYTES + 6 * RMS_PROBE_BYTES) * FORWARD_RESIDENCY_ROWS) <= ACTIVATION_CACHE_LIMIT_BYTES
%define FUSE_RACE_QKV_CACHE 1
%define FUSE_RACE_QKV_RECOMPUTE_LN1 1
%define ACTIVATION_CACHE_QKV_LN1_BYTES 0
%define ACTIVATION_CACHE_LAYER_BYTES (ACTIVATION_CACHE_BASE_LAYER_BYTES + 6 * RMS_PROBE_BYTES)
%endif
%endif
%if (ACTIVATION_CACHE_LAYER_BYTES * FORWARD_RESIDENCY_ROWS) <= ACTIVATION_CACHE_LIMIT_BYTES
%define FUSE_RACE_ACTIVATION_CACHE 1
%endif
%endif
%endif
; weight-gradient samples are the first probe-sized slice of the gradient
; tensor, so they cap at the tensor itself once token rows exceed the
; matching weight dimension (square matrices bind at model_dim rows, the
; MLP projection at 4*model_dim columns over model_dim rows)
%define SQ_WEIGHT_VALUES (D24_HIDDEN_DIM * D24_HIDDEN_DIM)
%if RMS_PROBE_VALUES > SQ_WEIGHT_VALUES
%define QKV_WEIGHT_SAMPLE_VALUES SQ_WEIGHT_VALUES
%else
%define QKV_WEIGHT_SAMPLE_VALUES RMS_PROBE_VALUES
%endif
%define QKV_WEIGHT_SAMPLE_BYTES (QKV_WEIGHT_SAMPLE_VALUES * 4)
%define MLP_PROJ_WEIGHT_VALUES (4 * D24_HIDDEN_DIM * D24_HIDDEN_DIM)
%define RMS_PROBE_GRID_BLOCKS ((RMS_PROBE_VALUES + 255) / 256)
%define MLP_PROBE_VALUES (D24_BOUNDED_TOKEN_ROWS * 4 * D24_HIDDEN_DIM)
%define MLP_PROBE_BYTES (MLP_PROBE_VALUES * 4)

%ifdef FUSE_RACE
; Backward recompute activations get dedicated buffers so the weight slots
; stay read-only (direct-binding prerequisite). BW_ACTn mirrors the
; activation traffic that previously aliased onto frontier physical buffer
; n — same time-multiplexing, different base address, so semantics are
; unchanged byte-for-byte. Non-RACE keeps the original aliasing.
%define BW_ACT0 d_race_act0
%define BW_ACT1 d_race_act1
%define BW_ACT2 d_race_act2
%define BW_ACT3 d_race_act3
%define BW_ACT4 d_race_act4
%define BW_ACT5 d_race_act5
%else
%define BW_ACT0 frontier_ptrs + 0 * 8
%define BW_ACT1 frontier_ptrs + 1 * 8
%define BW_ACT2 frontier_ptrs + 2 * 8
%define BW_ACT3 frontier_ptrs + 3 * 8
%define BW_ACT4 frontier_ptrs + 4 * 8
%define BW_ACT5 frontier_ptrs + 5 * 8
%endif
%if MLP_PROBE_VALUES > (4 * D24_HIDDEN_DIM * D24_HIDDEN_DIM)
%define MLP_WEIGHT_SAMPLE_VALUES (4 * D24_HIDDEN_DIM * D24_HIDDEN_DIM)
%else
%define MLP_WEIGHT_SAMPLE_VALUES MLP_PROBE_VALUES
%endif
%define MLP_WEIGHT_SAMPLE_BYTES (MLP_WEIGHT_SAMPLE_VALUES * 4)
%define BACKWARD_GATE_LOGIT_VALUES (D24_QKV_PROBE_TOKEN_ROWS * D24_HEAD_COUNT)
%define BACKWARD_GATE_LOGIT_BYTES (BACKWARD_GATE_LOGIT_VALUES * 4)
%define BACKWARD_GATE_SAMPLE_VALUES (D24_HEAD_COUNT * D24_VALUE_GATE_CHANNELS)
%define BACKWARD_GATE_SAMPLE_BYTES (BACKWARD_GATE_SAMPLE_VALUES * 4)
%define BACKWARD_TRANSITION_SCALAR_VALUES ((FORWARD_RESIDENCY_ROWS - 1) * 2)
%define BACKWARD_TRANSITION_SCALAR_BYTES (BACKWARD_TRANSITION_SCALAR_VALUES * 4)
%ifndef LM_HEAD_BOUND_VOCAB
%define LM_HEAD_BOUND_VOCAB 32768
%endif
%ifdef TOKEN_EMBEDDINGS
%if D24_VOCAB_SIZE != LM_HEAD_BOUND_VOCAB
%error TOKEN_EMBEDDINGS currently requires actual vocabulary equal to padded vocabulary
%endif
%endif
%define LM_HEAD_VOCAB_BLOCKS (LM_HEAD_BOUND_VOCAB / 16)
%define LM_HEAD_TOKEN_BLOCKS ((D24_BOUNDED_TOKEN_ROWS + 15) / 16)
%define LM_HEAD_K_BLOCKS64 ((D24_HIDDEN_DIM + 63) / 64)
%define LM_HEAD_VOCAB_BLOCKS64 ((LM_HEAD_BOUND_VOCAB + 63) / 64)
%define LM_HEAD_TOKEN_BLOCKS64 ((D24_BOUNDED_TOKEN_ROWS + 63) / 64)
%define LM_HEAD_WEIGHT_VALUES (LM_HEAD_BOUND_VOCAB * D24_HIDDEN_DIM)
%define LM_HEAD_WEIGHT_BYTES (LM_HEAD_WEIGHT_VALUES * 4)
%define LM_HEAD_LOGIT_VALUES (D24_BOUNDED_TOKEN_ROWS * LM_HEAD_BOUND_VOCAB)
%define LM_HEAD_LOGIT_BYTES (LM_HEAD_LOGIT_VALUES * 4)
; Bounded F32 CE keeps row losses after the complete gradient image.
%ifdef FUSE_RACE
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0) && (LM_HEAD_BOUND_VOCAB <= 1024)
%ifndef D24_BF16_ACT
%define FUSE_RACE_REGISTER_CE 1
%endif
%endif
%endif
%define LM_HEAD_TARGET_BYTES (D24_BOUNDED_TOKEN_ROWS * 4)
%define LM_HEAD_SAMPLE_VALUES LM_HEAD_WEIGHT_VALUES
%define LM_HEAD_SAMPLE_BYTES (LM_HEAD_SAMPLE_VALUES * 4)
%define D24_LAYER_SCALAR_BYTES (D24_LAYER_COUNT * 4)
; Workspace rows that scale with the bounded token rows must stay device-resident
; for the reference forward, so the small-row auto-select threshold scales with
; the profile. It must NOT include the quadratic score term: the activation plan
; carries the FULL unbounded microbatch byte counts (201MB per row), and at 2048
; token rows rows*rows*heads*4 lands exactly on 201,326,592. That swept 53 of 67
; workspaces into auto-select (9.87GB), blew the 6.44GB residency cap, and left
; the later explicitly-listed workspaces -- the attention output among them --
; silently unallocated. The score/probs workspaces are 3.2GB in the plan and
; never fit under any threshold anyway, so the term only ever misfired.
; At bounded (2 rows) and seq512 this is a no-op: seq512's linear and score terms
; are both exactly 12,582,912.
%define SMALL_WORKSPACE_ROW_SCALED_BYTES (D24_BOUNDED_TOKEN_ROWS * 4 * D24_HIDDEN_DIM * 4)
%if SMALL_WORKSPACE_ROW_SCALED_BYTES > 1048576
%define SMALL_WORKSPACE_ROW_MAX_BYTES SMALL_WORKSPACE_ROW_SCALED_BYTES
%else
%define SMALL_WORKSPACE_ROW_MAX_BYTES 1048576
%endif
%define SMALL_PERSISTENT_ROW_MAX_BYTES 4096

%define POLICY_VERSION 0
%define POLICY_PERSISTENT_ROW_MAX_BYTES 1
%define POLICY_WORKSPACE_ROW_MAX_BYTES 2
%define POLICY_RESIDENCY_CAP_BYTES 3
%define POLICY_REQUIRE_CAP_WITHIN_FREE_BYTES 4
%define POLICY_ALLOCATION_TIER_ID 5
%define POLICY_PERSISTENT_ALLOCATION_ROWS 6
%define POLICY_ACTIVATION_WORKSPACE_ROWS 7

; Compensate dense forward and backward dots in extended 13--16 head F32 models.
; Smaller models and generic/BF16 consumers retain the original entry points.
%ifdef FUSE_RACE
%if (D24_HIDDEN_DIM >= 832) && (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0)
%ifndef D24_BF16_ACT
%define FUSE_RACE_WIDE_STABLE_DENSE 1
%endif
%endif
%endif

; A live FC cache permits the same derivative after either selected dot loop.
; Fused entries follow the existing ordinary/compensated numerical policy.
%ifdef FUSE_RACE_ACTIVATION_CACHE
%define FUSE_RACE_CACHED_MLP_DERIVATIVE 1
%endif

section .data
    msg_ok db "D24 runtime plan skeleton passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "D24 runtime plan skeleton failed", 10
    msg_fail_len equ $ - msg_fail
%ifdef FUSE_KLOOP_FAIL_TRACE
    dbg_ms_label db "FAILTRACE microstep="
    dbg_ms_label_len equ $ - dbg_ms_label
    dbg_mc_label db "FAILTRACE microstep_count="
    dbg_mc_label_len equ $ - dbg_mc_label
    dbg_row_label db "FAILTRACE active_row="
    dbg_row_label_len equ $ - dbg_row_label
    dbg_pr_label db "FAILTRACE persisted_rows="
    dbg_pr_label_len equ $ - dbg_pr_label
    dbg_site_label db "FAILTRACE site="
    dbg_site_label_len equ $ - dbg_site_label
%endif
    kernel_name db "vec_copy", 0
    value_gate_kernel_name db "value_gate_tile_probe", 0
    value_stream_kernel_name db "value_embed_stream_probe", 0
    value_residual_f32_kernel_name db "value_residual_f32", 0
    value_accum_kernel_name db "value_embed_row_accum_probe", 0
    value_residual_kernel_name db "value_embed_residual_probe", 0
    rmsnorm_kernel_name db "rmsnorm_f32", 0
    rmsnorm_warp_rows_kernel_name db "rmsnorm_warp_rows_f32", 0
    rotary_qk_kernel_name db "rotary_qk_rmsnorm_f32", 0
    rotary_qk_pair_kernel_name db "rotary_qk_rmsnorm_pair_f32", 0
%ifdef FUSE_RACE_QKV_CACHE
    rotary_qk_pair_out_kernel_name db "rotary_qk_rmsnorm_pair_out_f32", 0
%endif
    rotary_qk_backward_pair_kernel_name db "rotary_qk_rmsnorm_backward_pair_f32", 0
    rotary_qk_backward_kernel_name db "rotary_qk_rmsnorm_backward_f32", 0
%ifdef D24_BATCHED_TRAINING
    attention_scores_kernel_name db "attention_scores_f32_batch", 0
%ifdef D24_BATCH_REGISTER_SCORES
    attention_scores_tiled_kernel_name db "attention_scores_register_f32_batch", 0
    attention_scores_window_tiled_kernel_name db "attention_scores_window_register_f32_batch", 0
%else
    attention_scores_tiled_kernel_name db "attention_scores_f32_tiled_batch", 0
    attention_scores_window_tiled_kernel_name db "attention_scores_window_f32_tiled_batch", 0
%endif
    attention_value_register_kernel_name db "attention_value_register_f32_batch", 0
    attention_value_pipeline_kernel_name db "attention_value_register_f32_batch_pipeline", 0
    attention_colreduce_pipeline_kernel_name db "attention_colreduce_register_f32_batch_pipeline", 0
    attention_colreduce_register_kernel_name db "attention_colreduce_register_f32_batch", 0
    attention_value_tiled_kernel_name db "attention_value_f32_tiled_batch", 0
%else
    attention_scores_kernel_name db "attention_scores_f32", 0
    attention_scores_tiled_kernel_name db "attention_scores_f32_tiled", 0
    attention_scores_window_tiled_kernel_name db "attention_scores_window_f32_tiled", 0
    attention_value_register_kernel_name db "attention_value_register_f32", 0
    attention_colreduce_register_kernel_name db "attention_colreduce_register_f32", 0
    attention_value_tiled_kernel_name db "attention_value_f32_tiled", 0
%endif
    attention_value_mma_kernel_name db "attention_value_mma", 0
    softmax_kernel_name db "softmax", 0
%ifdef D24_BATCHED_TRAINING
    attention_value_kernel_name db "attention_value_f32_batch", 0
%else
    attention_value_kernel_name db "attention_value_f32", 0
%endif
    kv_cache_append_kernel_name db "kv_cache_append_f32", 0
    kv_cache_decode_kernel_name db "kv_cache_decode_attention_f32", 0
%ifdef D24_BATCHED_TRAINING
    attention_value_backward_probs_kernel_name db "attention_value_backward_probs_f32_batch", 0
%ifdef D24_BATCH_REGISTER_SCORES
    attention_value_backward_probs_tiled_kernel_name db "attention_value_backward_probs_register_f32_batch", 0
    attention_value_backward_probs_window_tiled_kernel_name db "attention_value_backward_probs_window_register_f32_batch", 0
%else
    attention_value_backward_probs_tiled_kernel_name db "attention_value_backward_probs_f32_tiled_batch", 0
    attention_value_backward_probs_window_tiled_kernel_name db "attention_value_backward_probs_window_f32_tiled_batch", 0
%endif
%else
    attention_value_backward_probs_kernel_name db "attention_value_backward_probs_f32", 0
    attention_value_backward_probs_tiled_kernel_name db "attention_value_backward_probs_f32_tiled", 0
    attention_value_backward_probs_window_tiled_kernel_name db "attention_value_backward_probs_window_f32_tiled", 0
%endif
    attention_value_backward_v_kernel_name db "attention_value_backward_v_f32", 0
%ifdef D24_BATCHED_TRAINING
    attention_backward_colreduce_tiled_kernel_name db "attention_backward_colreduce_f32_tiled_batch", 0
%else
    attention_backward_colreduce_tiled_kernel_name db "attention_backward_colreduce_f32_tiled", 0
%endif
    softmax_backward_kernel_name db "softmax_backward", 0
    attention_score_mask_backward_kernel_name db "attention_score_mask_backward_f32", 0
    attention_scores_backward_q_kernel_name db "attention_scores_backward_q_f32", 0
    attention_scores_backward_k_kernel_name db "attention_scores_backward_k_f32", 0
    value_residual_gate_backward_kernel_name db "value_residual_gate_backward_f32", 0
    value_residual_backward_ln1_kernel_name db "value_residual_backward_ln1_f32", 0
    value_residual_backward_gate_kernel_name db "value_residual_backward_gate_f32", 0
    value_residual_backward_stream_kernel_name db "value_residual_backward_stream_f32", 0
    matmul_transb_kernel_name db "matmul_transb", 0
    matmul_transb_row_kernel_name db "matmul_transb_row_f32", 0
    matmul_transb_tiled64_kernel_name db "matmul_transb_tiled64", 0
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_small16_kernel_name db "matmul_transb_small16_f32_compensated", 0
%else
    matmul_transb_small16_kernel_name db "matmul_transb_small16_f32", 0
%endif
    copy_block_activations_kernel_name db "copy_block_activations_f32", 0
    copy_cached_slices_kernel_name db "copy_cached_activation_slices_f32", 0
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_small_kernel_name db "matmul_transb_small_f32_compensated", 0
%else
    matmul_transb_small_kernel_name db "matmul_transb_small_f32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_async64_kernel_name db "matmul_transb_async64_f32_compensated", 0
%else
    matmul_transb_async64_kernel_name db "matmul_transb_async64_f32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_async64_reg8x8_kernel_name db "matmul_transb_async64_reg8x8_f32_compensated", 0
%else
    matmul_transb_async64_reg8x8_kernel_name db "matmul_transb_async64_reg8x8_f32", 0
%endif
%ifdef FUSE_RACE_ACTIVATION_CACHE
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_async64_reg8x8_relu_kernel_name db "matmul_transb_async64_reg8x8_relu_f32_compensated", 0
%else
    matmul_transb_async64_reg8x8_relu_kernel_name db "matmul_transb_async64_reg8x8_relu_f32", 0
%endif
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_async64x32_kernel_name db "matmul_transb_async64x32_f32_compensated", 0
%else
    matmul_transb_async64x32_kernel_name db "matmul_transb_async64x32_f32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_tiled128_kernel_name db "matmul_transb_tiled128_compensated", 0
%else
    matmul_transb_tiled128_kernel_name db "matmul_transb_tiled128", 0
%endif
    weight_mirror_gen dq 1
    attention_scores_mma_kernel_name db "attention_scores_mma", 0
    attention_scores_mma_f32qk_kernel_name db "attention_scores_mma_f32qk", 0
    gather_rows_f32_kernel_name db "gather_rows_f32", 0
    matmul_transb_bf16_kernel_name db "matmul_transb_bf16", 0
    matmul_transb_mma_kernel_name db "matmul_transb_mma", 0
    matmul_transb_mma_tiled_kernel_name db "matmul_transb_mma_tiled", 0
    matmul_transb_mma_tiled_f32a_kernel_name db "matmul_transb_mma_tiled_f32a", 0
    matmul_transb_mma_tiled_f32both_kernel_name db "matmul_transb_mma_tiled_f32both", 0
    f32_to_bf16_kernel_name db "f32_to_bf16", 0
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_tile64_kernel_name db "matmul_transb_backward_a_tile64_compensated", 0
%else
    matmul_transb_backward_a_tile64_kernel_name db "matmul_transb_backward_a_tile64", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_reg32_kernel_name db "matmul_transb_backward_a_reg32_f32_compensated", 0
%else
    matmul_transb_backward_a_reg32_kernel_name db "matmul_transb_backward_a_reg32_f32", 0
%endif
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_reg32_relu_kernel_name db "matmul_transb_backward_a_reg32_relu_f32_compensated", 0
%else
    matmul_transb_backward_a_reg32_relu_kernel_name db "matmul_transb_backward_a_reg32_relu_f32", 0
%endif
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_reg8_kernel_name db "matmul_transb_backward_a_reg8_f32_compensated", 0
%else
    matmul_transb_backward_a_reg8_kernel_name db "matmul_transb_backward_a_reg8_f32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_tile16_kernel_name db "matmul_transb_backward_a_tile16_compensated", 0
%else
    matmul_transb_backward_a_tile16_kernel_name db "matmul_transb_backward_a_tile16", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_a_tile32_kernel_name db "matmul_transb_backward_a_tile32_compensated", 0
%else
    matmul_transb_backward_a_tile32_kernel_name db "matmul_transb_backward_a_tile32", 0
%endif
    matmul_transb_backward_a_kernel_name db "matmul_transb_backward_a", 0
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile64_kernel_name db "matmul_transb_backward_b_tile64_compensated", 0
%else
    matmul_transb_backward_b_tile64_kernel_name db "matmul_transb_backward_b_tile64", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile64_reduce_kernel_name db "matmul_transb_backward_b_tile64_reduce_compensated", 0
%else
    matmul_transb_backward_b_tile64_reduce_kernel_name db "matmul_transb_backward_b_tile64_reduce", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile16_kernel_name db "matmul_transb_backward_b_tile16_compensated", 0
%else
    matmul_transb_backward_b_tile16_kernel_name db "matmul_transb_backward_b_tile16", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile16_reduce_kernel_name db "matmul_transb_backward_b_tile16_reduce_compensated", 0
%else
    matmul_transb_backward_b_tile16_reduce_kernel_name db "matmul_transb_backward_b_tile16_reduce", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile32_kernel_name db "matmul_transb_backward_b_tile32_compensated", 0
%else
    matmul_transb_backward_b_tile32_kernel_name db "matmul_transb_backward_b_tile32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile32_long_kernel_name db "matmul_transb_backward_b_tile32_long_compensated", 0
%else
    matmul_transb_backward_b_tile32_long_kernel_name db "matmul_transb_backward_b_tile32_long", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile64_reg32_kernel_name db "matmul_transb_backward_b_tile64_reg32_compensated", 0
%else
    matmul_transb_backward_b_tile64_reg32_kernel_name db "matmul_transb_backward_b_tile64_reg32", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile32_reduce_kernel_name db "matmul_transb_backward_b_tile32_reduce_compensated", 0
%else
    matmul_transb_backward_b_tile32_reduce_kernel_name db "matmul_transb_backward_b_tile32_reduce", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile32_long_reduce_kernel_name db "matmul_transb_backward_b_tile32_long_reduce_compensated", 0
%else
    matmul_transb_backward_b_tile32_long_reduce_kernel_name db "matmul_transb_backward_b_tile32_long_reduce", 0
%endif
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    matmul_transb_backward_b_tile64_reg32_reduce_kernel_name db "matmul_transb_backward_b_tile64_reg32_reduce_compensated", 0
%else
    matmul_transb_backward_b_tile64_reg32_reduce_kernel_name db "matmul_transb_backward_b_tile64_reg32_reduce", 0
%endif
    matmul_transb_backward_b_kernel_name db "matmul_transb_backward_b", 0
    matmul_transb_backward_a_tiled64_kernel_name db "matmul_transb_backward_a_tiled64", 0
    matmul_transb_backward_b_tiled64_kernel_name db "matmul_transb_backward_b_tiled64", 0
    matmul_transb_mma_backward_a_kernel_name db "matmul_transb_mma_backward_a_tiled", 0
    matmul_transb_mma_backward_a_f32a_kernel_name db "matmul_transb_mma_backward_a_tiled_f32a", 0
    matmul_transb_mma_backward_b_kernel_name db "matmul_transb_mma_backward_b_tiled", 0
    matmul_transb_mma_backward_b_f32both_kernel_name db "matmul_transb_mma_backward_b_tiled_f32both", 0
    ce_grad_kernel_name db "softmax_cross_entropy_grad", 0
    ce_loss_rows_kernel_name db "ce_loss_rows", 0
%ifdef FUSE_RACE_REGISTER_CE
%if LM_HEAD_BOUND_VOCAB <= 256
    ce_loss_grad_kernel_name db "ce_loss_grad_register_256_f32", 0
%else
    ce_loss_grad_kernel_name db "ce_loss_grad_register_1024_f32", 0
%endif
    times (32 - ($ - ce_loss_grad_kernel_name)) db 0
%endif
    relu_squared_kernel_name db "relu_squared_f32", 0
%ifdef D24_BF16_ACT
    relu_squared_out_bf16_kernel_name db "relu_squared_out_bf16", 0
%endif
%ifdef D24_BF16_ACT
    attention_scores_f32_bf16out_kernel_name db "attention_scores_f32_bf16out", 0
    attention_scores_f32_tiled_bf16out_kernel_name db "attention_scores_f32_tiled_bf16out", 0
    attention_scores_mma_f32qk_bf16out_kernel_name db "attention_scores_mma_f32qk_bf16out", 0
    softmax_bf16in_kernel_name db "softmax_bf16in", 0
    softmax_backward_bf16out_kernel_name db "softmax_backward_bf16out", 0
    attention_score_mask_backward_bf16_kernel_name db "attention_score_mask_backward_bf16", 0
    attention_value_tiled_bf16in_kernel_name db "attention_value_f32_tiled_bf16in", 0
    attention_backward_colreduce_tiled_bf16in_kernel_name db "attention_backward_colreduce_f32_tiled_bf16in", 0
%endif
%ifdef D24_BLOCK_DIAG
    attention_scores_mma_f32qk_bdiag_kernel_name db "attention_scores_mma_f32qk_bdiag", 0
    attention_scores_f32_tiled_bdiag_kernel_name db "attention_scores_f32_tiled_bdiag", 0
    attention_scores_f32_bdiag_kernel_name db "attention_scores_f32_bdiag", 0
%endif
    relu_squared_backward_kernel_name db "relu_squared_backward_f32", 0
    residual_rmsnorm_kernel_name db "residual_rmsnorm_f32", 0
    residual_rmsnorm_warp_rows_kernel_name db "residual_rmsnorm_warp_rows_f32", 0
    rmsnorm_backward_residual_kernel_name db "rmsnorm_backward_residual_f32", 0
    rmsnorm_backward_residual_warp_rows_kernel_name db "rmsnorm_backward_residual_warp_rows_f32", 0
    softmax_backward_mask_kernel_name db "softmax_backward_mask_f32", 0
    rmsnorm_backward_kernel_name db "rmsnorm_backward_f32", 0
    residual_add_kernel_name db "residual_add", 0
    interlayer_blend_kernel_name db "interlayer_blend_f32", 0
    interlayer_blend_backward_kernel_name db "interlayer_blend_backward_f32", 0
    interlayer_blend_scalar_backward_kernel_name db "interlayer_blend_scalar_backward_f32", 0
    interlayer_blend_backward_prepare_kernel_name db "interlayer_blend_backward_prepare_f32", 0
    interlayer_blend_scalar_prepared_kernel_name db "interlayer_blend_scalar_prepared_f32", 0
    microbatch_kernel_name db "token_batch_current_offset_batch", 0
    embedding_batch_kernel_name db "embedding_batch", 0

    align 4
    probe_in dd 0x3f800000, 0x40000000, 0x40400000, 0x40800000
             dd 0x40a00000, 0x40c00000, 0x40e00000, 0x41000000
    hidden_lane_ones dd 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
                     dd 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
                     dd 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    stream_lane_twos dd 0x40000000, 0x40000000, 0x40000000, 0x40000000
                     dd 0x40000000, 0x40000000, 0x40000000, 0x40000000
                     dd 0x40000000, 0x40000000, 0x40000000, 0x40000000
    attention_lane_fours dd 0x40800000, 0x40800000, 0x40800000, 0x40800000
                         dd 0x40800000, 0x40800000, 0x40800000, 0x40800000
                         dd 0x40800000, 0x40800000, 0x40800000, 0x40800000
    attention_lane_fives dd 0x40a00000, 0x40a00000, 0x40a00000, 0x40a00000
                         dd 0x40a00000, 0x40a00000, 0x40a00000, 0x40a00000
                         dd 0x40a00000, 0x40a00000, 0x40a00000, 0x40a00000
    ; Exact integer-valued F32 startup probes and their expected transforms.
    ; Size every table together so wide models cannot overread a legacy tile.
%macro LAYER_PROBE_TILE 3
%1:
%assign %%index 1
%rep LAYER_TILE_VALUES
%assign %%value (%%index * %2 + %3)
    dd __float32__(%[%%value].0)
%assign %%index %%index + 1
%endrep
%endmacro
    LAYER_PROBE_TILE gate_tile, 1, 0
    LAYER_PROBE_TILE stream_product_tile, 2, 0
    LAYER_PROBE_TILE accum_verify_tile, 2, 1
    LAYER_PROBE_TILE accum_verify_tile_row1, 2, 2
    LAYER_PROBE_TILE residual_verify_tile, 2, 5
    LAYER_PROBE_TILE residual_verify_tile_row1, 2, 7
%unmacro LAYER_PROBE_TILE 3

    align 8
    ptx_src incbin "ptx/kernels.ptx"
    db 0
    SCHED_INCBIN checkpoint_index_in, "_checkpoint_index_i64.bin"
    SCHED_INCBIN allocation_plan_in, "_allocation_plan_i64.bin"
    SCHED_INCBIN activation_workspace_plan_in, "_activation_workspace_plan_i64.bin"
    SCHED_INCBIN layer_param_index_in, "_layer_param_index_i64.bin"
    SCHED_INCBIN runtime_policy_in, "_runtime_policy_i64.bin"
    SCHED_INCBIN parameter_probe_in, "_parameter_probe_i64.bin"
    SCHED_INCBIN parameter_stage_plan_in, "_parameter_stage_plan_i64.bin"
    SCHED_INCBIN frontier_parameter_stream_in, "_frontier_parameter_stream_i64.bin"
    frontier_parameter_stream_in_size equ $ - frontier_parameter_stream_in
    SCHED_INCBIN microbatch_plan_in, "_microbatch_plan_i64.bin"
    microbatch_plan_in_size equ $ - microbatch_plan_in
%if D24_INRUNTIME_REDUCE
    ; per-contribution scale bits + divisor, indexed by contribution ordinal
    ; (same manifest the file reducer consumes)
    SCHED_INCBIN reduce_contribution_plan_in, "_gradient_contribution_plan_i64.bin"
%endif
    SCHED_INCBIN backward_plan_in, "_backward_plan_i64.bin"
    SCHED_INCBIN layer_probe_in, "_layer_probe_i64.bin"
    SCHED_INCBIN value_stream_in, "_value_embed_stream_i64.bin"
    value_stream_in_size equ $ - value_stream_in
    SCHED_INCBIN interlayer_probe_in, "_interlayer_probe_i64.bin"
    SCHED_INCBIN block_transition_in, "_block_transition_i64.bin"
    SCHED_INCBIN layer3_attention_projection_in, "_layer3_attention_projection_i64.bin"
    SCHED_INCBIN layer3_value_residual_in, "_layer3_value_residual_i64.bin"
    SCHED_INCBIN layer3_rotary_qk_in, "_layer3_rotary_qk_i64.bin"
    SCHED_INCBIN layer3_attention_score_in, "_layer3_attention_score_i64.bin"
    SCHED_INCBIN layer3_attention_value_in, "_layer3_attention_value_i64.bin"
    SCHED_INCBIN layer3_attention_output_in, "_layer3_attention_output_i64.bin"
    SCHED_INCBIN layer3_block_mlp_in, "_layer3_block_mlp_i64.bin"
    SCHED_INCBIN layer_forward_probe_plan_in, "_layer_forward_probe_plan_i64.bin"
    SCHED_INCBIN all_layer_forward_plan_in, "_layer_forward_plan_i64.bin"
    SCHED_INCBIN forward_residency_plan_in, "_forward_residency_plan_i64.bin"
    SCHED_INCBIN attention_projection_in, "_attention_projection_i64.bin"
    SCHED_INCBIN rotary_qk_in, "_rotary_qk_i64.bin"
    SCHED_INCBIN attention_score_in, "_attention_score_i64.bin"
    SCHED_INCBIN attention_value_in, "_attention_value_i64.bin"
    SCHED_INCBIN attention_output_in, "_attention_output_i64.bin"
    SCHED_INCBIN block_mlp_in, "_block_mlp_i64.bin"
    SCHED_INCBIN rmsnorm_activation_seed_in, "_rmsnorm_activation_seed_f32.bin"
    SCHED_INCBIN rmsnorm_attention_seed_in, "_rmsnorm_attention_seed_f32.bin"
    SCHED_INCBIN rmsnorm_residual_seed_in, "_rmsnorm_residual_seed_f32.bin"
    SCHED_INCBIN mlp_fc_weight_seed_in, "_mlp_fc_weight_seed_f32.bin"
    SCHED_INCBIN mlp_proj_weight_seed_in, "_mlp_proj_weight_seed_f32.bin"
    SCHED_INCBIN resid_lambda_seed_in, "_resid_lambda_seed_f32.bin"
    resid_lambda_seed_in_size equ $ - resid_lambda_seed_in
    SCHED_INCBIN x0_lambda_seed_in, "_x0_lambda_seed_f32.bin"
    x0_lambda_seed_in_size equ $ - x0_lambda_seed_in
    SCHED_INCBIN interlayer_x0_seed_in, "_interlayer_x0_seed_f32.bin"
    interlayer_x0_seed_in_size equ $ - interlayer_x0_seed_in
    SCHED_INCBIN attention_q_weight_seed_in, "_attention_q_weight_seed_f32.bin"
    SCHED_INCBIN attention_k_weight_seed_in, "_attention_k_weight_seed_f32.bin"
    SCHED_INCBIN attention_v_weight_seed_in, "_attention_v_weight_seed_f32.bin"
    SCHED_INCBIN layer3_value_gate_seed_in, "_layer3_value_gate_seed_f32.bin"
    SCHED_INCBIN layer3_value_stream_seed_in, "_layer3_value_stream_seed_f32.bin"
    layer3_value_stream_seed_in_size equ $ - layer3_value_stream_seed_in
%ifndef VALUE_STREAM_SEED_LAYER_TABLE_ROWS
%define VALUE_STREAM_SEED_LAYER_TABLE_ROWS D24_LAYER_COUNT
%endif
    value_stream_seed_layer_table:
%rep D24_LAYER_COUNT
        dq layer3_value_stream_seed_in
%endrep
    SCHED_INCBIN rotary_cos_seed_in, "_rotary_cos_seed_f32.bin"
    SCHED_INCBIN rotary_sin_seed_in, "_rotary_sin_seed_f32.bin"
    SCHED_INCBIN attention_output_weight_seed_in, "_attention_output_weight_seed_f32.bin"
    SCHED_INCBIN lm_head_seed_in, "_lm_head_seed_f32.bin"
%ifdef FUSE_KLOOP
    ; AdamW plan (19 rows x 13 i64): kind/layer/param-offset table used to gather
    ; the updated value-embed (kind 9) rows from the resident AdamW state.
    SCHED_INCBIN kloop_adamw_plan_in, "_adamw_plan_i64.bin"
    kloop_adamw_plan_in_size equ $ - kloop_adamw_plan_in
%ifdef FUSE_KLOOP_DUMP
    kloop_dump_wte_file db "tests/benchmark_schedule/d24_kloop_wte_step2.bin", 0
    kloop_dump_lmh_file db "tests/benchmark_schedule/d24_kloop_lmh_step2.bin", 0
    kloop_dump_resid_file db "tests/benchmark_schedule/d24_kloop_resid_step2.bin", 0
    kloop_dump_x0l_file db "tests/benchmark_schedule/d24_kloop_x0l_step2.bin", 0
    kloop_dump_ve_file db "tests/benchmark_schedule/d24_kloop_ve_step2.bin", 0
    kloop_dump_win_file db "tests/benchmark_schedule/d24_kloop_win_step2.bin", 0
    kloop_dump_dfs_file db "tests/benchmark_schedule/d24_kloop_dfs_step2.bin", 0
%endif
%endif
%ifdef FUSE_KLOOP
    ; K-loop: the resident AdamW writes its updated param slices into these
    ; seed buffers each outer step (dtoh from d_state_adamw), so the next forward
    ; trains on the updated embeddings/head/lambdas. .data is writable.
    global lm_head_seed_in
    global resid_lambda_seed_in
    global x0_lambda_seed_in
%endif
    lm_head_token_rows dq D24_BOUNDED_TOKEN_ROWS
%ifdef D24_BATCHED_TRAINING
    attention_sequence_rows dq D24_SEQ_LEN
    attention_batch_heads dq (D24_BATCH_SIZE * D24_HEAD_COUNT)
%endif
    lm_head_model_dim dq D24_HIDDEN_DIM
    lm_head_vocab_rows dq LM_HEAD_BOUND_VOCAB
    lm_head_weight_values dq LM_HEAD_WEIGHT_VALUES
    lm_head_res2_values dq RMS_PROBE_VALUES
    ; training targets are the window's real next-token ids, copied at
    ; runtime from the staged slice (microbatch_host row + 1)
    summary_file db "tests/benchmark_schedule/d24_runtime_plan_skeleton_i64.bin", 0
    rmsnorm_output_file db "tests/benchmark_schedule/d24_rmsnorm_probe_f32.bin", 0
    mlp_fc_output_file db "tests/benchmark_schedule/d24_mlp_fc_probe_f32.bin", 0
    mlp_activation_output_file db "tests/benchmark_schedule/d24_mlp_relu_squared_probe_f32.bin", 0
    mlp_proj_output_file db "tests/benchmark_schedule/d24_mlp_proj_probe_f32.bin", 0
    res2_output_file db "tests/benchmark_schedule/d24_res2_probe_f32.bin", 0
    interlayer_blend_output_file db "tests/benchmark_schedule/d24_interlayer_blend_probe_f32.bin", 0
    interlayer_norm_output_file db "tests/benchmark_schedule/d24_interlayer_norm_probe_f32.bin", 0
    attention_q_output_file db "tests/benchmark_schedule/d24_attention_q_probe_f32.bin", 0
    attention_k_output_file db "tests/benchmark_schedule/d24_attention_k_probe_f32.bin", 0
    attention_v_output_file db "tests/benchmark_schedule/d24_attention_v_probe_f32.bin", 0
    attention_q_rotary_output_file db "tests/benchmark_schedule/d24_attention_q_rotary_probe_f32.bin", 0
    attention_k_rotary_output_file db "tests/benchmark_schedule/d24_attention_k_rotary_probe_f32.bin", 0
    microbatch_q_rotary_output_file db "tests/benchmark_schedule/d24_microbatch_q_rotary_probe_f32.bin", 0
    microbatch_k_rotary_output_file db "tests/benchmark_schedule/d24_microbatch_k_rotary_probe_f32.bin", 0
    microbatch_q_output_file db "tests/benchmark_schedule/d24_microbatch_q_probe_f32.bin", 0
    microbatch_k_output_file db "tests/benchmark_schedule/d24_microbatch_k_probe_f32.bin", 0
    microbatch_v_output_file db "tests/benchmark_schedule/d24_microbatch_v_probe_f32.bin", 0
    microbatch_scores_output_file db "tests/benchmark_schedule/d24_microbatch_scores_probe_f32.bin", 0
    microbatch_probs_output_file db "tests/benchmark_schedule/d24_microbatch_probs_probe_f32.bin", 0
    microbatch_attention_value_output_file db "tests/benchmark_schedule/d24_microbatch_attention_value_probe_f32.bin", 0
    microbatch_frontier_seed_output_file db "tests/benchmark_schedule/d24_microbatch_frontier_seed_f32.bin", 0
    microbatch_embedding_norm_output_file db "tests/benchmark_schedule/d24_microbatch_embedding_norm_f32.bin", 0
    attention_scores_output_file db "tests/benchmark_schedule/d24_attention_scores_probe_f32.bin", 0
    attention_probs_output_file db "tests/benchmark_schedule/d24_attention_probs_probe_f32.bin", 0
    attention_value_output_file db "tests/benchmark_schedule/d24_attention_value_probe_f32.bin", 0
    attention_output_projection_file db "tests/benchmark_schedule/d24_attention_output_projection_probe_f32.bin", 0
    layer2_res1_output_file db "tests/benchmark_schedule/d24_layer2_res1_probe_f32.bin", 0
    layer2_ln2_output_file db "tests/benchmark_schedule/d24_layer2_ln2_probe_f32.bin", 0
    layer2_mlp_fc_output_file db "tests/benchmark_schedule/d24_layer2_mlp_fc_probe_f32.bin", 0
    layer2_mlp_activation_output_file db "tests/benchmark_schedule/d24_layer2_mlp_activation_probe_f32.bin", 0
    layer2_mlp_proj_output_file db "tests/benchmark_schedule/d24_layer2_mlp_proj_probe_f32.bin", 0
    layer2_res2_output_file db "tests/benchmark_schedule/d24_layer2_res2_probe_f32.bin", 0
    layer3_blend_output_file db "tests/benchmark_schedule/d24_layer3_blend_probe_f32.bin", 0
    layer3_ln1_output_file db "tests/benchmark_schedule/d24_layer3_ln1_probe_f32.bin", 0
    layer3_q_output_file db "tests/benchmark_schedule/d24_layer3_q_probe_f32.bin", 0
    layer3_k_output_file db "tests/benchmark_schedule/d24_layer3_k_probe_f32.bin", 0
    layer3_v_projection_output_file db "tests/benchmark_schedule/d24_layer3_v_projection_probe_f32.bin", 0
    layer3_v_residual_output_file db "tests/benchmark_schedule/d24_layer3_v_residual_probe_f32.bin", 0
    layer3_q_rotary_output_file db "tests/benchmark_schedule/d24_layer3_q_rotary_probe_f32.bin", 0
    layer3_k_rotary_output_file db "tests/benchmark_schedule/d24_layer3_k_rotary_probe_f32.bin", 0
    layer3_scores_output_file db "tests/benchmark_schedule/d24_layer3_scores_probe_f32.bin", 0
    layer3_probs_output_file db "tests/benchmark_schedule/d24_layer3_probs_probe_f32.bin", 0
    layer3_attention_value_output_file db "tests/benchmark_schedule/d24_layer3_attention_value_probe_f32.bin", 0
    layer3_attention_output_projection_file db "tests/benchmark_schedule/d24_layer3_attention_output_projection_probe_f32.bin", 0
    layer3_res1_output_file db "tests/benchmark_schedule/d24_layer3_res1_probe_f32.bin", 0
    layer3_ln2_output_file db "tests/benchmark_schedule/d24_layer3_ln2_probe_f32.bin", 0
    layer3_mlp_fc_output_file db "tests/benchmark_schedule/d24_layer3_mlp_fc_probe_f32.bin", 0
    layer3_mlp_activation_output_file db "tests/benchmark_schedule/d24_layer3_mlp_activation_probe_f32.bin", 0
    layer3_mlp_proj_output_file db "tests/benchmark_schedule/d24_layer3_mlp_proj_probe_f32.bin", 0
    layer3_res2_output_file db "tests/benchmark_schedule/d24_layer3_res2_probe_f32.bin", 0
    frontier_norm_output_file db "tests/benchmark_schedule/d24_frontier_norm_probe_f32.bin", 0
    frontier_q_output_file db "tests/benchmark_schedule/d24_frontier_q_probe_f32.bin", 0
    frontier_k_output_file db "tests/benchmark_schedule/d24_frontier_k_probe_f32.bin", 0
    frontier_v_output_file db "tests/benchmark_schedule/d24_frontier_v_probe_f32.bin", 0
    frontier_q_rotary_output_file db "tests/benchmark_schedule/d24_frontier_q_rotary_probe_f32.bin", 0
    frontier_k_rotary_output_file db "tests/benchmark_schedule/d24_frontier_k_rotary_probe_f32.bin", 0
    frontier_scores_output_file db "tests/benchmark_schedule/d24_frontier_scores_probe_f32.bin", 0
    frontier_v_residual_output_file db "tests/benchmark_schedule/d24_frontier_v_residual_probe_f32.bin", 0
    frontier_v_disabled_output_file db "tests/benchmark_schedule/d24_frontier_v_disabled_probe_f32.bin", 0
    frontier_v_enabled_output_file db "tests/benchmark_schedule/d24_frontier_v_enabled_probe_f32.bin", 0
    frontier_probs_output_file db "tests/benchmark_schedule/d24_frontier_probs_probe_f32.bin", 0
    frontier_attention_value_output_file db "tests/benchmark_schedule/d24_frontier_attention_value_probe_f32.bin", 0
    frontier_kv_decode_attention_output_file db "tests/benchmark_schedule/d24_frontier_kv_decode_attention_f32.bin", 0
    frontier_kv_k_cache_output_file db "tests/benchmark_schedule/d24_frontier_kv_k_cache_f32.bin", 0
    frontier_kv_v_cache_output_file db "tests/benchmark_schedule/d24_frontier_kv_v_cache_f32.bin", 0
    frontier_attention_disabled_output_file db "tests/benchmark_schedule/d24_frontier_attention_disabled_probe_f32.bin", 0
    frontier_attention_enabled_output_file db "tests/benchmark_schedule/d24_frontier_attention_enabled_probe_f32.bin", 0
    frontier_projection_disabled_output_file db "tests/benchmark_schedule/d24_frontier_projection_disabled_probe_f32.bin", 0
    frontier_projection_enabled_output_file db "tests/benchmark_schedule/d24_frontier_projection_enabled_probe_f32.bin", 0
    frontier_res1_disabled_output_file db "tests/benchmark_schedule/d24_frontier_res1_disabled_probe_f32.bin", 0
    frontier_res1_enabled_output_file db "tests/benchmark_schedule/d24_frontier_res1_enabled_probe_f32.bin", 0
    frontier_ln2_disabled_output_file db "tests/benchmark_schedule/d24_frontier_ln2_disabled_probe_f32.bin", 0
    frontier_ln2_enabled_output_file db "tests/benchmark_schedule/d24_frontier_ln2_enabled_probe_f32.bin", 0
    frontier_mlp_fc_disabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_fc_disabled_probe_f32.bin", 0
    frontier_mlp_fc_enabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_fc_enabled_probe_f32.bin", 0
    frontier_mlp_activation_disabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_activation_disabled_probe_f32.bin", 0
    frontier_mlp_activation_enabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_activation_enabled_probe_f32.bin", 0
    frontier_mlp_projection_disabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_projection_disabled_probe_f32.bin", 0
    frontier_mlp_projection_enabled_output_file db "tests/benchmark_schedule/d24_frontier_mlp_projection_enabled_probe_f32.bin", 0
    frontier_res2_disabled_output_file db "tests/benchmark_schedule/d24_frontier_res2_disabled_probe_f32.bin", 0
    frontier_res2_enabled_output_file db "tests/benchmark_schedule/d24_frontier_res2_enabled_probe_f32.bin", 0
    frontier_transition_blend_output_file db "tests/benchmark_schedule/d24_frontier_transition_blend_probe_f32.bin", 0
    frontier_transition_norm_output_file db "tests/benchmark_schedule/d24_frontier_transition_norm_probe_f32.bin", 0
%strcat FRONTIER_SOURCE_DEFAULT_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_frontier_parameter_source_f32.bin"
    frontier_parameter_stream_file db FRONTIER_SOURCE_DEFAULT_PATH, 0
%strcat RUNTIME_MANIFEST_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_runtime_manifest.bin"
    runtime_manifest_file db RUNTIME_MANIFEST_PATH, 0
    manifest_magic_ref dq 'D24RTMF1'
%strcat DL_MANIFEST_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_dataloader_manifest.bin"
    dataloader_manifest_file db DL_MANIFEST_PATH, 0
%strcat DL_CURSOR_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_dataloader_cursor_i64.bin"
    dataloader_cursor_file db DL_CURSOR_PATH, 0
%strcat DL_CURSOR_TEMP_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_dataloader_cursor_i64.bin.tmp"
    dataloader_cursor_temp_file db DL_CURSOR_TEMP_PATH, 0
    dl_manifest_magic_ref dq 'D24DLMF2'
    dl_cursor_magic_ref dq 'D24DLCUR'
%ifdef FUSE_KLOOP
    checkpoint_receipt_file db "tests/benchmark_schedule/d24_checkpoint_receipt.bin", 0
    checkpoint_receipt_temp db "tests/benchmark_schedule/d24_checkpoint_receipt.bin.tmp", 0
    ; BMCNAT01 + completed outer steps + profile[256] + five model dimensions.
    checkpoint_receipt db 'BMCNAT01'
    dq FUSE_KLOOP_STEPS
    checkpoint_profile db BENCHMARK_PREFIX_STR, 0
    times (256 - ($ - checkpoint_profile)) db 0
    dq D24_LAYER_COUNT, D24_HIDDEN_DIM, D24_HEAD_DIM
    checkpoint_vocab dq 0       ; derived from the real embedding table
    dq D24_BOUNDED_TOKEN_ROWS
    CHECKPOINT_RECEIPT_BYTES equ $ - checkpoint_receipt
%endif
%strcat GEN_MANIFEST_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_generation_manifest.bin"
    generation_manifest_file db GEN_MANIFEST_PATH, 0
%strcat GEN_TOKENS_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_generated_tokens_i64.bin"
    generated_tokens_file db GEN_TOKENS_PATH, 0
%strcat GEN_LOGITS_PATH "tests/benchmark_schedule/", BENCHMARK_PREFIX_STR, "_generation_logits_f32.bin"
    generation_logits_file db GEN_LOGITS_PATH, 0
    gen_manifest_magic_ref dq 'D24GENM3'
    dec_one_dd dd 1
    dec_one_f32 dd 1.0
    dec_dim_dd dd D24_HIDDEN_DIM
    dec_mlp_dim_dd dd 4 * D24_HIDDEN_DIM
    gen_uniform_scale dd 0x33800000 ; 2^-24
    ce_loss_magic_ref dq 'D24CELOS'
    ce_loss_output_file db "tests/benchmark_schedule/d24_train_ce_loss.bin", 0
%define CE_LOSS_RECORD_BYTES 32
    val_ce_loss_output_file db "tests/benchmark_schedule/d24_val_ce_loss.bin", 0
    val_logits_output_file db "tests/benchmark_schedule/d24_val_logits_f32.bin", 0
    val_logits_win_path db "tests/benchmark_schedule/d24_val_logits_w"
    val_logits_win_digit db "0"
    db "_f32.bin", 0
    lm_head_targets_output_file db "tests/benchmark_schedule/d24_lm_head_targets_i32.bin", 0
    val_window_tokens_output_file db "tests/benchmark_schedule/d24_val_window_tokens_i32.bin", 0
    microbatch_val_file db "tests/benchmark_schedule/d24_microbatch_val_corpus_i32.bin", 0
    gen_tokens_magic_ref dq 'D24GENTK'
    bounded_window_tokens_file db "tests/benchmark_schedule/d24_bounded_window_tokens_i32.bin", 0
    frontier_source_path_ptr dq frontier_parameter_stream_file
    wte_active_seed_ptr dq lm_head_seed_in
    lm_head_active_seed_ptr dq lm_head_seed_in
    resid_lambda_carried db 0
    x0_lambda_carried db 0
    microbatch_train_file db "tests/benchmark_schedule/d24_microbatch_train_corpus_i32.bin", 0
    frontier_backward_parameter_gradient_file db "tests/benchmark_schedule/d24_frontier_backward_parameter_grads_f32.bin", 0
    backward_grad_micro_path db "tests/benchmark_schedule/d24_frontier_backward_parameter_grads_microstep_"
    backward_grad_micro_path_len equ $ - backward_grad_micro_path
    backward_grad_micro_mid db "_rank_"
    backward_grad_micro_mid_len equ $ - backward_grad_micro_mid
    backward_grad_micro_suffix db "_f32.bin", 0
    backward_grad_micro_suffix_len equ $ - backward_grad_micro_suffix
%if D24_INRUNTIME_REDUCE
    ; NB: name intentionally ends in _path and omits "gradient"/"output" so the
    ; build's clear_stale_outputs regex ignores it; the off build never touches
    ; this file, keeping off behavior byte-identical.
    frontier_reduced_grad_emit_path db "tests/benchmark_schedule/d24_frontier_reduced_parameter_grads_f32.bin", 0
%if D24_DP_WORLD > 1
    dp_shm_path db "/dev/shm/dp_allreduce_shm.bin", 0   ; tmpfs (RAM) -- NOT disk-backed
    dp_host_shm_path db "/dev/shm/dp_host_allreduce_shm.bin", 0
%endif
    reduce_scalar_mul_kernel_name db "scalar_mul", 0
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    token_scatter_kernel_name db "token_embedding_scatter_ordered_f32", 0
%endif
    reduce_accum_kernel_name db "accum_add_div_f32", 0
    reduce_scale_accum_kernel_name db "scale_accum_f32", 0
%endif
    train_ce_mean_output_file db "tests/benchmark_schedule/d24_train_ce_loss_mean.bin", 0
%ifdef FUSE_KLOOP_LOSS_TRACE
    kloop_loss_msg db "KLOOP_STEP_CE_x1e6 "
    kloop_loss_msg_len equ $ - kloop_loss_msg
    kloop_loss_scale dd 1000000.0
%endif
    lean_marker_file db "tests/benchmark_schedule/d24_lean_mode.marker", 0
    backward_x0_mean_output_file db "tests/benchmark_schedule/d24_frontier_backward_x0_mean_f32.bin", 0
    transition_scalars_mean_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_mean_f32.bin", 0
    value_stream_samples_mean_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_mean_f32.bin", 0
    lm_head_grad_mean_output_file db "tests/benchmark_schedule/d24_lm_head_weight_grad_mean_f32.bin", 0
    frontier_backward_mlp_output_file db "tests/benchmark_schedule/d24_frontier_backward_mlp_activation_f32.bin", 0
    frontier_backward_mlp_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_mlp_weight_sample_f32.bin", 0
    frontier_backward_mlp_fc_output_file db "tests/benchmark_schedule/d24_frontier_backward_mlp_fc_f32.bin", 0
    frontier_backward_ln2_output_file db "tests/benchmark_schedule/d24_frontier_backward_ln2_f32.bin", 0
    frontier_backward_mlp_fc_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_mlp_fc_weight_sample_f32.bin", 0
    frontier_backward_res1_output_file db "tests/benchmark_schedule/d24_frontier_backward_res1_f32.bin", 0
    frontier_backward_attention_recompute_output_file db "tests/benchmark_schedule/d24_frontier_backward_attention_recompute_f32.bin", 0
    frontier_backward_attention_output_file db "tests/benchmark_schedule/d24_frontier_backward_attention_f32.bin", 0
    frontier_backward_output_weight_file db "tests/benchmark_schedule/d24_frontier_backward_output_weight_sample_f32.bin", 0
    frontier_backward_probs_output_file db "tests/benchmark_schedule/d24_frontier_backward_probs_f32.bin", 0
    frontier_backward_v_output_file db "tests/benchmark_schedule/d24_frontier_backward_v_f32.bin", 0
    frontier_backward_scores_output_file db "tests/benchmark_schedule/d24_frontier_backward_scores_f32.bin", 0
    frontier_backward_q_rotary_output_file db "tests/benchmark_schedule/d24_frontier_backward_q_rotary_f32.bin", 0
    frontier_backward_k_rotary_output_file db "tests/benchmark_schedule/d24_frontier_backward_k_rotary_f32.bin", 0
    frontier_backward_q_projection_output_file db "tests/benchmark_schedule/d24_frontier_backward_q_projection_f32.bin", 0
    frontier_backward_k_projection_output_file db "tests/benchmark_schedule/d24_frontier_backward_k_projection_f32.bin", 0
    frontier_backward_q_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_q_ln1_f32.bin", 0
    frontier_backward_q_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_q_weight_sample_f32.bin", 0
    frontier_backward_k_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_k_ln1_f32.bin", 0
    frontier_backward_k_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_k_weight_sample_f32.bin", 0
    frontier_backward_v_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_v_ln1_f32.bin", 0
    frontier_backward_v_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_v_weight_sample_f32.bin", 0
    frontier_backward_qkv_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_qkv_ln1_f32.bin", 0
    frontier_backward_gate_logits_output_file db "tests/benchmark_schedule/d24_frontier_backward_gate_logits_f32.bin", 0
    frontier_backward_gate_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_gate_ln1_f32.bin", 0
    frontier_backward_gate_weight_output_file db "tests/benchmark_schedule/d24_frontier_backward_gate_weight_f32.bin", 0
    frontier_backward_value_stream_output_file db "tests/benchmark_schedule/d24_frontier_backward_value_stream_f32.bin", 0
    frontier_backward_attention_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_attention_ln1_f32.bin", 0
    frontier_backward_hidden_output_file db "tests/benchmark_schedule/d24_frontier_backward_hidden_f32.bin", 0
    frontier_backward_transition_res2_output_file db "tests/benchmark_schedule/d24_frontier_backward_transition_res2_f32.bin", 0
    frontier_backward_transition_x0_output_file db "tests/benchmark_schedule/d24_frontier_backward_transition_x0_f32.bin", 0
    frontier_backward_transition_scalars_output_file db "tests/benchmark_schedule/d24_frontier_backward_transition_scalars_f32.bin", 0
    frontier_backward_recompute_hidden_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_hidden_f32.bin", 0
    frontier_backward_recompute_ln1_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_ln1_f32.bin", 0
    frontier_backward_recompute_v_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_v_f32.bin", 0
    frontier_backward_recompute_probs_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_probs_f32.bin", 0
    frontier_backward_recompute_q_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_q_f32.bin", 0
    frontier_backward_recompute_q_projected_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_q_projected_f32.bin", 0
    frontier_backward_recompute_k_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_k_f32.bin", 0
    frontier_backward_recompute_scores_output_file db "tests/benchmark_schedule/d24_frontier_backward_recompute_scores_f32.bin", 0
    frontier_backward_row22_hidden_output_file db "tests/benchmark_schedule/d24_frontier_backward_row22_hidden_f32.bin", 0
    frontier_backward_all_transition_scalars_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_transition_scalars_f32.bin", 0
    frontier_backward_x0_output_file db "tests/benchmark_schedule/d24_frontier_backward_x0_f32.bin", 0
    frontier_backward_all_mlp_proj_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_mlp_proj_samples_f32.bin", 0
    frontier_backward_all_mlp_fc_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_mlp_fc_samples_f32.bin", 0
    frontier_backward_all_output_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_output_samples_f32.bin", 0
    frontier_backward_all_q_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_q_samples_f32.bin", 0
    frontier_backward_all_k_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_k_samples_f32.bin", 0
    frontier_backward_all_v_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_v_samples_f32.bin", 0
    frontier_backward_all_gate_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_gate_samples_f32.bin", 0
    frontier_backward_all_value_stream_samples_output_file db "tests/benchmark_schedule/d24_frontier_backward_all_value_stream_samples_f32.bin", 0
    lm_head_logits_output_file db "tests/benchmark_schedule/d24_lm_head_logits_f32.bin", 0
    lm_head_dlogits_output_file db "tests/benchmark_schedule/d24_lm_head_dlogits_f32.bin", 0
    lm_head_dres2_output_file db "tests/benchmark_schedule/d24_lm_head_dres2_f32.bin", 0
    lm_head_weight_grad_sample_output_file db "tests/benchmark_schedule/d24_lm_head_weight_grad_sample_f32.bin", 0
    backward_zero_seed times RMS_PROBE_VALUES dd 0

    softmax_long_register_kernel_name db "attention_softmax_long_register_f32", 0
    softmax_window_stores_kernel_name db "attention_softmax_window_stores_f32", 0
    softmax_window_register_kernel_name db "attention_softmax_window_register_f32", 0
%ifdef D24_BATCHED_TRAINING
    softmax_medium_window_stores_kernel_name db "attention_softmax_medium_window_stores_f32", 0
    softmax_backward_medium_window_stores_kernel_name db "softmax_backward_medium_window_stores_f32", 0
    softmax_window_256_kernel_name db "attention_softmax_window_register_256_f32", 0
    softmax_backward_window_256_kernel_name db "softmax_backward_window_register_256_f32", 0
    softmax_window_512_kernel_name db "attention_softmax_window_register_512_f32", 0
    softmax_backward_window_512_kernel_name db "softmax_backward_window_register_512_f32", 0
%endif

    softmax_backward_long_register_kernel_name db "softmax_backward_long_register_f32", 0

    softmax_backward_mask_long_register_kernel_name db "softmax_backward_mask_long_register_f32", 0
    softmax_backward_window_stores_kernel_name db "softmax_backward_window_stores_f32", 0
    softmax_backward_window_register_kernel_name db "softmax_backward_window_register_f32", 0

    kv_cache_decode_tiled64_kernel_name db "kv_cache_decode_tiled64_ordered_f32", 0

section .bss
    manifest_buf resb MANIFEST_BYTES
    manifest_read_probe resb 1
    frontier_source_path_buf resb MANIFEST_ENTRY_BYTES
    value_stream_carried_seed_ptr resq 1  ; mmap'd: 24 x bounded value-stream slice
    dl_manifest_buf resb DL_MANIFEST_BYTES
    dl_cursor_buf resq 5
    dl_active resb 1
    dl_vocab_size resq 1
    dl_window_size resq 1
    dl_stride resq 1
    dl_cursor resq 1
    dl_stream_len resq 1
    dl_window_len resq 1
    dl_shards resb TS_STATE_BYTES
    microbatch_file_open resb 1
    gen_manifest_buf resq 8
    gen_active resb 1
    gen_replay resb 1
    gen_decode resb 1
    gen_bf16 resb 1
    d_dec_stage resq 1
    d_dec_lm_bf16 resq 1
    gen_prompt_len resq 1
    gen_last_token resq 1
    d_dec_weights resq 1
    d_dec_kv resq 1
    d_dec_rows resq 1
    dec_pos resq 1
    dec_ctx resq 1
    dec_token resq 1
    dec_want_logits resb 1
    dec_mm_a resq 1
    dec_mm_b resq 1
    dec_mm_c resq 1
    dec_mm_k resd 1
    dec_mm_n resd 1
    dec_ptr_a resq 1
    dec_ptr_b resq 1
    dec_ptr_c resq 1
    dec_ptr_d resq 1
    dec_cos_ptr resq 1
    dec_sin_ptr resq 1
    dec_ve_row_off resq 1
    d_dec_resid_lambda resq 1
    d_dec_x0_lambda resq 1
    ; All token-dependent decode inputs share one host-to-device transfer.
    dec_host_inputs resb DEC_INPUT_BYTES
    gen_max_new resq 1
    gen_argmax_vocab resq 1
    gen_count resq 1
    gen_logits_fd resq 1
    gen_sample resb 1
    val_active resb 1
    ce_loss_record resb CE_LOSS_RECORD_BYTES
    ce_loss_scratch resd 2
    val_summary_backup resq SUMMARY_VALUES
    val_window_index resq 1
    val_row_cursor resq 1
    val_ce_sum resd 1
    microbatch_active_row resq 1
    train_microstep resq 1
    dbg_fail_site resq 1     ; FUSE_KLOOP_FAIL_TRACE phase marker
    backward_grad_micro_buf resb 160
    train_microstep_count resq 1
    accum_replay resb 1
    accum_summary_saved resb 1
    train_ce_loss_sum resd 1
    accum_summary_backup resq SUMMARY_VALUES
    adamw_x0_grad_accum resq 1   ; mmap'd (rows-scaled, .bss 2GB diet for larger token_rows)
    adamw_transition_scalar_accum resd BACKWARD_TRANSITION_SCALAR_VALUES
    adamw_value_stream_accum_ptr resq 1   ; mmap'd (rows-scaled, .bss 2GB diet)
%ifdef FUSE_KLOOP
    ; Published immutable device means remain live through the fused AdamW call.
    ; Zero pointers retain the complete host handoff for unsupported/DP paths.
    global runtime_wte_mean_device, runtime_ve_mean_device, runtime_lm_mean_device
    runtime_wte_mean_device resq 1
    runtime_ve_mean_device resq 1
    runtime_lm_mean_device resq 1
%endif
    adamw_lm_head_grad_accum_ptr resq 1   ; mmap'd (201MB fixed)
    gen_top_k resq 1
    gen_temperature resd 1
    gen_rng_state resq 1
    gen_topk_idx resq GEN_TOP_K_MAX
    gen_topk_logit resd GEN_TOP_K_MAX
    gen_topk_weight resd GEN_TOP_K_MAX
    gen_tokens_out resb GEN_TOKENS_HEADER_BYTES + GEN_MAX_TOKENS * 8
    d_gen_tokens resq 1
    d_gen_targets resq 1
    d_gen_embed resq 1
    gen_window_buf resd D24_BOUNDED_TOKEN_ROWS + 1
    ve_table_fd resq 1
    ve_active resb 1
%ifdef TOKEN_EMBEDDINGS
    global ve_table_fd
    global ve_active
%endif
    ve_lookup_rows resq 1
    ve_lookup_buf resq D24_LAYER_COUNT * VE_LOOKUP_FIELDS
    fd resq 1
    frontier_stream_fd resq 1
    backward_gradient_fd resq 1
    frontier_stream_host resq 1
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
%ifdef FUSE_MUON
    ; Phase 3 S3 handoff globals — the fused Muon (muon_fused_entry) reads these.
    global fuse_ctx
    global fuse_module
    global fuse_grad_devptr
    ; The 4 AdamW mean feeds live in THIS process's host memory. The fused AdamW used to read
    ; them back from the files we write (~503MB written + ~503MB read EVERY step, GPU idle) --
    ; export the buffers so it can copy them in-process instead. Byte-identical by construction:
    ; the memcpy source is the exact buffer WRITE_OUTPUT_KEEP_PTR serialises.
    global adamw_x0_grad_accum
    global adamw_transition_scalar_accum
    global adamw_value_stream_accum_ptr
    global adamw_lm_head_grad_accum_ptr
    fuse_ctx resq 1
    fuse_module resq 1
    fuse_grad_devptr resq 1
%endif
%ifdef FUSE_KLOOP
    ; K-step loop: the frontier parameter source held resident on-device in
    ; CHECKPOINT layout. The forward stages matrix params from here (dtod) and the
    ; on-device promote (in the Muon phase) writes updated params back here.
    global d_frontier_source
    global kloop_step
    d_frontier_source resq 1
    kloop_step resq 1
    kloop_init_row resq 1
    ; the head is UNTIED: wte (kind 0) and lm_head (kind 1) share one incbin seed
    ; at init but diverge after step 1. The AdamW phase writes the updated wte
    ; here and the updated lm_head into lm_head_seed_in; wte_active_seed_ptr is
    ; repointed here at loop init.
    global kloop_wte_seed_ptr
    kloop_wte_seed_ptr resq 1             ; mmap'd (201MB fixed)
    global kloop_resident_seed_mode
    kloop_resident_seed_mode resq 1
    kloop_ve_row resq 1                 ; value-embed gather counters (bss:
    kloop_ve_tok resq 1                 ;  cuda calls clobber registers)
    kloop_dump_replay_save resb 1       ; FUSE_KLOOP_DUMP accum_replay save
%ifdef FUSE_PROFILE
    global kloop_prof_last
    kloop_prof_last resq 1
    kloop_prof_ts resq 2
    kloop_prof_char resb 1
    kloop_prof_line resb 48
    kloop_step_last resq 1              ; separate stamp for the full-step wall timer (PS)
    kloop_opt_start resq 1              ; timestamp at optimizer handoff -> PO = reenter - this
%endif
%ifdef BENCHMARK
    alignb 8
    benchmark_step_last resq 1
    benchmark_step_ts resq 2
    benchmark_step_line resb 48
%endif
    kloop_skip_emit resb 1              ; 1 = intermediate step, skip the grad emit
    alignb 8
    kloop_dump_fd resq 1                ; FUSE_KLOOP_DUMP dfs dump fd
%endif
    cu_func resq 1
    cu_func_value_gate resq 1
    cu_func_value_stream resq 1
    cu_func_value_residual_f32 resq 1
    cu_func_value_accum resq 1
    cu_func_value_residual resq 1
    cu_func_rmsnorm resq 1
    cu_func_rmsnorm_warp_rows resq 1
    cu_func_rotary_qk resq 1
    cu_func_rotary_qk_backward resq 1
    cu_func_rotary_qk_pair resq 1
%ifdef FUSE_RACE_QKV_CACHE
    cu_func_rotary_qk_pair_out resq 1
    forward_rotary_q_output_ptr resq 1
    forward_rotary_k_output_ptr resq 1
%endif
    cu_func_rotary_qk_backward_pair resq 1
    cu_func_attention_scores resq 1
    cu_func_attention_scores_tiled resq 1
    cu_func_attention_scores_window_tiled resq 1
    cu_func_attention_scores_mma resq 1
    cu_func_attention_scores_mma_f32qk resq 1
%ifdef D24_BLOCK_DIAG
    cu_func_attention_scores_mma_f32qk_bdiag resq 1
    cu_func_attention_scores_f32_tiled_bdiag resq 1
    cu_func_attention_scores_f32_bdiag resq 1
%endif
    cu_func_gather_rows_f32 resq 1
    d_gather_scratch resq 1
    d_gather_idx resq 1
    kloop_gather_dim resq 1
    kloop_gather_rows resq 1
    kloop_gather_src resq 1
    kloop_gather_dst resq 1
    cu_func_attention_value_register resq 1
    cu_func_attention_colreduce_register resq 1
%ifdef D24_BATCHED_TRAINING
    cu_func_attention_value_pipeline resq 1
    cu_func_attention_colreduce_pipeline resq 1
%endif
    cu_func_attention_value_tiled resq 1
    cu_func_attention_value_mma resq 1
    cu_func_softmax resq 1
    cu_func_attention_value resq 1
    cu_func_kv_cache_append resq 1
    cu_func_kv_cache_decode resq 1
    cu_func_attention_value_backward_probs resq 1
    cu_func_attention_value_backward_probs_tiled resq 1
    cu_func_attention_value_backward_probs_window_tiled resq 1
    cu_func_attention_value_backward_v resq 1
    cu_func_attention_backward_colreduce_tiled resq 1
    cu_func_softmax_backward resq 1
    cu_func_attention_score_mask_backward resq 1
    cu_func_attention_scores_backward_q resq 1
    cu_func_attention_scores_backward_k resq 1
    cu_func_value_residual_gate_backward resq 1
    cu_func_value_residual_backward_ln1 resq 1
    cu_func_value_residual_backward_gate resq 1
    cu_func_value_residual_backward_stream resq 1
    cu_func_matmul_transb resq 1
    cu_func_matmul_transb_row resq 1
    cu_func_matmul_transb_tiled64 resq 1
    cu_func_matmul_transb_tiled128 resq 1
    cu_func_matmul_transb_small resq 1
    cu_func_matmul_transb_async64 resq 1
    cu_func_matmul_transb_async64_reg8x8 resq 1
    cu_func_matmul_transb_async64x32 resq 1
    cu_func_matmul_transb_small16 resq 1
    cu_func_matmul_transb_bf16 resq 1
    cu_func_matmul_transb_mma resq 1
    cu_func_matmul_transb_mma_tiled resq 1
    cu_func_matmul_transb_mma_tiled_f32a resq 1
    cu_func_matmul_transb_mma_tiled_f32both resq 1
    cu_func_f32_to_bf16 resq 1
    cu_func_matmul_transb_backward_a_tile64 resq 1
    cu_func_matmul_transb_backward_a_reg32 resq 1
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    cu_func_matmul_transb_backward_a_reg32_relu resq 1
    backward_mlp_derivative_fused resq 1
%endif
    cu_func_matmul_transb_backward_a_reg8 resq 1
    cu_func_matmul_transb_backward_a_tile16 resq 1
    cu_func_matmul_transb_backward_a_tile32 resq 1
    cu_func_matmul_transb_backward_a resq 1
    cu_func_matmul_transb_backward_b_tile64 resq 1
    cu_func_matmul_transb_backward_b_tile64_reduce resq 1
    cu_func_matmul_transb_backward_b_tile16 resq 1
    cu_func_matmul_transb_backward_b_tile16_reduce resq 1
    cu_func_matmul_transb_backward_b_tile32 resq 1
    cu_func_matmul_transb_backward_b_tile32_long resq 1
    cu_func_matmul_transb_backward_b_tile64_reg32 resq 1
    cu_func_matmul_transb_backward_b_tile32_reduce resq 1
    cu_func_matmul_transb_backward_b_tile32_long_reduce resq 1
    cu_func_matmul_transb_backward_b_tile64_reg32_reduce resq 1
    cu_func_matmul_transb_backward_b resq 1
    cu_func_matmul_transb_backward_a_tiled64 resq 1
    cu_func_matmul_transb_backward_b_tiled64 resq 1
    cu_func_matmul_transb_mma_backward_a resq 1
    cu_func_matmul_transb_mma_backward_a_f32a resq 1
    cu_func_matmul_transb_mma_backward_b resq 1
    cu_func_matmul_transb_mma_backward_b_f32both resq 1
    cu_func_ce_grad resq 1
    cu_func_ce_loss_rows resq 1
%ifdef FUSE_RACE_REGISTER_CE
    cu_func_ce_loss_grad resq 1
%endif
    cu_func_relu_squared resq 1
%ifdef D24_BF16_ACT
    cu_func_relu_squared_out_bf16 resq 1
%endif
%ifdef D24_BF16_ACT
    cu_func_attention_value_tiled_bf16in resq 1
    cu_func_attention_backward_colreduce_tiled_bf16in resq 1
%endif
    cu_func_relu_squared_backward resq 1
    cu_func_rmsnorm_backward resq 1
    cu_func_rmsnorm_backward_residual resq 1
    cu_func_rmsnorm_backward_residual_warp_rows resq 1
    cu_func_residual_rmsnorm resq 1
    cu_func_residual_rmsnorm_warp_rows resq 1
    cu_func_softmax_backward_mask resq 1
    cu_func_residual_add resq 1
    cu_func_interlayer_blend resq 1
    cu_func_interlayer_blend_backward resq 1
    cu_func_interlayer_blend_scalar_backward resq 1
    cu_func_interlayer_blend_backward_prepare resq 1
    cu_func_interlayer_blend_scalar_prepared resq 1
    cu_func_microbatch resq 1
    cu_func_embedding_batch resq 1
    d_ptrs resq TOTAL_PTR_SLOTS
    layer_forward_plan_in resq (ALL_LAYER_FORWARD_PLAN_ROWS * LAYER_FORWARD_PLAN_FIELDS)
    real_slots resq TOTAL_PTR_SLOTS
    active_policy_offset resq 1
    d_rotary_cos resq 1
    d_rotary_sin resq 1
    d_attention_scores resq 1
    d_attention_probs resq 1
    d_kv_k_cache resq 1
    d_kv_v_cache resq 1
    d_kv_q_token resq 1
    d_kv_decode_out resq 1
    d_frontier_norm resq 1
%ifdef FUSE_RACE_HIDDEN_CACHE
    d_forward_hidden_cache resq 1
%if (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES) > (64 * 1024 * 1024)
    hidden_cache_free_bytes resq 1
    hidden_cache_total_bytes resq 1
%endif
%endif
%ifdef FUSE_RACE_ACTIVATION_CACHE
    d_attention_probs_owned resq 1
    cu_func_copy_block_activations resq 1
    cu_func_copy_cached_slices resq 1
    activation_cache_copy_ptrs resq 8
    activation_cache_copy_counts resq 2
    d_forward_activation_cache resq 1
%if (FORWARD_RESIDENCY_ROWS * ACTIVATION_CACHE_LAYER_BYTES) > (1024 * 1024 * 1024)
    activation_cache_free_bytes resq 1
    activation_cache_total_bytes resq 1
%endif
    forward_activation_snapshot_active resq 1
    forward_mlp_res1_ptr resq 1
    forward_mlp_ln2_ptr resq 1
    forward_mlp_preactivation_ptr resq 1
    forward_mlp_activated_ptr resq 1
    forward_mlp_activation_fused resq 1
    cu_func_matmul_transb_async64_reg8x8_relu resq 1
%endif
    d_transition_resid resq 1
    d_transition_x0 resq 1
    d_backward_res2 resq 1
    d_backward_mlp_activation resq 1
    d_backward_mlp_weight resq 1
    d_backward_ln2 resq 1
    d_backward_mlp_fc_weight resq 1
    d_backward_attention resq 1
    d_backward_output_weight resq 1
    d_backward_probs resq 1
    d_backward_v resq 1
    d_backward_q resq 1
    d_backward_k resq 1
    d_backward_ln1 resq 1
    d_backward_projection_temp resq 1
    d_backward_projection_weight resq 1
    d_backward_gate_logits resq 1
    d_backward_gate_ln1 resq 1
    d_backward_gate_weight resq 1
    d_backward_value_stream resq 1
    d_backward_transition_res2 resq 1
    d_backward_transition_x0 resq 1
    d_backward_transition_scalars resq 1
    d_backward_x0_accum resq 1
%ifdef FUSE_RACE
    d_value_stream_seed_table resq 1
    d_interlayer_x0_seed resq 1
    d_resid_lambda_seed resq 1
    d_x0_lambda_seed resq 1
%endif
%ifdef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
    d_value_stream_accum resq 1
    value_stream_accum_dst_ptr resq 1
    value_stream_accum_divisor resq 1
    value_stream_accum_value_count resq 1
%endif
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
    d_transition_scalar_accum resq 1
    transition_scalar_accum_dst_ptr resq 1
    transition_scalar_accum_divisor resq 1
    transition_scalar_accum_value_count resq 1
%endif
    d_lm_head_weight resq 1
    d_lm_head_logits resq 1
    d_lm_head_weight_bf16 resq 1
    d_lm_head_res2_bf16 resq 1
    d_frontier_proj_weight_bf16 resq 1
    d_frontier_proj_ln1_bf16 resq 1
    d_frontier_score_q_bf16 resq 1
    proj_weight_mirror resq (D24_LAYER_COUNT * 3)
    proj_weight_mirror_gen resq (D24_LAYER_COUNT * 3)
    proj_wmirror_slot resq 1
    attnout_weight_mirror resq D24_LAYER_COUNT
    attnout_weight_mirror_gen resq D24_LAYER_COUNT
    fc_weight_mirror resq D24_LAYER_COUNT
    fc_weight_mirror_gen resq D24_LAYER_COUNT
    mlpproj_weight_mirror resq D24_LAYER_COUNT
    mlpproj_weight_mirror_gen resq D24_LAYER_COUNT
    d_frontier_score_k_bf16 resq 1
    frontier_score_qk_count resq 1
    frontier_proj_weight_count resq 1
    frontier_proj_ln1_count resq 1
    d_lm_head_dlogits resq 1
    d_lm_head_dres2 resq 1
    d_lm_head_grad resq 1
    d_lm_head_targets resq 1
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    d_lm_head_grad_accum resq 1
%endif
    d_microbatch_slice resq 1
    d_embedding_wte resq 1
    d_embedding_pos resq 1
    d_embedding_projection_weight resq 1
    microbatch_fd resq 1
    microbatch_base_step resd 1
    microbatch_batch_size resd 1
    microbatch_seq_len resd 1
    microbatch_split_offset resd 1
    embedding_batch_size resd 1
    embedding_seq_len resd 1
    embedding_hidden_dim resd 1
    embedding_norm_token_rows resd 1
    embedding_norm_row_stride resd 1
    embedding_norm_epsilon_bits resd 1
    embedding_q_token_rows resd 1
    lm_head_logit_out_ptr resq 1          ; mmap'd (rows x vocab)
    lm_head_grad_out_ptr resq 1           ; mmap'd (201MB fixed)
    d_frontier_probe_src resq 1
    d_frontier_probe_dst resq 1
    forward_loop_index resq 1
    forward_projection_frontier_mode resq 1
    forward_value_count resq 1
    frontier_stream_index resq 1
    backward_forward_index resq 1
    backward_forward_plan_offset resq 1
    backward_residency_offset resq 1
    backward_reverse_ordinal resq 1
    backward_plan_offset resq 1
    forward_recompute_mode resq 1
    kv_append_index resq 1
    kv_context_len resq 1
    kv_source_start resq 1
    kv_score_scale_bits resq 1
    bdiag_subseq_len resq 1
    kv_k_token_ptr resq 1
    kv_v_token_ptr resq 1
    kv_q_token_ptr resq 1
    backward_replay_mode resq 1
    backward_replay_target resq 1
    backward_replay_index resq 1
    backward_reverse_current resq 1
    backward_transition_predecessor resq 1
    suppress_output resq 1
    lean_mode resb 1
    backward_summary_backup resq SUMMARY_VALUES
    terminal_summary_backup resq SUMMARY_VALUES
    backward_transition_scalar_host resd BACKWARD_TRANSITION_SCALAR_VALUES
    backward_persisted_parameter_rows resq 1
    backward_persisted_parameter_bytes resq 1
    backward_all_mlp_fc_samples_ptr resq 1  ; mmap'd (rows-scaled)
%ifndef FUSE_RACE
    ; Diagnostic row samples. RACE gates every store and file write of these, so
    ; the buffers are dead there — and they dominate the .bss growth with token
    ; rows (1.18MB/row), which is what used to cap the linkable width. Keeping
    ; them out of RACE builds is what makes the full 2048-token context link.
    backward_all_mlp_proj_samples resd (FORWARD_RESIDENCY_ROWS * MLP_WEIGHT_SAMPLE_VALUES)
    backward_all_output_samples resd (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_VALUES)
    backward_all_q_samples resd (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_VALUES)
    backward_all_k_samples resd (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_VALUES)
    backward_all_v_samples resd (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_VALUES)
    backward_all_gate_samples resd (FORWARD_RESIDENCY_ROWS * BACKWARD_GATE_SAMPLE_VALUES)
%endif
    backward_all_value_stream_samples_ptr resq 1  ; mmap'd (rows-scaled)
    frontier_ptrs resq 10
%ifdef FUSE_RACE
    ; owned allocation addresses behind frontier_ptrs: backward direct binding
    ; swaps read-only weight slots to d_frontier_source slices, so the owned
    ; pointers must survive for restores and the cleanup frees
    frontier_owned_ptrs resq 10
    ; dedicated backward-recompute activation buffers (see BW_ACTn defines)
    d_race_act0 resq 1
    d_race_act1 resq 1
    d_race_act2 resq 1
    d_race_act3 resq 1
    d_race_act4 resq 1
    d_race_act5 resq 1
%endif
    kernel_args resq 16 ; paired rotary backward needs thirteen arguments
%if D24_INRUNTIME_REDUCE
    ; Phase 3 S1 in-runtime gradient reduction state (resident across passes)
    cu_func_scalar_mul resq 1
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cu_func_token_scatter resq 1
    d_token_accum resq 1
    d_token_map resq 1
    token_accum_attempted resq 1
    token_scatter_dst resq 1
    token_scatter_src resq 1
    token_scatter_dim resq 1
    token_scatter_vocab resq 1
    token_map_host resd (D24_VOCAB_SIZE + D24_BOUNDED_TOKEN_ROWS)
%endif
    cu_func_accum resq 1
    cu_func_scale_accum resq 1
    d_reduced resq 1            ; main accumulator (ordinals 0..N-2), full grad size
    d_reduced_anchor resq 1     ; bounded deferred contribution; freed before optimizer
    h_reduced_anchor resq 1     ; HOST-staged anchor (microstep-0 deferred contribution)
    d_reduce_scratch resq 1     ; scaled-slice scratch (>= largest param row bytes)
    reduce_total_bytes resq 1   ; full reduced-grad byte span (max off+bytecount)
    reduce_fd resq 1
    reduce_grad_ptr resq 1      ; device grad ptr value for scalar_mul (by ref)
    fused_backward_reduce resq 1
    fused_backward_reduce_ptr resq 1
    reduce_dst_base resq 1      ; d_reduced or d_reduced_anchor base devptr
    reduce_dst_offset resq 1    ; checkpoint byte offset within the reduced buffer
    reduce_dst_ptr resq 1       ; dst_base + offset (by ref for accum kernel)
    reduce_scale_bits resq 1    ; current pass contribution scale (f32 bits, by ref)
    reduce_divisor resq 1       ; current pass divisor (u32, by ref)
    reduce_value_count resq 1   ; current slice value count (u32, by ref) + grid N
%if D24_DP_WORLD > 1
    dp_shm_fd resq 1
    dp_shm_ptr resq 1           ; MAP_SHARED base: [count u64 | sense u64 | pad] + slots
    dp_bar_sense resq 1         ; this process's local sense (sense-reversing barrier)
    dp_slot_bytes resq 1        ; per-rank slot span = reduce_total_bytes
    dp_recv resq 1              ; full-grad device recv buffer for the bulk accum
    dp_recv2 resq 1             ; WORLD>2: 2nd recv, DtoD-copy target for peers 2..N-1 (copy-engine
                                ; fast, then LOCAL accum -- avoids the ~40x-slower kernel-P2P reads)
    dp_ipc_handle resb 64       ; this rank's CUipcMemHandle for d_reduced
    dp_peer_ptr resq 1          ; opened peer d_reduced devptr (over P2P)
    ; ring all-reduce (D24_DP_RING) scratch: chunk geometry + step/chunk counters
    dp_total_floats resq 1
    dp_chunk_floats resq 1
    dp_ring_s resq 1
    dp_ring_c resq 1
    dp_chunk_off_floats resq 1
    dp_chunk_count_floats resq 1
    dp_host_shm_fd resq 1
    dp_host_shm_ptr resq 1      ; MAP_SHARED shm for the host-buffer (AdamW-mean) all-reduce
    dp_host_bar_sense resq 1
    dp_row_off resq 1
    dp_row_bytes resq 1
    dp_rank_iter resq 1
%endif
%endif
; the attention score/probability probes are quadratic in the bounded token
; rows, so at full-sequence widths they dominate the MLP-sized probes
%ifdef D24_BATCHED_TRAINING
%define SCORE_PROBE_MAX_VALUES (D24_BATCH_SIZE * D24_SEQ_LEN * D24_SEQ_LEN * D24_HEAD_COUNT)
%else
%define SCORE_PROBE_MAX_VALUES (D24_BOUNDED_TOKEN_ROWS * D24_BOUNDED_TOKEN_ROWS * D24_HEAD_COUNT)
%endif
%if SCORE_PROBE_MAX_VALUES > MLP_PROBE_VALUES
%define PROBE_OUT_VALUES SCORE_PROBE_MAX_VALUES
%else
%define PROBE_OUT_VALUES MLP_PROBE_VALUES
%endif
    probe_out resd PROBE_OUT_VALUES
    microbatch_frontier_seed_host resq 1   ; mmap'd (rows-scaled, .bss 2GB diet)
    d_replay_embedding_seed resq 1        ; borrowed from the live replay workspace
    backward_mlp_preactivation_ptr resq 1 ; read-only FC input for the derivative
    backward_mlp_res1_ptr resq 1
    backward_mlp_ln2_ptr resq 1
    backward_mlp_activated_ptr resq 1
    backward_attention_ln1_ptr resq 1
    backward_attention_value_ptr resq 1
    backward_attention_output_ptr resq 1
    backward_attention_q_rotary_ptr resq 1
    backward_attention_k_rotary_ptr resq 1
    backward_attention_q_projection_ptr resq 1
    backward_attention_k_projection_ptr resq 1
%ifdef FUSE_RACE_FORWARD_GRAPH
    frontier_forward_graph resq 1
    frontier_forward_graph_active resq 1
    frontier_graph_summary_backup resq SUMMARY_VALUES
%endif
    microbatch_host resb MICRO_SLICE_BYTES
    embedding_pos_zero resd D24_POS_VALUES
    summary_buf resq SUMMARY_VALUES

    cu_func_softmax_long_register resq 1
    cu_func_softmax_window_stores resq 1
    cu_func_softmax_window_register resq 1
%ifdef D24_BATCHED_TRAINING
    cu_func_softmax_medium_window_stores resq 1
    cu_func_softmax_backward_medium_window_stores resq 1
    cu_func_softmax_window_256 resq 1
    cu_func_softmax_backward_window_256 resq 1
    cu_func_softmax_window_512 resq 1
    cu_func_softmax_backward_window_512 resq 1
%endif

    cu_func_softmax_backward_long_register resq 1

    cu_func_softmax_backward_mask_long_register resq 1
    cu_func_softmax_backward_window_stores resq 1
    cu_func_softmax_backward_window_register resq 1

    cu_func_kv_cache_decode_tiled64 resq 1

section .text
global _start
%ifdef FUSE_RACE
cuda_ctx_synchronize_race_skip:
    ret
%endif
%if D24_DP_WORLD > 1
; ---- data-parallel host-staged all-reduce of the reduced gradient (NO NCCL) ----
%define DP_SLOTS_OFF 4096          ; barrier lives in [0,4096): count@0, sense@8
; Ring all-reduce (reduce-scatter + all-gather). The default all-to-all has every rank read every
; peer's FULL gradient => O(N^2) fabric traffic (N=4: 4 ranks x 3 peers x 2.9GB = 34.8GB), which
; COLLAPSES the shared PCIe/UPI fabric: an isolated pair does 13 GB/s but 4 concurrent ranks get
; 0.5-1.8 GB/s (measured, tests/test_ipc_bw x4) -> the 16s 4-GPU all-reduce. The ring moves only
; 2*(N-1)/N * D per rank = O(N) total (17.4GB at N=4) and is bandwidth-optimal. Gated OFF until it
; passes the frontier gate; N=2 is traffic-equivalent to all-to-all so the win is N>2 (and it is THE
; portable structural win on any machine with more GPUs).
%ifndef D24_DP_RING
%define D24_DP_RING 0
%endif
%define DP_LEFT_RANK ((D24_DP_RANK + D24_DP_WORLD - 1) % D24_DP_WORLD)
%define DP_HANDLES_OFF 128         ; IPC path: 64-byte CUipcMemHandle per rank at 128 + rank*64
%define DP_SHM_BYTES (DP_HANDLES_OFF + D24_DP_WORLD * 64)
; host-buffer all-reduce (the 4 AdamW mean feeds, already in host mem): a separate shm with a
; per-rank data slot sized for the largest buffer (lm_head ~200MB), summed on the CPU.
%define DP_HOST_SLOTS_OFF 4096
; The slot must hold the LARGEST of the 4 AdamW mean feeds so the rep-movsb into it never
; overruns. At full context (bounded=2048) value_stream = FORWARD_RESIDENCY_ROWS*RMS_PROBE_BYTES
; = 288MB and wins; at smoke sizes lm_head wins. A fixed 256MB here SIGSEGV'd rank-1 (last slot)
; once value_stream hit 288MB -- size to the compile-time max instead.
%define DP_HOST_VALUE_STREAM_BYTES (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES)
%if DP_HOST_VALUE_STREAM_BYTES > LM_HEAD_SAMPLE_BYTES
%define DP_HOST_SLOT_BYTES DP_HOST_VALUE_STREAM_BYTES
%else
%define DP_HOST_SLOT_BYTES LM_HEAD_SAMPLE_BYTES
%endif
%define DP_HOST_SHM_BYTES (DP_HOST_SLOTS_OFF + D24_DP_WORLD * DP_HOST_SLOT_BYTES)
%ifdef D24_DP_TRACE
; dp_trace: write the single char in dil to stderr (fd 2). Stack-buffered (no bss),
; saves every reg the callers rely on. Debug-only: gated behind D24_DP_TRACE.
dp_trace:
    push rax
    push rcx
    push r11
    push rsi
    push rdi
    push rdx
    movzx rax, dil
    push rax                       ; 1-byte buffer on the stack
    mov rax, 1                     ; sys_write
    mov rdi, 2                     ; stderr
    mov rsi, rsp
    mov rdx, 1
    syscall
    add rsp, 8
    pop rdx
    pop rdi
    pop rsi
    pop r11
    pop rcx
    pop rax
    ret
%endif
; sense-reversing barrier over D24_DP_WORLD processes sharing dp_shm_ptr.
dp_barrier:
    mov rax, [dp_bar_sense]
    xor rax, 1
    mov [dp_bar_sense], rax        ; flip this process's local sense
    mov r11, [dp_shm_ptr]          ; r11 (caller-saved) -- do NOT clobber callee-saved rbx
    mov rcx, 1
    lock xadd [r11], rcx           ; rcx = old count; [count] += 1
    inc rcx                        ; = new count
    cmp rcx, D24_DP_WORLD
    jne .dpb_wait
    mov qword [r11], 0             ; last arriver resets the count
    mov rax, [dp_bar_sense]
    mov [r11 + 8], rax             ; ...and publishes the new sense (release)
    ret
.dpb_wait:
    mov rax, [dp_bar_sense]
.dpb_spin:
    mov rdx, [r11 + 8]
    cmp rdx, rax
    je .dpb_done
    pause
    jmp .dpb_spin
.dpb_done:
    ret
; sense-reversing barrier over the HOST-allreduce shm (separate counters from dp_barrier).
dp_host_barrier:
    mov rax, [dp_host_bar_sense]
    xor rax, 1
    mov [dp_host_bar_sense], rax
    mov r11, [dp_host_shm_ptr]     ; r11 (caller-saved), not callee-saved rbx
    mov rcx, 1
    lock xadd [r11], rcx
    inc rcx
    cmp rcx, D24_DP_WORLD
    jne .dhb_wait
    mov qword [r11], 0
    mov rax, [dp_host_bar_sense]
    mov [r11 + 8], rax
    ret
.dhb_wait:
    mov rax, [dp_host_bar_sense]
.dhb_spin:
    mov rdx, [r11 + 8]
    cmp rdx, rax
    je .dhb_done
    pause
    jmp .dhb_spin
.dhb_done:
    ret
; dp_host_allreduce(host_ptr=rdi, bytes=rsi): sum a HOST buffer across DP ranks, in place.
; Used for the 4 AdamW mean feeds (already host mem after their dtoh). Copy to my shm slot,
; barrier, add every other rank's slot into host_ptr (CPU float add). bytes multiple of 4.
dp_host_allreduce:
    push r12
    push r13
    push r14
    mov r12, rdi                   ; host_ptr
    mov r13, rsi                   ; bytes
    DP_MARK '('
    cmp qword [dp_host_shm_ptr], 0
    jne .dha_ready
    mov rdi, dp_host_shm_path
    mov rsi, 2                     ; O_RDWR
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [dp_host_shm_fd], rax
    ; guarantee the shm is >= DP_HOST_SHM_BYTES before mapping it (the launcher may under-size
    ; it; ftruncate is idempotent across ranks and zero-fills any growth). Authoritative sizing
    ; lives here so a wrong launcher constant can't reintroduce the slot-overrun SIGSEGV.
    mov rdi, [dp_host_shm_fd]
    mov rsi, DP_HOST_SHM_BYTES
    call sys_ftruncate
    xor rdi, rdi
    mov rsi, DP_HOST_SHM_BYTES
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, 1                     ; MAP_SHARED
    mov r8, [dp_host_shm_fd]
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    mov [dp_host_shm_ptr], rax
.dha_ready:
    DP_MARK 'm'
    ; memcpy host_ptr[0..bytes] -> my slot
    mov rdi, [dp_host_shm_ptr]
    add rdi, DP_HOST_SLOTS_OFF
    mov rax, D24_DP_RANK
    imul rax, DP_HOST_SLOT_BYTES
    add rdi, rax
    mov rsi, r12
    mov rcx, r13
    cld
    rep movsb
    DP_MARK 'c'
    call dp_host_barrier
    DP_MARK 'B'
    ; add each other rank's slot into host_ptr (float add)
    xor r14, r14
.dha_rank:
    cmp r14, D24_DP_WORLD
    jge .dha_rank_done
    cmp r14, D24_DP_RANK
    je .dha_rank_next
    mov rsi, [dp_host_shm_ptr]
    add rsi, DP_HOST_SLOTS_OFF
    mov rax, r14
    imul rax, DP_HOST_SLOT_BYTES
    add rsi, rax                   ; slot[r]
    mov rdi, r12                   ; dst = host_ptr
    mov rcx, r13
    shr rcx, 2                     ; float count
.dha_add:
    test rcx, rcx
    jz .dha_add_done
    movss xmm0, [rdi]
    addss xmm0, [rsi]
    movss [rdi], xmm0
    add rdi, 4
    add rsi, 4
    dec rcx
    jmp .dha_add
.dha_add_done:
.dha_rank_next:
    inc r14
    jmp .dha_rank
.dha_rank_done:
    DP_MARK 's'
    call dp_host_barrier
    DP_MARK ')'
    pop r14
    pop r13
    pop r12
    ret
%if D24_DP_RING
; ---- ring all-reduce helpers (chunk c of N; chunk_floats = ceil(total_floats/N)) ----
; dp_ring_chunk_geom: dp_ring_c -> dp_chunk_off_floats + dp_chunk_count_floats (count clamped to
; the tail so a non-multiple total is exact; count 0 => the step is a no-op).
dp_ring_chunk_geom:
    mov rax, [dp_ring_c]
    imul rax, [dp_chunk_floats]
    mov [dp_chunk_off_floats], rax
    mov rcx, [dp_total_floats]
    sub rcx, rax                   ; remaining floats after the offset
    jle .drcg_zero
    cmp rcx, [dp_chunk_floats]
    jbe .drcg_have
    mov rcx, [dp_chunk_floats]
.drcg_have:
    mov [dp_chunk_count_floats], rcx
    ret
.drcg_zero:
    mov qword [dp_chunk_count_floats], 0
    ret
; dp_ring_open_left: open the LEFT neighbour's d_reduced IPC handle -> dp_peer_ptr. Per-step
; open/close (matching the verified all-to-all pattern -- caching the mapping across steps was
; tested twice and corrupts the P2P read).
dp_ring_open_left:
    lea rdi, [dp_peer_ptr]
    mov rsi, [dp_shm_ptr]
    add rsi, DP_HANDLES_OFF
    mov rax, DP_LEFT_RANK
    shl rax, 6
    add rsi, rax
    mov rdx, 1                     ; CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    call cuda_ipc_open_mem_handle
    ret
; dp_ring_pull_accum: reduce-scatter step -- pull LEFT's chunk c into dp_recv[c], then
; d_reduced[c] += dp_recv[c] (accum kernel over the chunk only).
dp_ring_pull_accum:
    call dp_ring_chunk_geom
    cmp qword [dp_chunk_count_floats], 0
    je .drpa_done
    call dp_ring_open_left
    mov rax, [dp_chunk_off_floats]
    shl rax, 2                     ; offset bytes
    mov rdi, [dp_recv]
    add rdi, rax
    mov rsi, [dp_peer_ptr]
    add rsi, rax
    mov rdx, [dp_chunk_count_floats]
    shl rdx, 2
    call cuda_memcpy_dtod          ; dp_recv[c] <- LEFT.d_reduced[c] (P2P copy engine)
    mov rdi, [dp_peer_ptr]
    call cuda_ipc_close_mem_handle
    mov rcx, [dp_chunk_off_floats]
    shl rcx, 2
    mov rax, [d_reduced]
    add rax, rcx
    mov [reduce_dst_ptr], rax
    mov rax, [dp_recv]
    add rax, rcx
    mov [reduce_grad_ptr], rax
    mov qword [reduce_divisor], 1
    mov rax, [dp_chunk_count_floats]
    mov [reduce_value_count], rax
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_accum
.drpa_done:
    ret
; dp_ring_pull_copy: all-gather step -- pull LEFT's (already fully-reduced) chunk c straight
; into d_reduced[c], overwriting.
dp_ring_pull_copy:
    call dp_ring_chunk_geom
    cmp qword [dp_chunk_count_floats], 0
    je .drpc_done
    call dp_ring_open_left
    mov rax, [dp_chunk_off_floats]
    shl rax, 2
    mov rdi, [d_reduced]
    add rdi, rax
    mov rsi, [dp_peer_ptr]
    add rsi, rax
    mov rdx, [dp_chunk_count_floats]
    shl rdx, 2
    call cuda_memcpy_dtod          ; d_reduced[c] <- LEFT.d_reduced[c]
    mov rdi, [dp_peer_ptr]
    call cuda_ipc_close_mem_handle
.drpc_done:
    ret
%endif
; Sum this rank's local partial d_reduced across all DP ranks, in place. Called at the
; reduce finalize (d_reduced = local partial, d_reduce_scratch alive). dtoh each row to
; the shared slot, barrier, then accumulate every other rank's slot rows into d_reduced.
dp_allreduce:
    cmp qword [dp_shm_ptr], 0
    jne .dpa_ready
    mov rax, [reduce_total_bytes]
    mov [dp_slot_bytes], rax
    mov rdi, dp_shm_path
    mov rsi, 2                     ; O_RDWR
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [dp_shm_fd], rax
    mov rsi, DP_SHM_BYTES          ; small: sense barrier + 64B IPC handle per rank
    xor rdi, rdi
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, 1                     ; MAP_SHARED
    mov r8, [dp_shm_fd]
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    mov [dp_shm_ptr], rax
.dpa_ready:
    ; full-grad device recv buffer, resident across K steps (peer d_reduced lands here
    ; via P2P DtoD). No per-step 2.9GB alloc/free (context-wide drain).
    cmp qword [dp_recv], 0
    jne .dpa_recv_ready
    lea rdi, [dp_recv]
    mov rsi, [reduce_total_bytes]
    call cuda_mem_alloc
%if D24_DP_WORLD > 2
    ; WORLD>2 needs a 2nd resident recv so each extra peer is a fast copy-engine DtoD into
    ; dp_recv2 followed by a LOCAL accum (dp_recv += dp_recv2), instead of a kernel reading the
    ; peer over P2P (which is ~40x slower: PW was 11-16s for 3 peers vs 0.25s for 1).
    lea rdi, [dp_recv2]
    mov rsi, [reduce_total_bytes]
    call cuda_mem_alloc
%endif
.dpa_recv_ready:
    ; phase A: export d_reduced's CUipcMemHandle -> this rank's shm handle slot. IPC P2P
    ; (device-to-device) replaces the host-staged copies that ran at ~0.5GB/s (~15s/step).
    lea rdi, [dp_ipc_handle]
    mov rsi, [d_reduced]
    call cuda_ipc_get_mem_handle
    mov rdi, [dp_shm_ptr]
    add rdi, DP_HANDLES_OFF
    mov rax, D24_DP_RANK
    shl rax, 6                     ; *64
    add rdi, rax
    lea rsi, [dp_ipc_handle]
    xor rcx, rcx
.dpa_cph:
    mov rax, [rsi + rcx*8]
    mov [rdi + rcx*8], rax
    inc rcx
    cmp rcx, 8
    jl .dpa_cph
    ; fence this rank's d_reduced (anchor-merge) kernels before the peer reads it over
    ; P2P -- RACE builds no-op cuda_ctx_synchronize, so use the forced sync here.
    call cuda_ctx_sync_force
%ifdef FUSE_PROFILE
    mov dil, 'Y'                   ; PY = IPC handle exported + local d_reduced fenced
    call kloop_prof_mark
%endif
    call dp_barrier
%ifdef FUSE_PROFILE
    mov dil, 'X'                   ; PX = barrier passed (all handles published)
    call kloop_prof_mark
%endif
%if D24_DP_RING
    ; ================= RING all-reduce: reduce-scatter (N-1 steps) then all-gather (N-1) =========
    ; Everyone pulls only from their LEFT neighbour, one chunk per step, so total fabric traffic is
    ; 2*(N-1)/N*D per rank (O(N)) instead of the all-to-all (N-1)*D (O(N^2)) that collapses the
    ; shared fabric. At reduce-scatter step s rank r accumulates chunk (r-s-1) mod N; after N-1 steps
    ; rank r owns the FULLY reduced chunk (r+1) mod N. All-gather step s then pulls chunk (r-s) mod N
    ; from the left, which that rank already finalised. A barrier between steps orders the pulls, and
    ; at every step the chunk I WRITE differs from the chunk my RIGHT neighbour READS (no race).
    mov rax, [reduce_total_bytes]
    shr rax, 2
    mov [dp_total_floats], rax
    add rax, D24_DP_WORLD - 1      ; chunk_floats = ceil(total_floats / N)
    xor rdx, rdx
    mov rcx, D24_DP_WORLD
    div rcx
    mov [dp_chunk_floats], rax
    mov qword [dp_ring_s], 0
.dpa_rs_step:
    cmp qword [dp_ring_s], D24_DP_WORLD - 1
    jge .dpa_rs_done
    mov rax, D24_DP_RANK + 2 * D24_DP_WORLD
    sub rax, [dp_ring_s]
    dec rax                        ; c = (rank - s - 1) mod N
    xor rdx, rdx
    mov rcx, D24_DP_WORLD
    div rcx
    mov [dp_ring_c], rdx
    call dp_ring_pull_accum
    call cuda_ctx_sync_force       ; my pull+accum for this chunk is complete
    call dp_barrier                ; ...before anyone advances (left must finish MY next chunk)
    inc qword [dp_ring_s]
    jmp .dpa_rs_step
.dpa_rs_done:
%ifdef FUSE_PROFILE
    mov dil, 'W'                   ; PW = reduce-scatter done
    call kloop_prof_mark
%endif
    mov qword [dp_ring_s], 0
.dpa_ag_step:
    cmp qword [dp_ring_s], D24_DP_WORLD - 1
    jge .dpa_ag_done
    mov rax, D24_DP_RANK + 2 * D24_DP_WORLD
    sub rax, [dp_ring_s]           ; c = (rank - s) mod N
    xor rdx, rdx
    mov rcx, D24_DP_WORLD
    div rcx
    mov [dp_ring_c], rdx
    call dp_ring_pull_copy
    call cuda_ctx_sync_force
    call dp_barrier
    inc qword [dp_ring_s]
    jmp .dpa_ag_step
.dpa_ag_done:
%ifdef FUSE_PROFILE
    mov dil, 'U'                   ; PU = all-gather done (d_reduced now holds the full sum)
    call kloop_prof_mark
%endif
    jmp .dpa_rank_done
%else
    ; phase B READ: SUM every peer's d_reduced into dp_recv (WORLD-generic). Do NOT write
    ; d_reduced yet -- a peer is concurrently reading THIS rank's d_reduced over P2P, so touching
    ; it now would corrupt the peer's read (that was the 14% error). First peer: DtoD copy into
    ; dp_recv (copy-engine, synchronous). Each subsequent peer: dp_recv += peer via cu_func_accum
    ; reading the IPC-mapped peer directly over P2P (no 2nd full buffer). WORLD=2 => one peer =>
    ; just the DtoD copy (byte-identical to the verified path). The open/close stays per-step (the
    ; close has a sync side effect the read depends on; caching it broke the gate + gave no win --
    ; the "9s all-reduce" was the verification RE-EMIT, not the ~0.25s/2.9GB P2P DtoD).
    xor r14, r14
    xor r15, r15                   ; peers summed so far (0 => first peer copies, rest accumulate)
.dpa_rank:
    cmp r14, D24_DP_WORLD
    jge .dpa_reads_done
    cmp r14, D24_DP_RANK
    je .dpa_read_next
    lea rdi, [dp_peer_ptr]
    mov rsi, [dp_shm_ptr]
    add rsi, DP_HANDLES_OFF
    mov rax, r14
    shl rax, 6
    add rsi, rax                   ; &shm handle[r]
    mov rdx, 1                     ; CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    call cuda_ipc_open_mem_handle
    test r15, r15
    jnz .dpa_accum_peer
    mov rdi, [dp_recv]
    mov rsi, [dp_peer_ptr]
    mov rdx, [reduce_total_bytes]
    call cuda_memcpy_dtod          ; first peer: dp_recv <- peer d_reduced (P2P copy, synchronous)
    jmp .dpa_after_peer
.dpa_accum_peer:
    ; dp_recv += peer d_reduced. FAST path: DtoD the peer into the local dp_recv2 (copy engine,
    ; ~0.15s/2.9GB over P2P) then LOCAL accum dp_recv += dp_recv2 -- the kernel touches only local
    ; memory. (Reading the IPC-mapped peer inside the accum kernel was ~40x slower: PW 11-16s.)
    mov rdi, [dp_recv2]
    mov rsi, [dp_peer_ptr]
    mov rdx, [reduce_total_bytes]
    call cuda_memcpy_dtod          ; dp_recv2 <- peer d_reduced (P2P copy engine, synchronous)
    mov rax, [reduce_total_bytes]
    shr rax, 2
    mov [reduce_value_count], rax
    mov rax, [dp_recv]
    mov [reduce_dst_ptr], rax
    mov rax, [dp_recv2]            ; LOCAL src -- no P2P inside the kernel
    mov [reduce_grad_ptr], rax
    mov qword [reduce_divisor], 1
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_accum
    call cuda_ctx_sync_force       ; accum done (local) before closing the peer handle
.dpa_after_peer:
    inc r15
    mov rdi, [dp_peer_ptr]
    call cuda_ipc_close_mem_handle
.dpa_read_next:
    inc r14
    jmp .dpa_rank
.dpa_reads_done:
    call cuda_ctx_sync_force       ; my P2P reads of peers' d_reduced are complete
%ifdef FUSE_PROFILE
    mov dil, 'W'                   ; PW = peer DtoD reads done (splits PZ: DtoD vs barrier+accum)
    call kloop_prof_mark
%endif
    call dp_barrier                ; ALL ranks done reading -> now safe to write d_reduced
%ifdef FUSE_PROFILE
    mov dil, 'V'                   ; PV = barrier-B passed (splits: PW->PV = barrier wait)
    call kloop_prof_mark
%endif
    ; phase B ACCUM: d_reduced += dp_recv (no peer reads d_reduced after the barrier above)
    mov rax, [reduce_total_bytes]
    shr rax, 2                     ; float count over the whole buffer
    mov [reduce_value_count], rax
    mov rax, [d_reduced]
    mov [reduce_dst_ptr], rax
    mov rax, [dp_recv]
    mov [reduce_grad_ptr], rax
    mov qword [reduce_divisor], 1
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_accum ; d_reduced += dp_recv (whole buffer)
%ifdef FUSE_PROFILE
    call cuda_ctx_sync_force
    mov dil, 'U'                   ; PU = accum kernel done (PV->PU = accum, PU->PZ = re-emit)
    call kloop_prof_mark
%endif
%endif                             ; D24_DP_RING
.dpa_rank_done:
    call cuda_ctx_sync_force       ; accum done before the optimizer / re-emit reads d_reduced
    ; dp_recv stays resident across steps (reused next step); freed at process exit
    ; re-emit d_reduced (now the full-batch all-reduced grad) on the final step,
    ; overwriting the pre-all-reduce partial the finalize loop wrote (so external
    ; verification / the reduced-grad file reflect the true all-reduced gradient).
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jl .dpa_ret
    mov rdi, frontier_reduced_grad_emit_path
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [reduce_fd], rax
    xor r15, r15
.dpa_emit:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge .dpa_emit_done
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [dp_row_off], rax
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov [dp_row_bytes], rax
    mov rdi, [frontier_stream_host]
    mov rsi, [d_reduced]
    add rsi, [dp_row_off]
    mov rdx, [dp_row_bytes]
    call cuda_memcpy_dtoh
    mov rdi, [reduce_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [dp_row_bytes]
    mov rcx, [dp_row_off]
    call sys_pwrite
    inc r15
    jmp .dpa_emit
.dpa_emit_done:
    mov rdi, [reduce_fd]
    call sys_close
    mov qword [reduce_fd], 0
.dpa_ret:
    ret
%endif
%ifdef FUSE_MUON
%ifdef FUSE_ADAMW
extern adamw_fused_entry
%else
extern muon_fused_entry
%endif
%endif
%ifdef FUSE_KLOOP
; the Muon phase jmp's here after its step + promote to run the next outer step
global kloop_reenter
%ifdef FUSE_PROFILE
extern sys_clock_gettime
%elifdef BENCHMARK
extern sys_clock_gettime
%endif
; the resident AdamW state (exported by the AdamW phase); the per-window value-
; embed gather reads the updated kind-9 tables straight from it on steps >= 2.
extern adamw_kloop_d_state
extern adamw_kloop_d_wte
extern adamw_kloop_d_lm_head
extern adamw_packed_parameter_offset
%endif

; WRITE_OUTPUT_KEEP: emit even in lean mode (gradient means, CE losses); the
; optimizer and loss reporting consume these, so they are never verification-
; only. Still respects suppress_output and accumulation replays.
%macro WRITE_OUTPUT_KEEP 3
    cmp qword [suppress_output], 0
    jne %%done
    cmp byte [accum_replay], 0
    jne %%done
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax
    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [fd]
    call sys_close
%%done:
%endmacro

; pointer-buffer variants for the mmap'd host buffers (.bss 2GB diet): the
; buffer argument is a resq holding the mmap base, not a label.
%macro WRITE_OUTPUT_PTR 3
    cmp qword [suppress_output], 0
    jne %%done
    cmp byte [accum_replay], 0
    jne %%done
    cmp byte [lean_mode], 0
    jne %%done
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax
    mov rdi, [fd]
    mov rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [fd]
    call sys_close
%%done:
%endmacro

%macro WRITE_OUTPUT_KEEP_PTR 3
    cmp qword [suppress_output], 0
    jne %%done
    cmp byte [accum_replay], 0
    jne %%done
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl fail
    mov [fd], rax
    mov rdi, [fd]
    mov rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne fail
    mov rdi, [fd]
    call sys_close
%%done:
%endmacro

%macro MMAP_HOST_BUF 2
    xor rdi, rdi
    mov rsi, %2
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    mov [%1], rax
%endmacro

%macro WRITE_OUTPUT 3-4 fail
    cmp qword [suppress_output], 0
    jne %%done
    cmp byte [accum_replay], 0
    jne %%done
    cmp byte [lean_mode], 0
    jne %%done
    mov rdi, %1
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    cmp rax, 0
    jl %4
    mov [fd], rax

    mov rdi, [fd]
    lea rsi, [%2]
    mov rdx, %3
    call sys_write
    cmp rax, %3
    jne %4

    mov rdi, [fd]
    call sys_close
%%done:
%endmacro

%macro ALLOC_FRONTIER_BUFFER 2
    lea rdi, [frontier_ptrs + %1 * 8]
    mov rsi, [forward_residency_plan_in + %2 * 8]
    call cuda_mem_alloc
    cmp qword [frontier_ptrs + %1 * 8], 0
    je fail
    inc qword [summary_buf + 999 * 8]
    mov rax, [forward_residency_plan_in + %2 * 8]
    add [summary_buf + 1000 * 8], rax
%endmacro

%macro FREE_DEVICE_PTR 1
    mov rdi, [%1]
    call cuda_mem_free
    mov qword [%1], 0
%endmacro

%macro FREE_DEVICE_PTR_IF_ALLOCATED 1
    cmp qword [%1], 0
    je %%done
    FREE_DEVICE_PTR %1
%%done:
%endmacro

%macro FREE_DEVICE_PTR_UNLESS_RACE 1
%ifndef FUSE_RACE
    FREE_DEVICE_PTR %1
%endif
%endmacro

%macro FREE_DEVICE_PTR_IF_RACE 1
%ifdef FUSE_RACE
    FREE_DEVICE_PTR_IF_ALLOCATED %1
%endif
%endmacro

%macro ALLOC_ONCE_DEVICE_PTR 2
%ifdef FUSE_RACE
    cmp qword [%1], 0
    jne %%done
%endif
    lea rdi, [%1]
    mov rsi, %2
    call cuda_mem_alloc
    cmp qword [%1], 0
    je fail
%%done:
%endmacro

%macro ADVANCE_BACKWARD_TRANSITION 0
%ifdef FUSE_RACE
    mov rax, [d_backward_res2]
    mov rbx, [d_backward_transition_res2]
    mov [d_backward_res2], rbx
    mov [d_backward_transition_res2], rax
%else
    FREE_DEVICE_PTR d_backward_res2
    mov rax, [d_backward_transition_res2]
    mov [d_backward_res2], rax
    mov qword [d_backward_transition_res2], 0
%endif
%endmacro

%ifdef FUSE_KLOOP
; Zero an f32 accumulator buffer (%1 = label, %2 = value count) so each outer
; training step re-accumulates the AdamW-side gradient means from scratch.
%macro ZERO_ADAMW_ACCUM_PTR 2
    mov rdi, [%1]
    mov rcx, %2
    xor eax, eax
    rep stosd
%endmacro

%macro ZERO_ADAMW_ACCUM 2
    lea rdi, [%1]
    mov rcx, %2
    xor eax, eax
    rep stosd
%endmacro
%endif

%macro STORE_BACKWARD_ROW_SAMPLE_PTR 3
    cld
    mov rax, [backward_forward_index]
    imul rax, (%3 * 4)
    mov rdi, [%1]
    add rdi, rax
    lea rsi, [probe_out]
    mov rcx, %2
    rep movsd
%endmacro

%macro STORE_BACKWARD_ROW_SAMPLE 3
    cld
    mov rax, [backward_forward_index]
    imul rax, (%3 * 4)
    lea rdi, [%1 + rax]
    lea rsi, [probe_out]
    mov rcx, %2
    rep movsd
%endmacro

; Select an occupancy-friendly tile for short activation matrices. Kernel
; arguments are canonical M/K/N pointers at every forward/recompute call site.
%ifdef FUSE_RACE_ACTIVATION_CACHE
; Redirect only a live training producer's logical view; scratch ownership and
; the cache layout are unchanged. Replay, generation, validation and denied
; optional allocation retain the scratch pointer bound by the caller.
%macro BIND_FORWARD_CACHE_VIEW 2
    cmp qword [forward_activation_snapshot_active], 0
    je %%done
    cmp qword [d_forward_activation_cache], 0
    je %%done
    cmp byte [gen_active], 0
    jne %%done
    cmp byte [val_active], 0
    jne %%done
    mov rax, [forward_loop_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, %2
    mov rbx, [layer_forward_plan_in + r13 + %1 * 8]
    mov [d_ptrs + rbx], rax
%%done:
%endmacro

; SNAPSHOT_FORWARD_ACTIVATION source-pointer, byte-offset, byte-count.
; Every training pass writes a fresh complete set before any backward read.
%macro SNAPSHOT_FORWARD_ACTIVATION 3
    cmp qword [d_forward_activation_cache], 0
    je %%done
    cmp byte [gen_active], 0
    jne %%done
    cmp byte [val_active], 0
    jne %%done
    mov rdi, [forward_loop_index]
    imul rdi, ACTIVATION_CACHE_LAYER_BYTES
    add rdi, [d_forward_activation_cache]
    add rdi, %2
    mov rsi, [%1]
    mov rdx, %3
    call cuda_memcpy_dtod
%%done:
%endmacro

; COPY_BLOCK_ACTIVATIONS direction (0=snapshot,1=restore).
%macro COPY_BLOCK_ACTIVATIONS 1
%if %1 = 0
    cmp qword [d_forward_activation_cache], 0
    je %%done
    cmp byte [gen_active], 0
    jne %%done
    cmp byte [val_active], 0
    jne %%done
    mov rax, [forward_loop_index]
%else
    mov rax, [backward_forward_index]
%endif
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
%if %1 = 0
%assign %%src 0
%assign %%dst 4
%else
%assign %%src 4
%assign %%dst 0
%endif
    mov [activation_cache_copy_ptrs + (%%dst + 0) * 8], rax
    add rax, RMS_PROBE_BYTES
    mov [activation_cache_copy_ptrs + (%%dst + 1) * 8], rax
    add rax, RMS_PROBE_BYTES
    mov [activation_cache_copy_ptrs + (%%dst + 2) * 8], rax
    add rax, (8 * RMS_PROBE_BYTES)
    mov [activation_cache_copy_ptrs + (%%dst + 3) * 8], rax
%if %1 = 1
    ; Softmax wrote this layer's persistent slice directly. Bind it for the
    ; backward readers; the scratch allocation remains separately owned.
    mov [d_attention_probs], rax
%endif
    mov rax, [BW_ACT0]
    mov [activation_cache_copy_ptrs + (%%src + 0) * 8], rax
    mov rax, [d_frontier_norm]
    mov [activation_cache_copy_ptrs + (%%src + 1) * 8], rax
    mov rax, [BW_ACT2]
    mov [activation_cache_copy_ptrs + (%%src + 2) * 8], rax
    mov rax, [d_attention_probs]
    mov [activation_cache_copy_ptrs + (%%src + 3) * 8], rax
%assign %%i 0
%rep 8
    lea rax, [activation_cache_copy_ptrs + %%i * 8]
    mov [kernel_args + %%i * 8], rax
%assign %%i %%i + 1
%endrep
    mov qword [activation_cache_copy_counts], RMS_PROBE_VALUES
    mov qword [activation_cache_copy_counts + 8], 0 ; probabilities already reside in their cache slice
    lea rax, [activation_cache_copy_counts]
    mov [kernel_args + 8 * 8], rax
    lea rax, [activation_cache_copy_counts + 8]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_copy_block_activations]
    mov rsi, ((6 * RMS_PROBE_VALUES + 1023) / 1024)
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
%%done:
%endmacro

%macro RESTORE_BACKWARD_ACTIVATION 3
    mov rdi, [%1]
    mov rsi, [backward_forward_index]
    imul rsi, ACTIVATION_CACHE_LAYER_BYTES
    add rsi, [d_forward_activation_cache]
    add rsi, %2
    mov rdx, %3
    call cuda_memcpy_dtod
%endmacro
%endif


%ifdef FUSE_RACE_QKV_CACHE
; Copy two/three disjoint equal-sized activation slices with one launch.
; direction, slice-count, pointer0, offset0, pointer1, offset1, pointer2, offset2.
; A snapshot is refreshed by the actual forward before that microstep's backward.
%macro COPY_CACHED_ACTIVATION_SLICES 8
%if %1 = 0
    cmp qword [d_forward_activation_cache], 0
    je %%done
    cmp byte [gen_active], 0
    jne %%done
    cmp byte [val_active], 0
    jne %%done
    mov rax, [forward_loop_index]
%assign %%src 0
%assign %%dst 3
%else
    mov rax, [backward_forward_index]
%assign %%src 3
%assign %%dst 0
%endif
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    mov rbx, rax
    add rax, %4
    mov [activation_cache_copy_ptrs + (%%dst + 0) * 8], rax
    mov rax, rbx
    add rax, %6
    mov [activation_cache_copy_ptrs + (%%dst + 1) * 8], rax
    mov rax, rbx
    add rax, %8
    mov [activation_cache_copy_ptrs + (%%dst + 2) * 8], rax
    mov rax, [%3]
    mov [activation_cache_copy_ptrs + (%%src + 0) * 8], rax
    mov rax, [%5]
    mov [activation_cache_copy_ptrs + (%%src + 1) * 8], rax
    mov rax, [%7]
    mov [activation_cache_copy_ptrs + (%%src + 2) * 8], rax
%assign %%i 0
%rep 6
    lea rax, [activation_cache_copy_ptrs + %%i * 8]
    mov [kernel_args + %%i * 8], rax
%assign %%i %%i + 1
%endrep
    mov qword [activation_cache_copy_counts], RMS_PROBE_VALUES
    lea rax, [activation_cache_copy_counts]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_copy_cached_slices]
    mov rsi, ((RMS_PROBE_VALUES + 1023) / 1024)
    mov rdx, %2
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
%%done:
%endmacro
%endif

%macro SETUP_MATMUL_TRANSB_F32 0
    mov rax, [kernel_args + 3 * 8]
    mov edx, [rax]
    mov rax, [kernel_args + 5 * 8]
    mov esi, [rax]
    mov rcx, 1
    mov r8, 16
    ; A 64x64 tile improves reuse once at least 64 full output tiles exist.
    ; Small grids keep the existing 32-column routes; the async K stage
    ; requires a positive multiple of 32, while both output tails are bounded.
    mov rax, [kernel_args + 4 * 8]
    mov eax, [rax]
    test eax, eax
    jz %%small_grid
    test eax, 31
    jnz %%small_grid
    mov eax, edx
    imul rax, rsi
    cmp rax, 131072
    jb %%small_grid
    cmp rax, 262144
    jb %%medium_grid
    mov rdi, [cu_func_matmul_transb_async64]
    mov r9, 8
    cmp rax, 1048576
    jb %%tile64_grid
    mov rdi, [cu_func_matmul_transb_async64_reg8x8]
    mov r9, 4
%%tile64_grid:
    add esi, 63
    shr esi, 6
    add edx, 63
    shr edx, 6
    jmp %%ready
%%medium_grid:
    ; Rectangular tiles expose enough blocks for the intermediate grids.
    mov rdi, [cu_func_matmul_transb_async64x32]
    add esi, 31
    shr esi, 5
    add edx, 63
    shr edx, 6
    mov r9, 8
    jmp %%ready
%%small_grid:
    ; Moderate sequence rows still underfill 128x128 tiles. Keep the
    ; asynchronous 32-column products through 512 rows. Longer matrices
    ; also use them while their output grid remains too small for the large
    ; tile. Sixteen-row tiles help only the shorter grids.
    cmp edx, 512
    ja %%long
    mov r9, 8
    cmp edx, 256
    ja %%wide
    cmp esi, 256
    jbe %%narrow
%%wide:
    mov rdi, [cu_func_matmul_transb_small]
    add esi, 31
    shr esi, 5
    add edx, 31
    shr edx, 5
    jmp %%ready
%%narrow:
    mov rdi, [cu_func_matmul_transb_small16]
    add esi, 31
    shr esi, 5
    add edx, 15
    shr edx, 4
    jmp %%ready
%%long:
    mov eax, edx
    imul rax, rsi
    cmp rax, 1048576
    ja %%large
    mov r9, 8
    jmp %%wide
%%large:
    mov rdi, [cu_func_matmul_transb_tiled128]
    add esi, 127
    shr esi, 7
    add edx, 127
    shr edx, 7
    mov r9, 16
%%ready:
%endmacro

%macro RUN_ATTN_PROJECTION 12
    mov r10, [%1 + %3 * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r11, [%1 + %2 * 8]
    mov rax, r11
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [%1 + %4 * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [%1 + %5 * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_COUNT * 8]
    cmp rbx, [%1 + ATTN_WEIGHT_VALUES * 8]
    jne fail

    mov r12, [%1 + %7 * 8]
    mov rax, [%1 + %6 * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, %8
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    mov rdi, [d_ptrs + r10]
    lea rsi, [%9]
    mov rdx, [%1 + ATTN_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r13, [%1 + ATTN_INPUT_SLOT * 8]
    mov r10, [%1 + %3 * 8]
    mov r12, [%1 + %7 * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + ATTN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + ATTN_INPUT_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [%1 + ATTN_OUTPUT_DIM * 8]
    mov [kernel_args + 5 * 8], rax

%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 5
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [%1 + %7 * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + ATTN_OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%checksum_loop:
    cmp rcx, [%1 + ATTN_OUTPUT_VALUES * 8]
    jge %%checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%checksum_loop
%%checksum_done:
    mov qword [summary_buf + %11 * 8], 1
    mov [summary_buf + %12 * 8], rbx
    WRITE_OUTPUT %10, probe_out, RMS_PROBE_BYTES
%endif
%endmacro

%macro STREAM_FRONTIER_PARAMETER 1
    mov r15, [frontier_stream_index]
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge fail
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov r12, [forward_loop_index]
    cmp r12, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LAYER_IDX * 8]
    jne fail
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_STAGE_ID * 8], %1
    jne fail
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_VERSION * 8], 1
    jne fail
    cmp r15, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_ORDINAL * 8]
    jne fail
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    cmp rax, FRONTIER_STREAM_MAX_BYTES
    ja fail
    mov rbx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_VALUES * 8]
    shl rbx, 2
    cmp rax, rbx
    jne fail
%ifndef FUSE_RACE
    ; aliasing invariant self-check: direct binding intentionally lets the
    ; logical slot and the physical scratch diverge, so RACE builds skip it
    ; (byte-identity of the handoff artifacts is the correctness gate there)
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov rbx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PHYSICAL_ID * 8]
    mov rcx, [frontier_ptrs + rbx * 8]
    cmp rcx, [d_ptrs + rax]
    jne fail
%endif

%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
    ; The forward only reads matrix params. Bind its logical slot directly to
    ; the resident checkpoint slice; the owned frontier_ptrs scratch remains
    ; available for backward reloads and activation outputs. The terminal
    ; layer is the exception: its backward block starts before any reload, so
    ; leave that layer resident in the owned physical buffers.
    cmp qword [forward_loop_index], FORWARD_RESIDENCY_ROWS - 1
    je %%stage_terminal_owned
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [d_ptrs + rax], rsi
    jmp %%stage_ready
%%stage_terminal_owned:
    ; stage into the OWNED physical buffer explicitly (d_ptrs may hold a
    ; bound master pointer left by the backward's direct binds) and point
    ; the logical slot at it for this terminal layer's forward reads
    mov rbx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PHYSICAL_ID * 8]
    mov rdi, [frontier_owned_ptrs + rbx * 8]
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov [d_ptrs + rax], rdi
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtod
%%stage_ready:
%else
    ; stage this matrix param from the resident frontier source (checkpoint
    ; layout) device-to-device — no disk read in the loop.
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov rdi, [d_ptrs + rax]
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtod
%endif
%ifdef FUSE_RACE
    inc qword [summary_buf + 1075 * 8]
    jmp %%probe_done
%else
    ; mirror the first probe words into the host staging buffer so the host-vs-
    ; device self-check below still compares equal copies (the disk read is gone).
    mov r15, [frontier_stream_index]
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdi, [frontier_stream_host]
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, 16
    call cuda_memcpy_dtoh
    inc qword [summary_buf + 1075 * 8]
%endif
%else
    mov rdi, [frontier_stream_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rcx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_SOURCE_BYTE_OFFSET * 8]
    call sys_pread
    mov r15, [frontier_stream_index]
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    inc qword [summary_buf + 1075 * 8]

    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov rdi, [d_ptrs + rax]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%endif
    mov r15, [frontier_stream_index]
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    lea rdi, [probe_out + 64]
    mov rsi, [d_ptrs + rax]
    mov rdx, 16
    call cuda_memcpy_dtoh

    xor rcx, rcx
%%probe_loop:
    cmp rcx, 4
    jge %%probe_done
    mov rax, [frontier_stream_host]
    mov eax, [rax + rcx * 4]
    cmp eax, [probe_out + 64 + rcx * 4]
    jne fail
    xor [summary_buf + 1073 * 8], rax
    inc rcx
    jmp %%probe_loop
%%probe_done:
    mov r15, [frontier_stream_index]
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    xor [summary_buf + 1074 * 8], rax
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_VALUES * 8]
    add [summary_buf + 1072 * 8], rax
    inc qword [summary_buf + 1071 * 8]
    inc r15
    mov [frontier_stream_index], r15
%endmacro

%macro LOAD_VALUE_STREAM_SEED_RSI_FOR_LAYER 1
    mov rax, %1
    cmp rax, 0
    jl fail
    cmp rax, VALUE_STREAM_SEED_LAYER_TABLE_ROWS
    jge fail
    lea rsi, [value_stream_seed_layer_table]
    mov rsi, [rsi + rax * 8]
    test rsi, rsi
    je fail
%endmacro

%macro COPY_VALUE_STREAM_SEED_TO_RDI 1
%ifdef FUSE_RACE
    mov rax, %1
    cmp rax, 0
    jl fail
    cmp rax, VALUE_STREAM_SEED_LAYER_TABLE_ROWS
    jge fail
    mov rsi, [d_value_stream_seed_table]
    test rsi, rsi
    je fail
    mov rcx, rax
    imul rcx, layer3_value_stream_seed_in_size
    add rsi, rcx
    call cuda_memcpy_dtod
%else
    LOAD_VALUE_STREAM_SEED_RSI_FOR_LAYER %1
    call cuda_memcpy_htod
%endif
%endmacro

%macro COPY_MICROBATCH_SEED_TO_RDI 0
%ifdef FUSE_RACE
    mov rsi, [d_replay_embedding_seed]
    test rsi, rsi
    jz %%host
    call cuda_memcpy_dtod
    jmp %%done
%%host:
%endif
    mov rsi, [microbatch_frontier_seed_host]
    call cuda_memcpy_htod
%%done:
%endmacro

%macro COPY_INTERLAYER_X0_SEED_TO_RDI 0
%ifdef TOKEN_EMBEDDINGS
    ; Every residual blend and backward recomputation uses this window's
    ; original token embeddings, not the diagnostic positional x0 fixture.
    COPY_MICROBATCH_SEED_TO_RDI
%else
%ifdef FUSE_RACE
    mov rsi, [d_interlayer_x0_seed]
    test rsi, rsi
    je fail
    call cuda_memcpy_dtod
%else
    lea rsi, [interlayer_x0_seed_in]
    call cuda_memcpy_htod
%endif
%endif
%endmacro

%macro COPY_LAYER_SCALAR_SEED_TO_RDI 2
%ifdef FUSE_RACE
    mov rsi, [%2]
    test rsi, rsi
    je fail
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_dtod
%else
    lea rsi, [%1]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
%endif
%endmacro

%macro ACCUMULATE_TRANSITION_SCALARS_DEVICE 1
    cmp qword [d_transition_scalar_accum], 0
    jne %%ready
    lea rdi, [d_transition_scalar_accum]
    mov rsi, BACKWARD_TRANSITION_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_transition_scalar_accum], 0
    je fail
    mov rdi, [d_transition_scalar_accum]
    xor rsi, rsi
    mov rdx, BACKWARD_TRANSITION_SCALAR_BYTES
    call cuda_mem_set_d8
%%ready:
    mov rax, %1
    imul rax, 8
    add rax, [d_transition_scalar_accum]
    mov [transition_scalar_accum_dst_ptr], rax
    mov qword [transition_scalar_accum_divisor], 1
    mov qword [transition_scalar_accum_value_count], 2
    lea rax, [transition_scalar_accum_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_transition_scalars]
    mov [kernel_args + 1 * 8], rax
    lea rax, [transition_scalar_accum_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [transition_scalar_accum_value_count]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_accum]
    mov rsi, 1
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
%endmacro

%macro RELOAD_BACKWARD_PARAMETER 2
    xor r15, r15
%%find:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge fail
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [backward_forward_index]
    cmp [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LAYER_IDX * 8], rax
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_STAGE_ID * 8], %1
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PHYSICAL_ID * 8], %2
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_VERSION * 8], 1
    jne fail
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    cmp rdx, FRONTIER_STREAM_MAX_BYTES
    ja fail
%ifdef FUSE_KLOOP
    ; K-loop: the backward's weight reloads must see the CURRENT resident source
    ; (the promote updates it each outer step) — the disk file holds stale step-0
    ; params. Same dtod swap as the forward staging (3a).
%ifdef FUSE_RACE
    ; Forward direct binding leaves shared logical parameter slots on the last
    ; streamed layer. Backward reuses owned frontier scratch, so restore the
    ; matching logical slot before filling that physical buffer.
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + %2 * 8]
    mov [d_ptrs + rax], rbx
%endif
    mov rdi, [frontier_ptrs + %2 * 8]
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtod
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
%else
    mov rdi, [frontier_stream_fd]
    mov rsi, [frontier_stream_host]
    mov rcx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_SOURCE_BYTE_OFFSET * 8]
    call sys_pread
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rdi, [frontier_ptrs + %2 * 8]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%endif
    jmp %%done
%%next:
    inc r15
    jmp %%find
%%done:
%endmacro

; Read-only variant: the audited slots (Q weight 0, value-gate 6) are never
; written in the backward region, so under FUSE_RACE the reload becomes a
; pointer bind at the resident checkpoint slice (no dtod). d_ptrs keeps the
; OWNED address so the terminal forward staging invariant is untouched. The
; per-pass restore before the backward loop un-binds the previous layer.
%macro RELOAD_BACKWARD_PARAMETER_BIND 2
%ifdef FUSE_RACE
    xor r15, r15
%%find:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge fail
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [backward_forward_index]
    cmp [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LAYER_IDX * 8], rax
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_STAGE_ID * 8], %1
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PHYSICAL_ID * 8], %2
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_VERSION * 8], 1
    jne fail
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [frontier_ptrs + %2 * 8], rsi
    ; the recompute forward macros read weights through the logical slot,
    ; so bind it to the same master slice
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LOGICAL_SLOT * 8]
    mov [d_ptrs + rax], rsi
    jmp %%done
%%next:
    inc r15
    jmp %%find
%%done:
%else
    RELOAD_BACKWARD_PARAMETER %1, %2
%endif
%endmacro

%macro PERSIST_BACKWARD_PARAMETER 2
%ifdef FUSE_RACE_BACKWARD_REDUCE
    cmp qword [fused_backward_reduce], 0
    je %%ordinary
    mov qword [fused_backward_reduce], 0
    inc qword [backward_persisted_parameter_rows]
    jmp %%done
%%ordinary:
%endif
    xor r15, r15
%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 3
%endif
%%find:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge fail
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [backward_forward_index]
    cmp [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LAYER_IDX * 8], rax
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_STAGE_ID * 8], %2
    jne %%next
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    cmp rdx, FRONTIER_STREAM_MAX_BYTES
    ja fail
%ifdef FUSE_KLOOP
    ; K-loop: the per-microstep gradient images exist only for the file reducer /
    ; external checkers; the loop consumes the on-device d_reduced (S1 fold below
    ; reads the DEVICE pointer). Skipping the dtoh + pwrite removes ~93GB of
    ; host+disk traffic per step (32 passes x 2.9GB). The persisted-rows counter
    ; is kept: the microstep-advance self-check requires all 156 rows per pass.
    inc qword [backward_persisted_parameter_rows]
%else
    mov rdi, [frontier_stream_host]
    mov rsi, [%1]
    call cuda_memcpy_dtoh
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdi, [backward_gradient_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rcx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    call sys_pwrite
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    inc qword [backward_persisted_parameter_rows]
    add [backward_persisted_parameter_bytes], rax
%endif
%if D24_INRUNTIME_REDUCE
    ; Phase 3 S1: fold this slice into the on-device reduced gradient with the
    ; SAME kernels/scale/divisor as the file reducer. The highest-ordinal
    ; contribution (produced first, at train_microstep 0) is deferred into the
    ; HOST-staged anchor and merged LAST so accumulation order matches the
    ; reducer's ordinal order for bit-identical output (no 2.72GB device anchor).
    cmp qword [d_reduced], 0
    je %%reduce_skip
    mov rax, [%1]
    mov [reduce_grad_ptr], rax
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [reduce_dst_offset], rax
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_VALUES * 8]
    mov [reduce_value_count], rax
    cmp qword [train_microstep], 0
    jne %%reduce_to_device
    ANCHOR_STAGE_TO_HOST
    jmp %%reduce_skip
%%reduce_to_device:
    mov rax, [d_reduced]
    mov [reduce_dst_base], rax
    REDUCE_ACCUMULATE_SLICE
%%reduce_skip:
%endif
    jmp %%done
%%next:
    inc r15
    jmp %%find
%%done:
%endmacro

%macro SET_BACKWARD_ROW 1
    mov qword [backward_forward_index], %1
    mov rax, %1
    imul rax, LAYER_FORWARD_PLAN_ROW_BYTES
    mov [backward_forward_plan_offset], rax
    mov rax, %1
    imul rax, FORWARD_RESIDENCY_ROW_BYTES
    mov [backward_residency_offset], rax
    mov rax, FORWARD_RESIDENCY_ROWS - 1
    sub rax, %1
    mov [backward_reverse_ordinal], rax
    imul rax, BACKWARD_PLAN_ROW_BYTES
    mov [backward_plan_offset], rax
    mov r10, rax
    cmp qword [backward_plan_in + r10 + BACKWARD_PLAN_VERSION * 8], 1
    jne fail
    mov rax, [backward_reverse_ordinal]
    cmp [backward_plan_in + r10 + BACKWARD_PLAN_REVERSE_ORDINAL * 8], rax
    jne fail
    cmp qword [backward_plan_in + r10 + BACKWARD_PLAN_LAYER_IDX * 8], %1
    jne fail
    cmp qword [backward_plan_in + r10 + BACKWARD_PLAN_FORWARD_ORDINAL * 8], %1
    jne fail
%endmacro

; Locate the complete destination slice before launching a frontier dW product.
; The deferred first microstep still writes its anchor; a missing device anchor
; retains the original host-staged reduction path. No sum is reordered.
%macro PREPARE_BACKWARD_REDUCE 1
    mov qword [fused_backward_reduce], 0
    cmp qword [d_reduced], 0
    je %%done
    mov rbx, [d_reduced]
    cmp qword [train_microstep], 0
    jne %%destination_ready
    cmp qword [train_microstep_count], 1
    je %%destination_ready
    mov rbx, [d_reduced_anchor]
    test rbx, rbx
    jz %%done
%%destination_ready:
    xor r15d, r15d
%%find:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jae fail
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [backward_forward_index]
    cmp [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_LAYER_IDX * 8], rax
    jne %%next
    cmp qword [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_STAGE_ID * 8], %1
    jne %%next
    mov rax, [kernel_args + 4 * 8]
    mov eax, [rax]
    mov rdx, [kernel_args + 5 * 8]
    mov edx, [rdx]
    imul rax, rdx
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_VALUES * 8]
    jne %%done
    shl rax, 2
    cmp rax, FRONTIER_STREAM_MAX_BYTES
    ja fail
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    add rbx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [fused_backward_reduce_ptr], rbx
    lea rax, [fused_backward_reduce_ptr]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 6 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 7 * 8], rax
    mov qword [fused_backward_reduce], 1
    jmp %%done
%%next:
    inc r15
    jmp %%find
%%done:
%endmacro

; Preserve the original 256-thread reduction order inside each row warp.
; At least 1024 rows amortize each warp's work; moderate columns and a bounded
; 2M-element footprint avoid latency and streaming-memory regressions.
; Other thread counts and partial grids retain the original launch geometry.
; Arguments are row, column, and handle.
%macro SELECT_F32_NORM_WARP_ROWS 3
    cmp r8, 256
    jne %%ready
    cmp rdx, 1
    jne %%ready
    cmp rcx, 1
    jne %%ready
    mov rax, [kernel_args + %1 * 8]
    mov eax, [rax]
    cmp rsi, rax
    jne %%ready
    cmp rsi, 1024
    jb %%ready
    mov rax, [kernel_args + %2 * 8]
    cmp dword [rax], 0
    je %%ready
    cmp dword [rax], 384
    ja %%ready
    mov eax, [rax]
    imul rax, rsi
    cmp rax, 2097152
    ja %%ready
    mov rdi, [%3]
    add rsi, 3
    shr rsi, 2
    mov r8, 128
%%ready:
%endmacro

; Four independent backward rows per CTA retain both original reduction trees.
; Moderate widths and sufficient rows amortize the register-resident work.
%macro SELECT_RMS_BACKWARD_WARP_ROWS 0
%ifdef FUSE_RACE
    cmp rdi, [cu_func_rmsnorm_backward_residual]
    jne %%ready
    cmp r8, 256
    jne %%ready
    cmp r9, 1
    jne %%ready
    cmp rdx, 1
    jne %%ready
    cmp rcx, 1
    jne %%ready
    mov rax, [kernel_args + 3 * 8]
    mov eax, [rax]
    cmp eax, 1024
    jb %%ready
    cmp rsi, rax
    jne %%ready
    mov rax, [kernel_args + 4 * 8]
    cmp dword [rax], 1
    jb %%ready
    cmp dword [rax], 384
    ja %%ready
    mov eax, [rax]
    imul rax, rsi
    cmp rax, 2097152
    ja %%ready
    mov rdi, [cu_func_rmsnorm_backward_residual_warp_rows]
    add rsi, 3
    shr rsi, 2
    mov r8, 128
%%ready:
%endif
%endmacro

; Select enough independent backward tiles for short-context matrix products.
; Inputs are canonical M/K/N; an optional frontier stage enables fused reduction.
; Both gradient directions return the selected block height in r9 (16 or 8).
%macro SELECT_BACKWARD_F32_TILE 1-2 -1
%ifdef FUSE_RACE_BACKWARD_REDUCE
%ifidni %1, b
%if %2 != -1
    PREPARE_BACKWARD_REDUCE %2
%endif
%endif
%endif
    mov r9, 16
    mov rax, [kernel_args + 4 * 8]
    mov esi, [rax]
%ifidni %1, a
    mov rax, [kernel_args + 3 * 8]
%else
    mov rax, [kernel_args + 5 * 8]
%endif
    mov edx, [rax]
    mov rax, rsi
    imul rax, rdx
    cmp rax, 262144
    jae %%tile64
    cmp rax, 32768
    ja %%tile32
    mov rdi, [cu_func_matmul_transb_backward_%1_tile16]
    add rsi, 15
    shr rsi, 4
    add rdx, 15
    shr rdx, 4
    jmp %%selected
%%tile32:
    mov rdi, [cu_func_matmul_transb_backward_%1_tile32]
    add rsi, 31
    shr rsi, 5
    add rdx, 31
    shr rdx, 5
    jmp %%selected
%%tile64:
    mov rdi, [cu_func_matmul_transb_backward_%1_tile64]
    add rsi, 63
    shr rsi, 6
    add rdx, 63
    shr rdx, 6
%%selected:
%ifdef FUSE_RACE_BACKWARD_REDUCE
%ifidni %1, b
%if %2 != -1
    cmp qword [fused_backward_reduce], 0
    je %%reduce_ready
    cmp rdi, [cu_func_matmul_transb_backward_b_tile16]
    je %%reduce16
    cmp rdi, [cu_func_matmul_transb_backward_b_tile32]
    je %%reduce32
    mov rdi, [cu_func_matmul_transb_backward_b_tile64_reduce]
    jmp %%reduce_ready
%%reduce16:
    mov rdi, [cu_func_matmul_transb_backward_b_tile16_reduce]
    jmp %%reduce_ready
%%reduce32:
    mov rdi, [cu_func_matmul_transb_backward_b_tile32_reduce]
%%reduce_ready:
%endif
%endif
%endif
; Long row contractions amortize a 64-row stage while preserving FMA order.
; Keep the original 16 KiB kernel for every short or partial geometry.
%ifidni %1, b
    mov rax, [kernel_args + 3 * 8]
    mov eax, [rax]
    cmp eax, 512
    jb %%long_ready
    test eax, 63
    jnz %%long_ready
    mov rax, [kernel_args + 4 * 8]
    test dword [rax], 31
    jnz %%long_ready
    mov rax, [kernel_args + 5 * 8]
    test dword [rax], 31
    jnz %%long_ready
    cmp rdi, [cu_func_matmul_transb_backward_b_tile32]
    jne %%long_reduce
    mov rdi, [cu_func_matmul_transb_backward_b_tile32_long]
    mov r9, 8
    jmp %%long_ready
%%long_reduce:
    cmp rdi, [cu_func_matmul_transb_backward_b_tile32_reduce]
    jne %%long_ready
    mov rdi, [cu_func_matmul_transb_backward_b_tile32_long_reduce]
    mov r9, 8
%%long_ready:
; Reuse each staged operand across 32 register outputs on complete 64x64 tiles.
; At least 512 output CTAs let ordinary F32 contractions of 4096 terms
; amortize register setup. Preserve the original 8192-term/256-CTA selection
; for longer contractions and compensated wide models.
; Short or partial contractions retain their original 256-thread kernel.
    cmp rdi, [cu_func_matmul_transb_backward_b_tile64]
    je %%reg64_guard
    cmp rdi, [cu_func_matmul_transb_backward_b_tile64_reduce]
    jne %%reg64_ready
%%reg64_guard:
    mov rax, [kernel_args + 3 * 8]
    mov eax, [rax]
    test eax, 31
    jnz %%reg64_ready
    cmp eax, 8192
    jae %%reg64_shape
%ifdef FUSE_RACE_WIDE_STABLE_DENSE
    jmp %%reg64_ready
%else
    cmp eax, 4096
    jb %%reg64_ready
    mov rax, rsi
    imul rax, rdx
    cmp rax, 512
    jb %%reg64_ready
%endif
%%reg64_shape:
    mov rax, [kernel_args + 4 * 8]
    test dword [rax], 63
    jnz %%reg64_ready
    mov rax, [kernel_args + 5 * 8]
    test dword [rax], 63
    jnz %%reg64_ready
    mov rax, rsi
    imul rax, rdx
    cmp rax, 256
    jb %%reg64_ready
    cmp rdi, [cu_func_matmul_transb_backward_b_tile64]
    jne %%reg64_reduce
    mov rdi, [cu_func_matmul_transb_backward_b_tile64_reg32]
    jmp %%reg64_selected
%%reg64_reduce:
    mov rdi, [cu_func_matmul_transb_backward_b_tile64_reg32_reduce]
%%reg64_selected:
    mov r9, 8
%%reg64_ready:
%endif
; Medium input-gradient tiles reuse four rows per thread on aligned matrices.
%ifidni %1, a
    cmp rdi, [cu_func_matmul_transb_backward_a_tile32]
    jne %%reg8_ready
    mov rax, [kernel_args + 4 * 8]
    test dword [rax], 31
    jnz %%reg8_ready
    mov rax, [kernel_args + 5 * 8]
    cmp dword [rax], 0
    je %%reg8_ready
    test dword [rax], 31
    jnz %%reg8_ready
    mov rdi, [cu_func_matmul_transb_backward_a_reg8]
    mov r9, 8
%%reg8_ready:
%endif
; Larger input-gradient outputs reuse eight rows per thread on aligned matrices.
; A separate entry leaves the original partial-dimension and short kernels intact.
%ifidni %1, a
    cmp rdi, [cu_func_matmul_transb_backward_a_tile64]
    jne %%reg32_ready
    mov rax, [kernel_args + 4 * 8]
    test dword [rax], 63
    jnz %%reg32_ready
    mov rax, [kernel_args + 5 * 8]
    cmp dword [rax], 0
    je %%reg32_ready
    test dword [rax], 31
    jnz %%reg32_ready
    mov rdi, [cu_func_matmul_transb_backward_a_reg32]
    mov r9, 8
%%reg32_ready:
%endif
%endmacro

%macro RUN_BACKWARD_PROJECTION 8
    mov r10, [backward_plan_offset]
    mov rax, [backward_plan_in + r10 + %4 * 8]
    mov rbx, [d_backward_projection_weight]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail

    mov r13, [backward_forward_plan_offset]
    lea rax, [%1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + %2 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [%3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dLN1 = dProj @ W (backward_a). M=token_rows N=K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je %%bwd_a_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_weight_count], rax
    ; %1 (grad) stays f32; backward_a_f32a converts it in-kernel
    ; resident bf16 weight mirror (backward Q/K/V): reuse the forward proj mirror slot
    ; (layer*3 + qkv), already converted this step -> conversion launch removed.
    mov r13, [backward_forward_plan_offset]
    lea rax, %1
    mov [kernel_args + 0 * 8], rax
    mov r12, [backward_forward_index]
    lea rbx, [r12 + r12*2]
    add rbx, %2
    lea rax, [proj_weight_mirror + rbx*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, %3
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_a_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%bwd_a_done
%%bwd_a_f32:
%endif
    SELECT_BACKWARD_F32_TILE a
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%bwd_a_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [%3]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%input_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge %%input_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%input_checksum_loop
%%input_checksum_done:
    mov qword [summary_buf + %7 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + (%7 + 1) * 8], 1
    mov [summary_buf + (%7 + 2) * 8], rbx
    mov qword [summary_buf + (%7 + 3) * 8], 1
    WRITE_OUTPUT %5, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [%1]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_projection_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dW = dProj^T @ LN1 (backward_b). M=token_rows N=K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je %%bwd_b_f32
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [%1]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_projection_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_b_f32both]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%bwd_b_done
%%bwd_b_f32:
%endif
    SELECT_BACKWARD_F32_TILE b, %2
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%bwd_b_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_projection_weight]
    mov rdx, QKV_WEIGHT_SAMPLE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%weight_checksum_loop:
    cmp rcx, QKV_WEIGHT_SAMPLE_VALUES
    jge %%weight_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%weight_checksum_loop
%%weight_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE %8, QKV_WEIGHT_SAMPLE_VALUES, QKV_WEIGHT_SAMPLE_VALUES
%endif
    PERSIST_BACKWARD_PARAMETER d_backward_projection_weight, %2
%ifndef FUSE_RACE
    mov qword [summary_buf + (%7 + 4) * 8], QKV_WEIGHT_SAMPLE_BYTES
    mov qword [summary_buf + (%7 + 5) * 8], 1
    mov [summary_buf + (%7 + 6) * 8], rbx
    mov qword [summary_buf + (%7 + 7) * 8], 1
    WRITE_OUTPUT %6, probe_out, QKV_WEIGHT_SAMPLE_BYTES
%endif
%endmacro

%macro RUN_FORWARD_PROJECTION 7
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES

    mov r10, [layer_forward_plan_in + r13 + %1 * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r11, [layer_forward_plan_in + r13 + %3 * 8]
    mov rax, [layer_forward_plan_in + r13 + %2 * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], %4
    jne fail
    cmp r11, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail

    cmp qword [forward_projection_frontier_mode], 0
    jne %%weight_ready
    mov rdi, [d_ptrs + r10]
    lea rsi, [%5]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rdx, rdx
    shl rdx, 2
    call cuda_memcpy_htod
%%weight_ready:

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + %1 * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + %3 * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax

%if D24_FRONTIER_BF16
    ; frontier (mode 1) only: run the projection on tensor cores in bf16. Base
    ; mode (mode 0) falls through to the f32 path below, keeping its bit-exact
    ; XOR gate intact.
    cmp qword [forward_projection_frontier_mode], 0
    je %%proj_f32_launch
    ; lazily allocate the shared bf16 weight+activation scratch (once)
    cmp qword [d_frontier_proj_weight_bf16], 0
    jne %%proj_bf16_bufs_ready
    lea rdi, [d_frontier_proj_weight_bf16]
    mov rsi, FRONTIER_BF16_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_weight_bf16], 0
    je fail
    lea rdi, [d_frontier_proj_ln1_bf16]
    mov rsi, FRONTIER_BF16_ACT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_ln1_bf16], 0
    je fail
%%proj_bf16_bufs_ready:
    ; counts: weight = row_stride^2, ln1 = token_rows * row_stride
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov rbx, rax
    imul rbx, rax
    mov [frontier_proj_weight_count], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    ; --- resident bf16 weight mirror: convert this (layer,qkv) weight to bf16 ONCE
    ; per outer step into a per-slot buffer, reused across the step's microstep passes
    ; (was reconverted every pass -> most of the 92k/step f32_to_bf16 launches).
    ; Bit-identical (same round-to-nearest, fewer times). Slot = layer*3 + qkv (%6).
    mov r12, [forward_loop_index]
    lea rbx, [r12 + r12*2]
    add rbx, %6
    mov [proj_wmirror_slot], rbx
    mov rax, [proj_weight_mirror + rbx*8]
    test rax, rax
    jnz %%proj_wmirror_alloced
    mov rsi, [frontier_proj_weight_count]
    shl rsi, 1
    lea rdi, [proj_weight_mirror + rbx*8]
    call cuda_mem_alloc
    mov rbx, [proj_wmirror_slot]
    cmp qword [proj_weight_mirror + rbx*8], 0
    je fail
%%proj_wmirror_alloced:
    mov rax, [proj_weight_mirror_gen + rbx*8]
    cmp rax, [weight_mirror_gen]
    je %%proj_wmirror_fresh
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + %1 * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    mov rbx, [proj_wmirror_slot]
    lea rax, [proj_weight_mirror + rbx*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_proj_weight_count]
    mov [kernel_args + 2 * 8], rax
    mov rsi, [frontier_proj_weight_count]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    mov rbx, [proj_wmirror_slot]
    mov rax, [weight_mirror_gen]
    mov [proj_weight_mirror_gen + rbx*8], rax
%%proj_wmirror_fresh:
    ; ln1 stays f32; matmul_transb_mma_tiled_f32a converts it to bf16 in-kernel
    ; matmul_transb_mma(ln1_bf16 [M,K] , weight_bf16 [N,K] , out [M,N])
    ; M=token_rows, K=N=row_stride
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + %3 * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov rbx, [proj_wmirror_slot]
    lea rax, [proj_weight_mirror + rbx*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%proj_matmul_done
%%proj_f32_launch:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%proj_matmul_done:

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + %3 * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
%%checksum_loop:
    cmp rcx, rax
    jge %%checksum_done
    mov edx, [probe_out + rcx * 4]
    xor ebx, edx
    inc rcx
    jmp %%checksum_loop
%%checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_summary
    mov r12, [forward_loop_index]
    imul r12, 3
    add r12, %6
    mov [summary_buf + 939 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 938 * 8]
    jmp %%summary_done
%%frontier_summary:
    mov r12, [forward_loop_index]
    mov [summary_buf + 1013 * 8 + %6 * 8], rbx
%endif
    inc qword [summary_buf + 1012 * 8]
    inc qword [summary_buf + 1016 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%summary_done
    WRITE_OUTPUT %7, probe_out, RMS_PROBE_BYTES
%%summary_done:
%endmacro

%macro RUN_FORWARD_ROTARY 3
%ifdef FUSE_RACE
%if %2 == 1
    jmp %%rotary_post_launch
%endif
%endif
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + %1 * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail

    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax

%ifdef FUSE_RACE
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_rotary_qk_pair]
%ifdef FUSE_RACE_QKV_CACHE
    mov qword [forward_rotary_q_output_ptr], 0
    cmp qword [forward_activation_snapshot_active], 0
    je %%rotary_outputs_ready
    cmp qword [d_forward_activation_cache], 0
    je %%rotary_outputs_ready
    cmp byte [gen_active], 0
    jne %%rotary_outputs_ready
    cmp byte [val_active], 0
    jne %%rotary_outputs_ready
    mov rax, [forward_loop_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, (ACTIVATION_CACHE_BASE_LAYER_BYTES + 4 * RMS_PROBE_BYTES + ACTIVATION_CACHE_QKV_LN1_BYTES)
    mov [forward_rotary_q_output_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [forward_rotary_k_output_ptr], rax
    lea rax, [forward_rotary_q_output_ptr]
    mov [kernel_args + 9 * 8], rax
    lea rax, [forward_rotary_k_output_ptr]
    mov [kernel_args + 10 * 8], rax
    mov rdi, [cu_func_rotary_qk_pair_out]
%%rotary_outputs_ready:
%endif
%else
    mov rdi, [cu_func_rotary_qk]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
%ifdef FUSE_RACE
    mov rdx, 2
%else
    mov rdx, 1
%endif
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifdef FUSE_RACE_QKV_CACHE
    cmp qword [forward_rotary_q_output_ptr], 0
    je %%rotary_views_ready
    mov r13, [forward_loop_index]
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov rbx, [forward_rotary_q_output_ptr]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov rbx, [forward_rotary_k_output_ptr]
    mov [d_ptrs + rax], rbx
%%rotary_views_ready:
%endif
%%rotary_post_launch:

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + %1 * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
%%checksum_loop:
    cmp rcx, rax
    jge %%checksum_done
    mov edx, [probe_out + rcx * 4]
    xor ebx, edx
    inc rcx
    jmp %%checksum_loop
%%checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_summary
    mov r12, [forward_loop_index]
    shl r12, 1
    add r12, %2
    mov [summary_buf + 950 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 949 * 8]
    jmp %%summary_done
%%frontier_summary:
    mov r12, [forward_loop_index]
    mov [summary_buf + 1018 * 8 + %2 * 8], rbx
%endif
    inc qword [summary_buf + 1017 * 8]
    inc qword [summary_buf + 1020 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%summary_done
    WRITE_OUTPUT %3, probe_out, RMS_PROBE_BYTES
%%summary_done:
%endmacro

%macro RUN_FORWARD_SCORE 1
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 6 * 8], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kv_score_scale_bits], rax
    lea rax, [kv_score_scale_bits]
    mov [kernel_args + 7 * 8], rax

%if D24_FRONTIER_BF16
    ; bf16 tensor-core Q @ K^T with the scale and causal/window mask fused into the
    ; store (attention_scores_mma). Base mode (mode 0) falls through to the f32
    ; tiled kernel below, keeping its bit-exact XOR gate intact.
    cmp qword [forward_projection_frontier_mode], 0
    je %%score_f32
    ; Q/K stay f32; attention_scores_mma_f32qk converts both in-kernel

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 6 * 8], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kv_score_scale_bits], rax
    lea rax, [kv_score_scale_bits]
    mov [kernel_args + 7 * 8], rax

    ; mma kernel: grid = (64-col tiles, 64-row tiles, heads), block = 128
%ifdef D24_BLOCK_DIAG
    lea rax, [bdiag_subseq_len]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_attention_scores_mma_f32qk_bdiag]
%else
    mov rdi, [cu_func_attention_scores_mma_f32qk]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, rsi
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%score_done
%%score_f32:
%endif
    ; tiled kernel: grid = (32-col tiles, 32-row tiles, heads), block = 256
%ifdef D24_BLOCK_DIAG
    lea rax, [bdiag_subseq_len]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_attention_scores_f32_tiled_bdiag]
%else
    mov rdi, [cu_func_attention_scores_tiled]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rsi, 31
    shr rsi, 5
    mov rdx, rsi
    SELECT_WINDOW_SCORE_TILES attention_scores_window_tiled
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH score
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
%%score_done:
%endif

%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    jge %%checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%checksum_loop
%%checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_summary
    mov r12, [forward_loop_index]
    mov [summary_buf + 955 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 954 * 8]
    jmp %%summary_done
%%frontier_summary:
    mov r12, [forward_loop_index]
    mov [summary_buf + 1024 * 8], rbx
    inc qword [summary_buf + 1023 * 8]
    inc qword [summary_buf + 1025 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%summary_done
    WRITE_OUTPUT %1, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
%%summary_done:
%endif
%endmacro

; Keep long-row register occupancy out of the common <=1024-column kernels.
; Short register-only rows share four warps per block once there are enough
; rows; every BF16 or general shared-memory fallback keeps one row per block.
%macro SELECT_REGISTER_SOFTMAX_ROWS 1
%ifndef D24_BF16_ACT
    cmp r8, 32
    jne %%done
    cmp qword [%1], 1024
    jbe %%short
    cmp qword [%1], 2048
    ja %%done
    cmp rdi, [cu_func_softmax]
    jne %%backward
    mov rdi, [cu_func_softmax_long_register]
    jmp %%done
%%backward:
    cmp rdi, [cu_func_softmax_backward]
    jne %%masked
    mov rdi, [cu_func_softmax_backward_long_register]
    jmp %%done
%%masked:
    mov rdi, [cu_func_softmax_backward_mask_long_register]
    jmp %%done
%%short:
    cmp qword [%1], 128
    jbe %%group_short
%ifdef FUSE_RACE
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0)
%ifndef D24_BLOCK_DIAG
    cmp rdi, [cu_func_softmax]
    jne %%medium_backward
    mov rdi, [cu_func_softmax_window_register]
    jmp %%done
%%medium_backward:
    cmp rdi, [cu_func_softmax_backward_mask]
    jne %%done
    mov rdi, [cu_func_softmax_backward_window_register]
%endif
%endif
%endif
    jmp %%done
%%group_short:
    cmp rsi, 128
    jb %%done
    add rsi, 3
    shr rsi, 2
    mov r9, 4
%%done:
%endif
%endmacro

; Only F32 frontier attention and its backward use 32-row tiled consumers.
; BF16 MMA consumers stage 64-row tiles and require full softmax outputs.
; Startup scalar attention/probes retain their complete probability matrices.
%macro SELECT_WINDOW_SOFTMAX_STORES 0
%ifdef FUSE_RACE
%if (D24_FORWARD_BF16 = 0) && (D24_FRONTIER_BF16 = 0)
%ifndef D24_BF16_ACT
%ifndef D24_BLOCK_DIAG
%ifdef D24_BATCHED_TRAINING
    ; Smaller complete matrices remain bandwidth-efficient in the device cache.
    ; Elide medium-row stores once one probability matrix occupies at least 64 MiB.
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8], (64 * 1024 * 1024)
    jb %%bounded
    ; Only this tiled-consumer selector may choose sparse medium output.
    ; Startup scalar attention keeps the complete-output register kernels.
    cmp rdi, [cu_func_softmax_window_register]
    jne %%medium_backward
    mov rdi, [cu_func_softmax_medium_window_stores]
    jmp %%done
%%medium_backward:
    cmp rdi, [cu_func_softmax_backward_window_register]
    jne %%long
    mov rdi, [cu_func_softmax_backward_medium_window_stores]
    jmp %%done
%%bounded:
    ; Cache-resident matrices use complete-output register paths with only
    ; the stripe slots that can be in range for this sequence length.
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8], 256
    jbe %%bounded256
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8], 512
    ja %%long
    cmp rdi, [cu_func_softmax_window_register]
    jne %%bounded512_backward
    mov rdi, [cu_func_softmax_window_512]
    jmp %%done
%%bounded512_backward:
    cmp rdi, [cu_func_softmax_backward_window_register]
    jne %%long
    mov rdi, [cu_func_softmax_backward_window_512]
    jmp %%done
%%bounded256:
    cmp rdi, [cu_func_softmax_window_register]
    jne %%bounded256_backward
    mov rdi, [cu_func_softmax_window_256]
    jmp %%done
%%bounded256_backward:
    cmp rdi, [cu_func_softmax_backward_window_register]
    jne %%long
    mov rdi, [cu_func_softmax_backward_window_256]
    jmp %%done
%%long:
%endif
    cmp rdi, [cu_func_softmax_long_register]
    jne %%backward
    mov rdi, [cu_func_softmax_window_stores]
    jmp %%done
%%backward:
    cmp rdi, [cu_func_softmax_backward_mask_long_register]
    jne %%done
    mov rdi, [cu_func_softmax_backward_window_stores]
%%done:
%endif
%endif
%endif
%endif
%endmacro

%macro RUN_FORWARD_ATTENTION_VALUE 2
    ; Generation-only padding is excluded before every real forward/replay
    ; softmax. Training sees the original scores without an extra launch.
    call generation_mask_attention_prefix
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_attention_probs]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_softmax]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_REGISTER_SOFTMAX_ROWS layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8
    SELECT_WINDOW_SOFTMAX_STORES
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    lea rdi, [probe_out]
    mov rsi, [d_attention_probs]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%probs_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    jge %%probs_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%probs_checksum_loop
%%probs_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_probs_summary
    mov r12, [forward_loop_index]
    mov [summary_buf + 958 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 957 * 8]
    jmp %%probs_summary_done
%%frontier_probs_summary:
    mov r12, [forward_loop_index]
    mov [summary_buf + 1036 * 8], rbx
    inc qword [summary_buf + 1035 * 8]
    inc qword [summary_buf + 1037 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%probs_summary_done
    WRITE_OUTPUT %1, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
%%probs_summary_done:
%endif

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax

%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je %%value_f32
    ; mma kernel: Probs stay f32; attention_value_mma converts probs+V in-kernel.
    ; grid = (64-wide head-dim chunks, 64-row tiles, heads), block = 128
    mov rdi, [cu_func_attention_value_mma]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%value_done
%%value_f32:
%endif
    ; tiled kernel: grid = (64-wide head-dim chunks, 16-row tiles, heads), block = 256
    mov rdi, [cu_func_attention_value_tiled]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 15
    shr rdx, 4
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    ATTENTION_REGISTER_PRODUCT_DISPATCH
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
%%value_done:
%endif

%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%attn_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%attn_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%attn_checksum_loop
%%attn_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_attn_summary
    mov r12, [forward_loop_index]
    mov [summary_buf + 961 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 960 * 8]
    jmp %%attn_summary_done
%%frontier_attn_summary:
    mov r12, [forward_loop_index]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8]
    test rax, rax
    jne %%frontier_attn_enabled
    mov [summary_buf + 1040 * 8], rbx
    WRITE_OUTPUT frontier_attention_disabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1038 * 8]
    jmp %%frontier_attn_matched
%%frontier_attn_enabled:
    mov [summary_buf + 1041 * 8], rbx
    WRITE_OUTPUT frontier_attention_enabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1039 * 8]
%%frontier_attn_matched:
    inc qword [summary_buf + 1042 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%attn_summary_done
    WRITE_OUTPUT %2, probe_out, RMS_PROBE_BYTES
%%attn_summary_done:
%endif
%endmacro

%macro RUN_FORWARD_KV_PRESERVE_Q 0
%ifdef FUSE_RACE
    jmp %%preserve_done
%endif
    cmp qword [forward_projection_frontier_mode], 0
    je %%preserve_done
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    dec rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, rbx
    shl rax, 2
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov rbx, [d_ptrs + r10]
    add rbx, rax
    mov [kv_q_token_ptr], rbx
    lea rax, [kv_q_token_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_kv_q_token]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 2 * 8], rax
    mov rdi, [cu_func]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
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
    call cuda_ctx_synchronize
%%preserve_done:
%endmacro

%macro RUN_FORWARD_KV_CACHE_DECODE 1
%ifdef FUSE_RACE
    jmp %%kv_done
%endif
    cmp qword [forward_projection_frontier_mode], 0
    je %%kv_done

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    inc rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    cmp rax, rbx
    jle %%kv_context_ready
    mov rax, rbx
%%kv_context_ready:
    mov [kv_context_len], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    sub rbx, rax
    mov [kv_source_start], rbx
    mov qword [kv_append_index], 0
%%kv_append_loop:
    mov rax, [kv_append_index]
    cmp rax, [kv_context_len]
    jge %%kv_append_done

    add rax, [kv_source_start]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, rbx
    shl rax, 2
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov rbx, [d_ptrs + r10]
    add rbx, rax
    mov [kv_k_token_ptr], rbx
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov rbx, [d_ptrs + r11]
    add rbx, rax
    mov [kv_v_token_ptr], rbx

    lea rax, [kv_k_token_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [kv_v_token_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_kv_k_cache]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_kv_v_cache]
    mov [kernel_args + 3 * 8], rax
    lea rax, [kv_append_index]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_kv_cache_append]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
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
    ; appends are ordered on the default stream; one sync after the loop
    inc qword [kv_append_index]
    jmp %%kv_append_loop
%%kv_append_done:
    call cuda_ctx_synchronize
    mov r12, [forward_loop_index]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%kv_cache_dump_done
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_kv_k_cache]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_kv_k_cache_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_kv_v_cache]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_kv_v_cache_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
%endif
%%kv_cache_dump_done:

    lea rax, [d_kv_q_token]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_kv_k_cache]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_kv_v_cache]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_kv_decode_out]
    mov [kernel_args + 3 * 8], rax
    lea rax, [kv_context_len]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_kv_cache_decode]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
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
    call cuda_ctx_synchronize

    mov r12, [forward_loop_index]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne %%kv_done
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_kv_decode_out]
    mov rdx, D24_HIDDEN_DIM * 4
    call cuda_memcpy_dtoh
    WRITE_OUTPUT %1, probe_out, D24_HIDDEN_DIM * 4
%endif
%%kv_done:
%endmacro

%ifdef FUSE_RACE_ACTIVATION_CACHE
; Bind read/write views without changing the owned scratch pointers or logical
; tensor aliases. Actual training forwards produce all ten base cache slices
; directly. Replay, validation, generation and denied allocation retain scratch.
; Argument 1 also prepares FC/activation views after their slots are bound.
%macro PREPARE_FORWARD_ACTIVATION_VIEWS 1
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    mov rax, [d_ptrs + rax]
    mov [forward_mlp_res1_ptr], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    mov rax, [d_ptrs + rax]
    mov [forward_mlp_ln2_ptr], rax
%if %1
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    mov rax, [d_ptrs + rax]
    mov [forward_mlp_preactivation_ptr], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    mov rax, [d_ptrs + rax]
    mov [forward_mlp_activated_ptr], rax
%endif
    cmp qword [forward_activation_snapshot_active], 0
    je %%ready
    cmp qword [d_forward_activation_cache], 0
    je %%ready
    cmp byte [gen_active], 0
    jne %%ready
    cmp byte [val_active], 0
    jne %%ready
    mov rax, [forward_loop_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    mov [forward_mlp_res1_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [forward_mlp_ln2_ptr], rax
%if %1
    add rax, RMS_PROBE_BYTES
    mov [forward_mlp_activated_ptr], rax
    add rax, (4 * RMS_PROBE_BYTES)
    mov [forward_mlp_preactivation_ptr], rax
%endif
%%ready:
%endmacro
%endif

%macro RUN_FORWARD_ATTENTION_OUTPUT 0
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROJ_PARAM_SLOT * 8]
    cmp qword [forward_projection_frontier_mode], 0
    jne %%weight_ready
    mov rdi, [d_ptrs + r10]
    lea rsi, [attention_output_weight_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%%weight_ready:

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROJ_PARAM_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax

%if D24_FRONTIER_BF16
    ; frontier attention-output projection on tensor cores in bf16 (same shape
    ; as Q/K/V: M=token_rows, K=N=row_stride). Base mode falls through to f32.
    cmp qword [forward_projection_frontier_mode], 0
    je %%attnout_f32_launch
    cmp qword [d_frontier_proj_weight_bf16], 0
    jne %%attnout_bf16_bufs_ready
    lea rdi, [d_frontier_proj_weight_bf16]
    mov rsi, FRONTIER_BF16_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_weight_bf16], 0
    je fail
    lea rdi, [d_frontier_proj_ln1_bf16]
    mov rsi, FRONTIER_BF16_ACT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_ln1_bf16], 0
    je fail
%%attnout_bf16_bufs_ready:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov rbx, rax
    imul rbx, rax
    mov [frontier_proj_weight_count], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    ; --- resident bf16 weight mirror (attnout): convert this layer's weight ONCE per
    ; outer step, reuse across the step's passes (bit-identical, fewer launches) ---
    mov r12, [forward_loop_index]
    mov [proj_wmirror_slot], r12
    mov rax, [attnout_weight_mirror + r12*8]
    test rax, rax
    jnz %%attnout_wmirror_alloced
    mov rsi, [frontier_proj_weight_count]
    shl rsi, 1
    lea rdi, [attnout_weight_mirror + r12*8]
    call cuda_mem_alloc
    mov r12, [proj_wmirror_slot]
    cmp qword [attnout_weight_mirror + r12*8], 0
    je fail
%%attnout_wmirror_alloced:
    mov rax, [attnout_weight_mirror_gen + r12*8]
    cmp rax, [weight_mirror_gen]
    je %%attnout_wmirror_fresh
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROJ_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [attnout_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_proj_weight_count]
    mov [kernel_args + 2 * 8], rax
    mov rsi, [frontier_proj_weight_count]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    mov r12, [proj_wmirror_slot]
    mov rax, [weight_mirror_gen]
    mov [attnout_weight_mirror_gen + r12*8], rax
%%attnout_wmirror_fresh:
    ; round the attention activation (d_ptrs+ATTN_OUTPUT_SLOT) to bf16
    ; attnout activation stays f32; matmul_transb_mma_tiled_f32a converts it in-kernel
    ; matmul_transb_mma(attn_bf16, weight_bf16, out) M=token_rows K=N=row_stride
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [attnout_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%attnout_matmul_done
%%attnout_f32_launch:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%attnout_matmul_done:

%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%projection_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%projection_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%projection_checksum_loop
%%projection_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_projection_summary
    mov r12, [forward_loop_index]
    mov [summary_buf + 964 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 963 * 8]
    jmp %%projection_summary_done
%%frontier_projection_summary:
    mov r12, [forward_loop_index]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    jne %%frontier_projection_enabled
    mov [summary_buf + 1045 * 8], rbx
    WRITE_OUTPUT frontier_projection_disabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1043 * 8]
    jmp %%frontier_projection_matched
%%frontier_projection_enabled:
    mov [summary_buf + 1046 * 8], rbx
    WRITE_OUTPUT frontier_projection_enabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1044 * 8]
%%frontier_projection_matched:
    inc qword [summary_buf + 1047 * 8]
%%projection_summary_done:
%endif

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax

%ifdef FUSE_RACE
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 3 * 8], rax
%ifdef FUSE_RACE_ACTIVATION_CACHE
    PREPARE_FORWARD_ACTIVATION_VIEWS 0
    lea rax, [forward_mlp_res1_ptr]
    mov [kernel_args + 2 * 8], rax
    lea rax, [forward_mlp_ln2_ptr]
    mov [kernel_args + 3 * 8], rax
%endif
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_residual_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 4, 5, cu_func_residual_rmsnorm_warp_rows
%else
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
%endif
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%residual_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%residual_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%residual_checksum_loop
%%residual_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_residual_summary
    mov r12, [forward_loop_index]
    mov [summary_buf + 967 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 966 * 8]
    jmp %%residual_summary_done
%%frontier_residual_summary:
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    jne %%frontier_residual_enabled
    mov [summary_buf + 1050 * 8], rbx
    WRITE_OUTPUT frontier_res1_disabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1048 * 8]
    jmp %%frontier_residual_matched
%%frontier_residual_enabled:
    mov [summary_buf + 1051 * 8], rbx
    WRITE_OUTPUT frontier_res1_enabled_output_file, probe_out, RMS_PROBE_BYTES
    inc qword [summary_buf + 1049 * 8]
%%frontier_residual_matched:
    inc qword [summary_buf + 1052 * 8]
%%residual_summary_done:
%endif
%endmacro

%macro RECORD_FORWARD_MLP_CHECKSUM 4
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_summary
    mov r12, [forward_loop_index]
    imul r12, 5
    mov [summary_buf + 970 * 8 + r12 * 8 + %1 * 8], rbx
    inc qword [summary_buf + 969 * 8]
    jmp %%summary_done
%%frontier_summary:
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    jne %%frontier_enabled
    mov [summary_buf + 1054 * 8 + %1 * 8], rbx
    WRITE_OUTPUT %2, probe_out, %4
    jmp %%frontier_matched
%%frontier_enabled:
    mov [summary_buf + 1059 * 8 + %1 * 8], rbx
    WRITE_OUTPUT %3, probe_out, %4
%%frontier_matched:
    inc qword [summary_buf + 1053 * 8]
    inc qword [summary_buf + 1064 * 8]
%%summary_done:
%endmacro

%macro RUN_FORWARD_MLP 0
%ifdef FUSE_RACE_ACTIVATION_CACHE
    mov r13, [forward_loop_index]
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    PREPARE_FORWARD_ACTIVATION_VIEWS 1
    mov qword [forward_mlp_activation_fused], 0
%endif
%ifndef FUSE_RACE
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endif
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%ln2_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%ln2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%ln2_checksum_loop
%%ln2_checksum_done:
    RECORD_FORWARD_MLP_CHECKSUM 0, frontier_ln2_disabled_output_file, frontier_ln2_enabled_output_file, RMS_PROBE_BYTES
%endif

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_PARAM_SLOT * 8]
    cmp qword [forward_projection_frontier_mode], 0
    jne %%fc_weight_ready
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_fc_weight_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%%fc_weight_ready:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_PARAM_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_ln2_ptr]
%else
    lea rax, [d_ptrs + r10]
%endif
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_preactivation_ptr]
%else
    lea rax, [d_ptrs + r14]
%endif
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; frontier MLP fc on tensor cores in bf16: M=token_rows K=row_stride N=MLP_DIM
    cmp qword [forward_projection_frontier_mode], 0
    je %%fc_f32_launch
    cmp qword [d_frontier_proj_weight_bf16], 0
    jne %%fc_bf16_bufs_ready
    lea rdi, [d_frontier_proj_weight_bf16]
    mov rsi, FRONTIER_BF16_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_weight_bf16], 0
    je fail
    lea rdi, [d_frontier_proj_ln1_bf16]
    mov rsi, FRONTIER_BF16_ACT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_ln1_bf16], 0
    je fail
%%fc_bf16_bufs_ready:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_weight_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    ; --- resident bf16 weight mirror (fc): convert this layer's weight ONCE per
    ; outer step, reuse across the step's passes (bit-identical, fewer launches) ---
    mov r12, [forward_loop_index]
    mov [proj_wmirror_slot], r12
    mov rax, [fc_weight_mirror + r12*8]
    test rax, rax
    jnz %%fc_wmirror_alloced
    mov rsi, [frontier_proj_weight_count]
    shl rsi, 1
    lea rdi, [fc_weight_mirror + r12*8]
    call cuda_mem_alloc
    mov r12, [proj_wmirror_slot]
    cmp qword [fc_weight_mirror + r12*8], 0
    je fail
%%fc_wmirror_alloced:
    mov rax, [fc_weight_mirror_gen + r12*8]
    cmp rax, [weight_mirror_gen]
    je %%fc_wmirror_fresh
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [fc_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_proj_weight_count]
    mov [kernel_args + 2 * 8], rax
    mov rsi, [frontier_proj_weight_count]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    mov r12, [proj_wmirror_slot]
    mov rax, [weight_mirror_gen]
    mov [fc_weight_mirror_gen + r12*8], rax
%%fc_wmirror_fresh:
    ; fc activation stays f32; matmul_transb_mma_tiled_f32a converts it in-kernel
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [fc_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%fc_matmul_done
%%fc_f32_launch:
%endif
    SETUP_MATMUL_TRANSB_F32
%ifdef FUSE_RACE_ACTIVATION_CACHE
    ; Preserve the existing large-tile and numerical-policy selection. Only
    ; live training cache views receive both preactivation and activation.
    cmp qword [forward_activation_snapshot_active], 0
    je %%fc_activation_ready
    cmp qword [d_forward_activation_cache], 0
    je %%fc_activation_ready
    cmp byte [gen_active], 0
    jne %%fc_activation_ready
    cmp byte [val_active], 0
    jne %%fc_activation_ready
    cmp rdi, [cu_func_matmul_transb_async64_reg8x8]
    jne %%fc_activation_ready
    lea rax, [forward_mlp_activated_ptr]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_matmul_transb_async64_reg8x8_relu]
    mov qword [forward_mlp_activation_fused], 1
%%fc_activation_ready:
%endif
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%fc_matmul_done:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%fc_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_VALUES * 8]
    jge %%fc_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%fc_checksum_loop
%%fc_checksum_done:
    RECORD_FORWARD_MLP_CHECKSUM 1, frontier_mlp_fc_disabled_output_file, frontier_mlp_fc_enabled_output_file, MLP_PROBE_BYTES
%endif

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
%ifdef FUSE_RACE_ACTIVATION_CACHE
    cmp qword [forward_mlp_activation_fused], 0
    jne %%fc_activation_done
%endif
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_preactivation_ptr]
%else
    lea rax, [d_ptrs + r10]
%endif
    mov [kernel_args + 0 * 8], rax
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_activated_ptr]
%else
    lea rax, [d_ptrs + r11]
%endif
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_VALUES * 8]
    mov [kernel_args + 2 * 8], rax
%ifdef D24_BF16_ACT
    mov rdi, [cu_func_relu_squared_out_bf16]   ; write the MLP activation as bf16
%else
    mov rdi, [cu_func_relu_squared]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
%ifdef FUSE_RACE_ACTIVATION_CACHE
%%fc_activation_done:
%endif
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
%ifndef FUSE_RACE
%ifndef D24_BF16_ACT
    ; D24_BF16_ACT halves this buffer (bf16) -> the f32-sized probe DtoH would overflow it,
    ; so skip the diagnostic checksum (byte-identity gate doesn't apply in the bf16 regime).
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%activation_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_VALUES * 8]
    jge %%activation_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%activation_checksum_loop
%%activation_checksum_done:
    RECORD_FORWARD_MLP_CHECKSUM 2, frontier_mlp_activation_disabled_output_file, frontier_mlp_activation_enabled_output_file, MLP_PROBE_BYTES
%endif
%endif

    cmp qword [forward_recompute_mode], 0
    jne %%done

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_PARAM_SLOT * 8]
    cmp qword [forward_projection_frontier_mode], 0
    jne %%proj_weight_ready
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_proj_weight_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%%proj_weight_ready:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_PARAM_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_activated_ptr]
%else
    lea rax, [d_ptrs + r10]
%endif
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; frontier MLP proj on tensor cores in bf16: M=token_rows K=MLP_DIM N=row_stride
    cmp qword [forward_projection_frontier_mode], 0
    je %%mlpproj_f32_launch
    cmp qword [d_frontier_proj_weight_bf16], 0
    jne %%mlpproj_bf16_bufs_ready
    lea rdi, [d_frontier_proj_weight_bf16]
    mov rsi, FRONTIER_BF16_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_weight_bf16], 0
    je fail
    lea rdi, [d_frontier_proj_ln1_bf16]
    mov rsi, FRONTIER_BF16_ACT_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_proj_ln1_bf16], 0
    je fail
%%mlpproj_bf16_bufs_ready:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_weight_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_ln1_count], rax
    ; --- resident bf16 weight mirror (mlpproj): convert this layer's weight ONCE per
    ; outer step, reuse across the step's passes (bit-identical, fewer launches) ---
    mov r12, [forward_loop_index]
    mov [proj_wmirror_slot], r12
    mov rax, [mlpproj_weight_mirror + r12*8]
    test rax, rax
    jnz %%mlpproj_wmirror_alloced
    mov rsi, [frontier_proj_weight_count]
    shl rsi, 1
    lea rdi, [mlpproj_weight_mirror + r12*8]
    call cuda_mem_alloc
    mov r12, [proj_wmirror_slot]
    cmp qword [mlpproj_weight_mirror + r12*8], 0
    je fail
%%mlpproj_wmirror_alloced:
    mov rax, [mlpproj_weight_mirror_gen + r12*8]
    cmp rax, [weight_mirror_gen]
    je %%mlpproj_wmirror_fresh
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [mlpproj_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_proj_weight_count]
    mov [kernel_args + 2 * 8], rax
    mov rsi, [frontier_proj_weight_count]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    mov r12, [proj_wmirror_slot]
    mov rax, [weight_mirror_gen]
    mov [mlpproj_weight_mirror_gen + r12*8], rax
%%mlpproj_wmirror_fresh:
    ; mlpproj activation stays f32; matmul_transb_mma_tiled_f32a converts it in-kernel
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    mov r12, [proj_wmirror_slot]
    lea rax, [mlpproj_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
%ifdef D24_BF16_ACT
    mov rdi, [cu_func_matmul_transb_mma_tiled]   ; bf16 activation input (relu wrote bf16)
%else
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32a]
%endif
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp %%mlpproj_matmul_done
%%mlpproj_f32_launch:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%%mlpproj_matmul_done:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%proj_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%proj_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%proj_checksum_loop
%%proj_checksum_done:
    RECORD_FORWARD_MLP_CHECKSUM 3, frontier_mlp_projection_disabled_output_file, frontier_mlp_projection_enabled_output_file, RMS_PROBE_BYTES
%endif

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rax, [forward_mlp_res1_ptr]
%else
    lea rax, [d_ptrs + r10]
%endif
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%res2_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%res2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%res2_checksum_loop
%%res2_checksum_done:
    RECORD_FORWARD_MLP_CHECKSUM 4, frontier_res2_disabled_output_file, frontier_res2_enabled_output_file, RMS_PROBE_BYTES
%endif
%%done:
%endmacro

%macro RUN_FORWARD_TRANSITION 0
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je %%terminal

    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    COPY_LAYER_SCALAR_SEED_TO_RDI resid_lambda_seed_in, d_resid_lambda_seed
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    COPY_LAYER_SCALAR_SEED_TO_RDI x0_lambda_seed_in, d_x0_lambda_seed
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    COPY_INTERLAYER_X0_SEED_TO_RDI

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT * 8]
    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT * 8]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_ptrs + rbx]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_interlayer_blend]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r10]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%blend_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%blend_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%blend_checksum_loop
%%blend_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_blend_summary
    mov [summary_buf + 982 * 8], rbx
    jmp %%blend_summary_done
%%frontier_blend_summary:
    cmp r12, FORWARD_RESIDENCY_ROWS - 2
    jne %%blend_summary_done
    mov [summary_buf + 1067 * 8], rbx
    WRITE_OUTPUT frontier_transition_blend_output_file, probe_out, RMS_PROBE_BYTES
%endif
%%blend_summary_done:

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifdef FUSE_RACE
    jmp %%done
%else
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%norm_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge %%norm_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%norm_checksum_loop
%%norm_checksum_done:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_norm_summary
    mov [summary_buf + 983 * 8], rbx
    inc qword [summary_buf + 980 * 8]
    jmp %%done
%%frontier_norm_summary:
    inc qword [summary_buf + 1065 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 2
    jne %%done
    mov [summary_buf + 1068 * 8], rbx
    WRITE_OUTPUT frontier_transition_norm_output_file, probe_out, RMS_PROBE_BYTES
    jmp %%done
%endif
%%terminal:
    cmp qword [forward_projection_frontier_mode], 0
    jne %%frontier_terminal
    inc qword [summary_buf + 981 * 8]
    jmp %%done
%%frontier_terminal:
    inc qword [summary_buf + 1066 * 8]
%%done:
%endmacro

%macro RUN_ROTARY_QK 5
    mov r12, [%1 + %2 * 8]
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + ROTARY_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [%1 + ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [%1 + ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [%1 + ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax

    mov rdi, [cu_func_rotary_qk]
    mov rsi, [%1 + ROTARY_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [%1 + ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [%1 + %2 * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + ROTARY_OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%checksum_loop:
    cmp rcx, [%1 + ROTARY_OUTPUT_VALUES * 8]
    jge %%checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%checksum_loop
%%checksum_done:
    mov qword [summary_buf + %4 * 8], 1
    mov [summary_buf + %5 * 8], rbx
    WRITE_OUTPUT %3, probe_out, RMS_PROBE_BYTES
%endif
%endmacro

%macro RUN_ATTENTION_OUTPUT 6
    mov rax, [%1 + OUTPUT_LAYER_IDX * 8]
    cmp rax, [%2 + VALUE_LAYER_IDX * 8]
    jne fail
    cmp rax, [%1 + OUTPUT_LAYER_PARAM_ROW * 8]
    jne fail
    mov r14, rax
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [%1 + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_ROW * 8]
    jne fail
    mov rax, [%1 + OUTPUT_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_SLOT * 8]
    jne fail
    mov r10, [%1 + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    imul r10, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [%1 + OUTPUT_PROJ_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_PARAM_OFFSET * 8]
    cmp rax, [%1 + OUTPUT_PROJ_PARAM_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_COUNT * 8]
    cmp rax, [%1 + OUTPUT_WEIGHT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [%1 + OUTPUT_WEIGHT_BYTE_COUNT * 8]
    jne fail
    mov rax, [%1 + OUTPUT_INPUT_ROW * 8]
    cmp rax, [%2 + VALUE_ATTN_OUTPUT_ROW * 8]
    jne fail
    mov rax, [%1 + OUTPUT_INPUT_SLOT * 8]
    cmp rax, [%2 + VALUE_ATTN_OUTPUT_SLOT * 8]
    jne fail

    mov r12, [%1 + OUTPUT_PROJECTION_SLOT * 8]
    mov rax, [%1 + OUTPUT_PROJECTION_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_ATTN_PROJ_KIND
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail
    mov r13, [%1 + OUTPUT_RESIDUAL_INPUT_SLOT * 8]
    mov rax, [%1 + OUTPUT_RESIDUAL_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    cmp rbx, [%1 + OUTPUT_LAYER_IDX * 8]
    jne fail
    cmp r13, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r13]
    test rax, rax
    je fail
    mov r14, [%1 + OUTPUT_RES1_SLOT * 8]
    mov rax, [%1 + OUTPUT_RES1_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_RES1_KIND
    jne fail
    cmp r14, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rax, [%1 + OUTPUT_INPUT_DIM * 8]
    imul rax, [%1 + OUTPUT_DIM * 8]
    cmp rax, [%1 + OUTPUT_WEIGHT_VALUES * 8]
    jne fail
    mov rax, [%1 + OUTPUT_TOKEN_ROWS * 8]
    imul rax, [%1 + OUTPUT_DIM * 8]
    cmp rax, [%1 + OUTPUT_VALUES * 8]
    jne fail

    xor rcx, rcx
%%summary_copy_loop:
    cmp rcx, ATTENTION_OUTPUT_FIELDS
    jge %%summary_copy_done
    mov rax, [%1 + rcx * 8]
    mov [summary_buf + %3 * 8 + rcx * 8], rax
    inc rcx
    jmp %%summary_copy_loop
%%summary_copy_done:

    mov r10, [%1 + OUTPUT_PROJ_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [attention_output_weight_seed_in]
    mov rdx, [%1 + OUTPUT_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r10, [%1 + OUTPUT_PROJ_PARAM_SLOT * 8]
    mov r11, [%1 + OUTPUT_INPUT_SLOT * 8]
    mov r12, [%1 + OUTPUT_PROJECTION_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + OUTPUT_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + OUTPUT_INPUT_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [%1 + OUTPUT_DIM * 8]
    mov [kernel_args + 5 * 8], rax

    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [%1 + OUTPUT_PROJECTION_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%projection_checksum_loop:
    cmp rcx, [%1 + OUTPUT_VALUES * 8]
    jge %%projection_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%projection_checksum_loop
%%projection_checksum_done:
    mov qword [summary_buf + %4 * 8], 1
    mov [summary_buf + (%4 + 1) * 8], rbx
    WRITE_OUTPUT %5, probe_out, RMS_PROBE_BYTES
%endif

    mov r12, [%1 + OUTPUT_PROJECTION_SLOT * 8]
    mov r13, [%1 + OUTPUT_RESIDUAL_INPUT_SLOT * 8]
    mov r14, [%1 + OUTPUT_RES1_SLOT * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax

    mov rdi, [cu_func_residual_add]
    mov rsi, [%1 + OUTPUT_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [%1 + OUTPUT_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [%1 + OUTPUT_RES1_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [%1 + OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%res1_checksum_loop:
    cmp rcx, [%1 + OUTPUT_VALUES * 8]
    jge %%res1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%res1_checksum_loop
%%res1_checksum_done:
    mov qword [summary_buf + (%4 + 2) * 8], 1
    mov [summary_buf + (%4 + 3) * 8], rbx
    WRITE_OUTPUT %6, probe_out, RMS_PROBE_BYTES
%endif
%endmacro

%macro RUN_BLOCK_MLP 9
    mov rax, [%1 + BLOCK_LAYER_IDX * 8]
    cmp rax, [%2 + OUTPUT_LAYER_IDX * 8]
    jne fail
    cmp rax, [%1 + BLOCK_LAYER_PARAM_ROW * 8]
    jne fail
    mov rax, [%1 + BLOCK_RES1_INPUT_ROW * 8]
    cmp rax, [%2 + OUTPUT_RES1_ROW * 8]
    jne fail
    mov rax, [%1 + BLOCK_RES1_INPUT_SLOT * 8]
    cmp rax, [%2 + OUTPUT_RES1_SLOT * 8]
    jne fail
    mov rax, [%1 + BLOCK_TOKEN_ROWS * 8]
    imul rax, [%1 + BLOCK_MODEL_DIM * 8]
    cmp rax, [%1 + BLOCK_MODEL_VALUES * 8]
    jne fail
    mov rax, [%1 + BLOCK_TOKEN_ROWS * 8]
    imul rax, [%1 + BLOCK_MLP_DIM * 8]
    cmp rax, [%1 + BLOCK_MLP_VALUES * 8]
    jne fail
    mov r14, [%1 + BLOCK_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [%1 + BLOCK_FC_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_ROW * 8]
    jne fail
    mov rax, [%1 + BLOCK_FC_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_SLOT * 8]
    jne fail
    mov rax, [%1 + BLOCK_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_ROW * 8]
    jne fail
    mov rax, [%1 + BLOCK_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_SLOT * 8]
    jne fail

    xor rcx, rcx
%%summary_copy_loop:
    cmp rcx, BLOCK_MLP_FIELDS
    jge %%summary_copy_done
    mov rax, [%1 + rcx * 8]
    mov [summary_buf + %3 * 8 + rcx * 8], rax
    inc rcx
    jmp %%summary_copy_loop
%%summary_copy_done:

    mov r10, [%1 + BLOCK_RES1_INPUT_SLOT * 8]
    mov r12, [%1 + BLOCK_LN2_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [%1 + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + BLOCK_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [%1 + BLOCK_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [%1 + BLOCK_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [%1 + BLOCK_LN2_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%ln2_checksum_loop:
    cmp rcx, [%1 + BLOCK_MODEL_VALUES * 8]
    jge %%ln2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%ln2_checksum_loop
%%ln2_checksum_done:
    mov qword [summary_buf + %4 * 8], 1
    mov [summary_buf + (%4 + 1) * 8], rbx
    WRITE_OUTPUT %5, probe_out, RMS_PROBE_BYTES
%endif

    mov r10, [%1 + BLOCK_FC_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_fc_weight_seed_in]
    mov rdx, [%1 + BLOCK_FC_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov r10, [%1 + BLOCK_FC_PARAM_SLOT * 8]
    mov r11, [%1 + BLOCK_LN2_OUTPUT_SLOT * 8]
    mov r12, [%1 + BLOCK_FC_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [%1 + BLOCK_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [%1 + BLOCK_FC_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + BLOCK_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%fc_checksum_loop:
    cmp rcx, [%1 + BLOCK_MLP_VALUES * 8]
    jge %%fc_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%fc_checksum_loop
%%fc_checksum_done:
    mov qword [summary_buf + (%4 + 2) * 8], 1
    mov [summary_buf + (%4 + 3) * 8], rbx
    WRITE_OUTPUT %6, probe_out, MLP_PROBE_BYTES
%endif

    mov r12, [%1 + BLOCK_FC_OUTPUT_SLOT * 8]
    mov r13, [%1 + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [%1 + BLOCK_MLP_VALUES * 8]
    mov [kernel_args + 2 * 8], rax
    mov rdi, [cu_func_relu_squared]
    mov rsi, [%1 + BLOCK_ACTIVATION_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [%1 + BLOCK_ACTIVATION_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r13, [%1 + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r13]
    mov rdx, [%1 + BLOCK_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%activation_checksum_loop:
    cmp rcx, [%1 + BLOCK_MLP_VALUES * 8]
    jge %%activation_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%activation_checksum_loop
%%activation_checksum_done:
    mov qword [summary_buf + (%4 + 4) * 8], 1
    mov [summary_buf + (%4 + 5) * 8], rbx
    WRITE_OUTPUT %7, probe_out, MLP_PROBE_BYTES
%endif

    mov r10, [%1 + BLOCK_PROJ_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_proj_weight_seed_in]
    mov rdx, [%1 + BLOCK_PROJ_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov r10, [%1 + BLOCK_PROJ_PARAM_SLOT * 8]
    mov r11, [%1 + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
    mov r12, [%1 + BLOCK_PROJ_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [%1 + BLOCK_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [%1 + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [%1 + BLOCK_PROJ_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [%1 + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%proj_checksum_loop:
    cmp rcx, [%1 + BLOCK_MODEL_VALUES * 8]
    jge %%proj_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%proj_checksum_loop
%%proj_checksum_done:
    mov qword [summary_buf + (%4 + 6) * 8], 1
    mov [summary_buf + (%4 + 7) * 8], rbx
    WRITE_OUTPUT %8, probe_out, RMS_PROBE_BYTES
%endif

    mov r12, [%1 + BLOCK_PROJ_OUTPUT_SLOT * 8]
    mov r13, [%1 + BLOCK_RES1_INPUT_SLOT * 8]
    mov r14, [%1 + BLOCK_RES2_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [%1 + BLOCK_MODEL_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [%1 + BLOCK_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [%1 + BLOCK_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r14, [%1 + BLOCK_RES2_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [%1 + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
%%res2_checksum_loop:
    cmp rcx, [%1 + BLOCK_MODEL_VALUES * 8]
    jge %%res2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp %%res2_checksum_loop
%%res2_checksum_done:
    mov qword [summary_buf + (%4 + 8) * 8], 1
    mov [summary_buf + (%4 + 9) * 8], rbx
    WRITE_OUTPUT %9, probe_out, RMS_PROBE_BYTES
%endif
%endmacro

_start:
    mov rdi, rsp
    call evaluation_parse_arguments
%ifdef FUSE_KLOOP
    mov rax, [rsp]
    lea rax, [rsp + rax*8 + 16]
    mov [training_environment], rax
    call training_state_environment
%endif
    ; .bss 2GB diet: the large host mirrors live in anonymous mmaps (zero-filled
    ; like bss) so wide token-row profiles stay under the R_X86_64_32S limit.
    MMAP_HOST_BUF value_stream_carried_seed_ptr, D24_LAYER_COUNT * layer3_value_stream_seed_in_size
    MMAP_HOST_BUF adamw_value_stream_accum_ptr, ADAMW_VE_ACCUM_BYTES
    MMAP_HOST_BUF adamw_x0_grad_accum, ADAMW_X0_ACCUM_BYTES
    MMAP_HOST_BUF microbatch_frontier_seed_host, (RMS_PROBE_VALUES * 4)
    MMAP_HOST_BUF adamw_lm_head_grad_accum_ptr, (LM_HEAD_SAMPLE_VALUES * 4)
    MMAP_HOST_BUF lm_head_logit_out_ptr, (LM_HEAD_LOGIT_VALUES * 4)
    MMAP_HOST_BUF lm_head_grad_out_ptr, (LM_HEAD_SAMPLE_VALUES * 4)
    MMAP_HOST_BUF backward_all_mlp_fc_samples_ptr, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_VALUES * 4)
    MMAP_HOST_BUF backward_all_value_stream_samples_ptr, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_VALUES * 4)
%ifdef FUSE_KLOOP
    MMAP_HOST_BUF kloop_wte_seed_ptr, (LM_HEAD_WEIGHT_VALUES * 4)
%endif
    ; lean training mode: when the launcher drops a marker file, skip the
    ; verification-only probe/sample file writes (kept: gradient images, CE
    ; losses, AdamW-side mean gradients). dtoh readbacks and checksums still
    ; run so every internal consistency cross-check stays intact — lean only
    ; changes what is emitted, never what is computed.
    mov rdi, lean_marker_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .lean_marker_absent
    mov rdi, rax
    call sys_close
    mov byte [lean_mode], 1
.lean_marker_absent:
    call load_runtime_manifest
%ifdef TOKEN_EMBEDDINGS
    ; Native model state must include the initial/full checkpoint parameter
    ; image and a real value-table lookup plan, before any numerical work.
    cmp byte [ve_active], 1
    jne fail
    cmp qword [ve_table_fd], 0
    jl fail
    cmp qword [value_stream_in + VALUE_STREAM_MODEL_DIM * 8], D24_HIDDEN_DIM
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_VALUES * 8]
    xor edx, edx
    div qword [value_stream_in + VALUE_STREAM_MODEL_DIM * 8]
    test rdx, rdx
    jnz fail
    cmp rax, D24_VOCAB_SIZE
    jne fail
%endif
    cmp byte [evaluation_requested], 0
    jne .evaluation_mode
    call load_dataloader_manifest
    call load_generation_manifest
    jmp .execution_mode_ready
.evaluation_mode:
    call evaluation_begin
.execution_mode_ready:
%ifdef FUSE_KLOOP
    call training_state_prepare
    ; A new training invocation owns the shared checkpoint output paths. Any
    ; failure must leave no receipt permitting promotion of partial/stale data.
    cmp byte [gen_active], 0
    jne .receipt_preserved
    call invalidate_checkpoint_receipt
.receipt_preserved:
%endif
    xor rcx, rcx
    xor r8, r8 ; total pseudo-allocated bytes
.persistent_loop:
    cmp rcx, ALLOCATION_PLAN_ROWS
    jge .persistent_done

    mov r10, rcx
    imul r10, ALLOCATION_PLAN_ROW_BYTES

    mov r11, [allocation_plan_in + r10 + ALLOC_DEVICE_SLOT * 8]
    test r11, 7
    jne fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    jne fail

    mov rax, [allocation_plan_in + r10 + ALLOC_COUNT * 8]
    cmp rax, 0
    jle fail
    shl rax, 2
    cmp rax, [allocation_plan_in + r10 + ALLOC_BYTE_COUNT * 8]
    jne fail

    mov rbx, PSEUDO_BASE
    add rbx, r8
    mov [d_ptrs + r11], rbx
    add r8, rax

    inc rcx
    jmp .persistent_loop
.persistent_done:
    cmp rcx, ALLOCATION_PLAN_ROWS
    jne fail

    xor rcx, rcx
.workspace_loop:
    cmp rcx, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge .workspace_done

    mov r10, rcx
    imul r10, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES

    mov r11, [activation_workspace_plan_in + r10 + ACT_WORKSPACE_SLOT * 8]
    test r11, 7
    jne fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    jne fail

    mov rax, [activation_workspace_plan_in + r10 + ACT_ELEMENT_COUNT * 8]
    cmp rax, 0
    jle fail
%ifdef D24_BF16_ACT
    ; bf16 activation slots store element*2 bytes; f32/i32 slots element*4.
    cmp qword [activation_workspace_plan_in + r10 + ACT_DTYPE_ID * 8], 2
    jne .ws_bytes_f32
    shl rax, 1
    jmp .ws_bytes_ready
.ws_bytes_f32:
    shl rax, 2
.ws_bytes_ready:
%else
    shl rax, 2
%endif
    cmp rax, [activation_workspace_plan_in + r10 + ACT_BYTE_COUNT * 8]
    jne fail

    mov rbx, PSEUDO_BASE
    add rbx, r8
    mov [d_ptrs + r11], rbx
    add r8, rax

    inc rcx
    jmp .workspace_loop
.workspace_done:
    cmp rcx, ACTIVATION_WORKSPACE_PLAN_ROWS
    jne fail

    xor rcx, rcx
    xor r9, r9 ; value-embed layer count
    xor r12, r12 ; first layer Q pointer
    xor r13, r13 ; last layer MLP projection pointer
.layer_loop:
    cmp rcx, LAYER_PARAM_INDEX_ROWS
    jge .layer_done

    mov r10, rcx
    imul r10, LAYER_PARAM_INDEX_ROW_BYTES

    mov rax, [layer_param_index_in + r10 + LAYER_LAYER_IDX * 8]
    cmp rax, rcx
    jne fail

    mov rax, [layer_param_index_in + r10 + LAYER_HAS_VALUE_EMBED * 8]
    add r9, rax

    mov r11, [layer_param_index_in + r10 + LAYER_Q_SLOT * 8]
    cmp r11, 0
    jl fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    test rcx, rcx
    jne .not_first_layer
    mov r12, rax
.not_first_layer:

    cmp rcx, LAYER_PARAM_INDEX_ROWS - 1
    jne .not_last_layer
    mov r11, [layer_param_index_in + r10 + LAYER_MLP_PROJ_SLOT * 8]
    cmp r11, 0
    jl fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov r13, [d_ptrs + r11]
    test r13, r13
    je fail
.not_last_layer:

    inc rcx
    jmp .layer_loop
.layer_done:
    cmp rcx, LAYER_PARAM_INDEX_ROWS
    jne fail
    cmp r9, D24_VALUE_EMBED_LAYERS
    jne fail
    test r12, r12
    je fail
    test r13, r13
    je fail

    xor rcx, rcx
    xor r14, r14
.policy_validate_loop:
    cmp rcx, RUNTIME_POLICY_ROWS
    jge .policy_validate_done

    mov r10, rcx
    imul r10, RUNTIME_POLICY_ROW_BYTES

    mov rax, [runtime_policy_in + r10 + POLICY_VERSION * 8]
    cmp rax, 1
    jne fail
    mov rax, [runtime_policy_in + r10 + POLICY_PERSISTENT_ROW_MAX_BYTES * 8]
    cmp rax, 0
    jle fail
    mov rbx, [runtime_policy_in + r10 + POLICY_RESIDENCY_CAP_BYTES * 8]
    cmp rbx, 0
    jle fail
    cmp rax, rbx
    jg fail
    cmp rbx, r14
    jle fail
    mov r14, rbx
    mov rax, [runtime_policy_in + r10 + POLICY_WORKSPACE_ROW_MAX_BYTES * 8]
    cmp rax, 0
    jle fail
    cmp rax, rbx
    jg fail
    mov rax, [runtime_policy_in + r10 + POLICY_REQUIRE_CAP_WITHIN_FREE_BYTES * 8]
    cmp rax, 1
    jne fail
    mov rax, [runtime_policy_in + r10 + POLICY_ALLOCATION_TIER_ID * 8]
    cmp rax, rcx
    jne fail
    mov rax, [runtime_policy_in + r10 + POLICY_PERSISTENT_ALLOCATION_ROWS * 8]
    cmp rax, ALLOCATION_PLAN_ROWS
    jne fail
    mov rax, [runtime_policy_in + r10 + POLICY_ACTIVATION_WORKSPACE_ROWS * 8]
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jne fail

    inc rcx
    jmp .policy_validate_loop
.policy_validate_done:

    mov qword [summary_buf + 0 * 8], ALLOCATION_PLAN_ROWS
    mov qword [summary_buf + 1 * 8], ACTIVATION_WORKSPACE_PLAN_ROWS
    mov rax, ALLOCATION_PLAN_ROWS + ACTIVATION_WORKSPACE_PLAN_ROWS
    mov [summary_buf + 2 * 8], rax
    mov [summary_buf + 3 * 8], r8
    mov qword [summary_buf + 4 * 8], LAYER_PARAM_INDEX_ROWS
    mov [summary_buf + 5 * 8], r9
    mov [summary_buf + 6 * 8], r12
    mov [summary_buf + 7 * 8], r13
    mov qword [summary_buf + 8 * 8], 0
    mov qword [summary_buf + 9 * 8], 0
    mov qword [summary_buf + 10 * 8], 0
    mov qword [summary_buf + 11 * 8], 0
    mov qword [summary_buf + 12 * 8], 0
    mov qword [summary_buf + 13 * 8], 0
    mov qword [summary_buf + 14 * 8], 0
    mov qword [summary_buf + 15 * 8], 0
    mov qword [summary_buf + 16 * 8], 0
    mov qword [summary_buf + 17 * 8], 0
    mov qword [summary_buf + 18 * 8], 0
    mov qword [summary_buf + 19 * 8], 0
    mov qword [summary_buf + 20 * 8], 0
    mov qword [summary_buf + 21 * 8], 0
    mov qword [summary_buf + 22 * 8], 0
    mov qword [summary_buf + 23 * 8], 0
    mov qword [summary_buf + 24 * 8], 0
    mov qword [summary_buf + 25 * 8], 0
    mov qword [summary_buf + 26 * 8], 0
    mov qword [summary_buf + 27 * 8], 0
    mov qword [summary_buf + 28 * 8], 0
    mov qword [summary_buf + 29 * 8], 0
    mov qword [summary_buf + 30 * 8], 0
    mov qword [summary_buf + 31 * 8], 0
    mov qword [summary_buf + 32 * 8], 0
    mov qword [summary_buf + 33 * 8], 0
    mov qword [summary_buf + 34 * 8], 0
    mov qword [summary_buf + 35 * 8], 0
    mov qword [summary_buf + 36 * 8], 0
    mov qword [summary_buf + 37 * 8], 0
    mov qword [summary_buf + 38 * 8], 0
    mov qword [summary_buf + 39 * 8], 0
    mov qword [summary_buf + 40 * 8], 0
    mov qword [summary_buf + 41 * 8], 0
    mov qword [summary_buf + 42 * 8], 0
    mov qword [summary_buf + 43 * 8], 0
    mov qword [summary_buf + 44 * 8], 0
    mov qword [summary_buf + 45 * 8], 0
    mov qword [summary_buf + 46 * 8], 0
    mov qword [summary_buf + 47 * 8], 0
    mov qword [summary_buf + 48 * 8], 0
    mov qword [summary_buf + 49 * 8], 0
    mov qword [summary_buf + 50 * 8], 0
    mov qword [summary_buf + 51 * 8], 0
    mov qword [summary_buf + 52 * 8], 0
    mov qword [summary_buf + 53 * 8], 0
    mov qword [summary_buf + 54 * 8], 0
    mov qword [summary_buf + 55 * 8], 0
    mov qword [summary_buf + 56 * 8], 0
    mov qword [summary_buf + 57 * 8], 0
    mov qword [summary_buf + 58 * 8], 0
    mov qword [summary_buf + 59 * 8], 0
    mov qword [summary_buf + 60 * 8], 0
    mov qword [summary_buf + 61 * 8], 0
    mov qword [summary_buf + 62 * 8], 0
    mov qword [summary_buf + 63 * 8], 0
    mov qword [summary_buf + 64 * 8], 0
    mov qword [summary_buf + 65 * 8], 0
    mov qword [summary_buf + 66 * 8], 0
    mov qword [summary_buf + 67 * 8], 0
    mov qword [summary_buf + 68 * 8], 0
    mov qword [summary_buf + 69 * 8], 0
    mov qword [summary_buf + 70 * 8], 0
    mov qword [summary_buf + 71 * 8], 0
    mov qword [summary_buf + 72 * 8], 0
    mov qword [summary_buf + 73 * 8], 0
    mov qword [summary_buf + 74 * 8], 0
    mov qword [summary_buf + 75 * 8], 0
    mov qword [summary_buf + 76 * 8], 0
    mov qword [summary_buf + 77 * 8], 0
    mov qword [summary_buf + 78 * 8], 0
    mov qword [summary_buf + 79 * 8], 0
    mov qword [summary_buf + 80 * 8], 0
    mov qword [summary_buf + 81 * 8], 0
    mov qword [summary_buf + 82 * 8], 0
    mov qword [summary_buf + 83 * 8], 0
    mov qword [summary_buf + 84 * 8], 0
    mov qword [summary_buf + 85 * 8], 0
    mov qword [summary_buf + 86 * 8], 0
    mov qword [summary_buf + 87 * 8], 0
    mov qword [summary_buf + 88 * 8], 0
    mov qword [summary_buf + 89 * 8], 0
    mov qword [summary_buf + 90 * 8], 0
    mov qword [summary_buf + 91 * 8], 0
    mov qword [summary_buf + 92 * 8], 0
    mov qword [summary_buf + 93 * 8], 0
    mov qword [summary_buf + 94 * 8], 0
    mov qword [summary_buf + 95 * 8], 0
    mov qword [summary_buf + 96 * 8], 0
    mov qword [summary_buf + 97 * 8], 0
    mov qword [summary_buf + 98 * 8], 0
    mov qword [summary_buf + 99 * 8], 0
    mov qword [summary_buf + 100 * 8], 0
    mov qword [summary_buf + 101 * 8], 0
    mov qword [summary_buf + 102 * 8], 0
    mov qword [summary_buf + 103 * 8], 0
    mov qword [summary_buf + 104 * 8], 0
    mov qword [summary_buf + 105 * 8], 0
    mov qword [summary_buf + 106 * 8], 0
    mov qword [summary_buf + 107 * 8], 0
    mov qword [summary_buf + 108 * 8], 0

    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
%if D24_DP_WORLD > 1
    mov rsi, D24_DP_RANK           ; DP+IPC: all P2P GPUs visible to every rank; use device=rank
%else
    xor rsi, rsi
%endif
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create

%ifdef FUSE_KLOOP
%ifdef FUSE_RACE
    ; This resident invocation submits all execution on its one context's
    ; null stream, so returned small scratch blocks can be reused in order.
    mov rdi, [cu_ctx]
    call cuda_cache_enable
%endif
%endif

%ifdef FUSE_RACE
    lea rdi, [d_value_stream_seed_table]
    mov rsi, D24_LAYER_COUNT * layer3_value_stream_seed_in_size
    call cuda_mem_alloc
    xor r12, r12
.race_value_stream_seed_upload_loop:
    cmp r12, D24_LAYER_COUNT
    jge .race_value_stream_seed_upload_done
    mov rdi, [d_value_stream_seed_table]
    mov rax, r12
    imul rax, layer3_value_stream_seed_in_size
    add rdi, rax
    lea rsi, [value_stream_seed_layer_table]
    mov rsi, [rsi + r12 * 8]
    test rsi, rsi
    je fail
    mov rdx, layer3_value_stream_seed_in_size
    call cuda_memcpy_htod
    inc r12
    jmp .race_value_stream_seed_upload_loop
.race_value_stream_seed_upload_done:
    lea rdi, [d_interlayer_x0_seed]
    mov rsi, interlayer_x0_seed_in_size
    call cuda_mem_alloc
    mov rdi, [d_interlayer_x0_seed]
    lea rsi, [interlayer_x0_seed_in]
    mov rdx, interlayer_x0_seed_in_size
    call cuda_memcpy_htod
    lea rdi, [d_resid_lambda_seed]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_resid_lambda_seed], 0
    je fail
    mov rdi, [d_resid_lambda_seed]
    lea rsi, [resid_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
    lea rdi, [d_x0_lambda_seed]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_x0_lambda_seed], 0
    je fail
    mov rdi, [d_x0_lambda_seed]
    lea rsi, [x0_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
%endif

    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data
    lea rdi, [cu_func]
    mov rsi, [cu_module]
    lea rdx, [kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_gate]
    mov rsi, [cu_module]
    lea rdx, [value_gate_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_stream]
    mov rsi, [cu_module]
    lea rdx, [value_stream_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_residual_f32]
    mov rsi, [cu_module]
    lea rdx, [value_residual_f32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_accum]
    mov rsi, [cu_module]
    lea rdx, [value_accum_kernel_name]
    call cuda_module_get_function
%if D24_INRUNTIME_REDUCE
    lea rdi, [cu_func_scalar_mul]
    mov rsi, [cu_module]
    lea rdx, [reduce_scalar_mul_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    lea rdi, [cu_func_token_scatter]
    mov rsi, [cu_module]
    lea rdx, [token_scatter_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_accum]
    mov rsi, [cu_module]
    lea rdx, [reduce_accum_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_scale_accum]
    mov rsi, [cu_module]
    lea rdx, [reduce_scale_accum_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_value_residual]
    mov rsi, [cu_module]
    lea rdx, [value_residual_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rmsnorm]
    mov rsi, [cu_module]
    lea rdx, [rmsnorm_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rmsnorm_warp_rows]
    mov rsi, [cu_module]
    lea rdx, [rmsnorm_warp_rows_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rotary_qk]
    mov rsi, [cu_module]
    lea rdx, [rotary_qk_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rotary_qk_pair]
    mov rsi, [cu_module]
    lea rdx, [rotary_qk_pair_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_QKV_CACHE
    lea rdi, [cu_func_rotary_qk_pair_out]
    mov rsi, [cu_module]
    lea rdx, [rotary_qk_pair_out_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_rotary_qk_backward_pair]
    mov rsi, [cu_module]
    lea rdx, [rotary_qk_backward_pair_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rotary_qk_backward]
    mov rsi, [cu_module]
    lea rdx, [rotary_qk_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [attention_scores_f32_bf16out_kernel_name]
%else
    lea rdx, [attention_scores_kernel_name]
%endif
    call cuda_module_get_function
%ifdef D24_BLOCK_DIAG
    lea rdi, [cu_func_attention_scores_f32_bdiag]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_f32_bdiag_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_attention_scores_window_tiled]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_window_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores_tiled]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [attention_scores_f32_tiled_bf16out_kernel_name]
%else
    lea rdx, [attention_scores_tiled_kernel_name]
%endif
    call cuda_module_get_function
%ifdef D24_BLOCK_DIAG
    lea rdi, [cu_func_attention_scores_f32_tiled_bdiag]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_f32_tiled_bdiag_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_softmax]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [softmax_bf16in_kernel_name]
%else
    lea rdx, [softmax_kernel_name]
%endif
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value]
    mov rsi, [cu_module]
    lea rdx, [attention_value_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_register]
    mov rsi, [cu_module]
    lea rdx, [attention_value_register_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_colreduce_register]
    mov rsi, [cu_module]
    lea rdx, [attention_colreduce_register_kernel_name]
    call cuda_module_get_function
%ifdef D24_BATCHED_TRAINING
    lea rdi, [cu_func_attention_value_pipeline]
    mov rsi, [cu_module]
    lea rdx, [attention_value_pipeline_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_colreduce_pipeline]
    mov rsi, [cu_module]
    lea rdx, [attention_colreduce_pipeline_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_attention_value_tiled]
    mov rsi, [cu_module]
    lea rdx, [attention_value_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_mma]
    mov rsi, [cu_module]
    lea rdx, [attention_value_mma_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_kv_cache_append]
    mov rsi, [cu_module]
    lea rdx, [kv_cache_append_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_kv_cache_decode]
    mov rsi, [cu_module]
    lea rdx, [kv_cache_decode_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_kv_cache_decode_tiled64]
    mov rsi, [cu_module]
    lea rdx, [kv_cache_decode_tiled64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_backward_probs]
    mov rsi, [cu_module]
    lea rdx, [attention_value_backward_probs_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_backward_probs_window_tiled]
    mov rsi, [cu_module]
    lea rdx, [attention_value_backward_probs_window_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_backward_probs_tiled]
    mov rsi, [cu_module]
    lea rdx, [attention_value_backward_probs_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_value_backward_v]
    mov rsi, [cu_module]
    lea rdx, [attention_value_backward_v_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_backward_colreduce_tiled]
    mov rsi, [cu_module]
    lea rdx, [attention_backward_colreduce_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [softmax_backward_bf16out_kernel_name]
%else
    lea rdx, [softmax_backward_kernel_name]
%endif
    call cuda_module_get_function
    lea rdi, [cu_func_attention_score_mask_backward]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [attention_score_mask_backward_bf16_kernel_name]
%else
    lea rdx, [attention_score_mask_backward_kernel_name]
%endif
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores_backward_q]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_backward_q_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores_backward_k]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_backward_k_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_residual_gate_backward]
    mov rsi, [cu_module]
    lea rdx, [value_residual_gate_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_residual_backward_ln1]
    mov rsi, [cu_module]
    lea rdx, [value_residual_backward_ln1_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_residual_backward_gate]
    mov rsi, [cu_module]
    lea rdx, [value_residual_backward_gate_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_value_residual_backward_stream]
    mov rsi, [cu_module]
    lea rdx, [value_residual_backward_stream_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_row]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_row_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_tiled64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_tiled64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_small16]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_small16_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rdi, [cu_func_copy_block_activations]
    mov rsi, [cu_module]
    lea rdx, [copy_block_activations_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_copy_cached_slices]
    mov rsi, [cu_module]
    lea rdx, [copy_cached_slices_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_matmul_transb_small]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_small_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_async64x32]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_async64x32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_async64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_async64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_async64_reg8x8]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_async64_reg8x8_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_ACTIVATION_CACHE
    lea rdi, [cu_func_matmul_transb_async64_reg8x8_relu]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_async64_reg8x8_relu_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_matmul_transb_tiled128]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_tiled128_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores_mma]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_mma_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_scores_mma_f32qk]
    mov rsi, [cu_module]
%ifdef D24_BF16_ACT
    lea rdx, [attention_scores_mma_f32qk_bf16out_kernel_name]
%else
    lea rdx, [attention_scores_mma_f32qk_kernel_name]
%endif
    call cuda_module_get_function
%ifdef D24_BLOCK_DIAG
    lea rdi, [cu_func_attention_scores_mma_f32qk_bdiag]
    mov rsi, [cu_module]
    lea rdx, [attention_scores_mma_f32qk_bdiag_kernel_name]
    call cuda_module_get_function
%endif
%ifdef D24_BLOCK_DIAG
    ; block-diagonal sub-sequence length; masks scores across sub-sequence
    ; boundaries (score[i][j]=-inf when i/SubSeqLen != j/SubSeqLen). Defaults to
    ; the full seq_len, which is a no-op (SubSeqLen >= token_rows).
%ifndef D24_SUBSEQ_LEN
%define D24_SUBSEQ_LEN D24_SEQ_LEN
%endif
    mov qword [bdiag_subseq_len], D24_SUBSEQ_LEN
%endif
%ifdef D24_BF16_ACT
    lea rdi, [cu_func_attention_value_tiled_bf16in]
    mov rsi, [cu_module]
    lea rdx, [attention_value_tiled_bf16in_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_attention_backward_colreduce_tiled_bf16in]
    mov rsi, [cu_module]
    lea rdx, [attention_backward_colreduce_tiled_bf16in_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_gather_rows_f32]
    mov rsi, [cu_module]
    lea rdx, [gather_rows_f32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_bf16]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_bf16_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_tiled]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_tiled_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_tiled_f32a]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_tiled_f32a_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_tiled_f32both_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_f32_to_bf16]
    mov rsi, [cu_module]
    lea rdx, [f32_to_bf16_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a_tile64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_tile64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a_reg32]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_reg32_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    lea rdi, [cu_func_matmul_transb_backward_a_reg32_relu]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_reg32_relu_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_matmul_transb_backward_a_reg8]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_reg8_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a_tile16]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_tile16_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a_tile32]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_tile32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile64_reduce]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile64_reduce_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile16]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile16_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile16_reduce]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile16_reduce_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile32]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile32_long]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile32_long_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile64_reg32]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile64_reg32_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile32_reduce]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile32_reduce_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile32_long_reduce]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile32_long_reduce_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tile64_reg32_reduce]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tile64_reg32_reduce_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_a_tiled64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_a_tiled64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_backward_b_tiled64]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_backward_b_tiled64_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_backward_a]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_backward_a_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_backward_a_f32a]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_backward_a_f32a_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_backward_b]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_backward_b_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_matmul_transb_mma_backward_b_f32both]
    mov rsi, [cu_module]
    lea rdx, [matmul_transb_mma_backward_b_f32both_kernel_name]
    call cuda_module_get_function
%ifdef FUSE_RACE_REGISTER_CE
    lea rdi, [cu_func_ce_loss_grad]
    mov rsi, [cu_module]
    lea rdx, [ce_loss_grad_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_ce_grad]
    mov rsi, [cu_module]
    lea rdx, [ce_grad_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_ce_loss_rows]
    mov rsi, [cu_module]
    lea rdx, [ce_loss_rows_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_relu_squared]
    mov rsi, [cu_module]
    lea rdx, [relu_squared_kernel_name]
    call cuda_module_get_function
%ifdef D24_BF16_ACT
    lea rdi, [cu_func_relu_squared_out_bf16]
    mov rsi, [cu_module]
    lea rdx, [relu_squared_out_bf16_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_relu_squared_backward]
    mov rsi, [cu_module]
    lea rdx, [relu_squared_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_residual_rmsnorm]
    mov rsi, [cu_module]
    lea rdx, [residual_rmsnorm_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_residual_rmsnorm_warp_rows]
    mov rsi, [cu_module]
    lea rdx, [residual_rmsnorm_warp_rows_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rmsnorm_backward_residual]
    mov rsi, [cu_module]
    lea rdx, [rmsnorm_backward_residual_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rmsnorm_backward_residual_warp_rows]
    mov rsi, [cu_module]
    lea rdx, [rmsnorm_backward_residual_warp_rows_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_window_register]
    mov rsi, [cu_module]
    lea rdx, [softmax_window_register_kernel_name]
    call cuda_module_get_function
%ifdef D24_BATCHED_TRAINING
    lea rdi, [cu_func_softmax_medium_window_stores]
    mov rsi, [cu_module]
    lea rdx, [softmax_medium_window_stores_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_medium_window_stores]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_medium_window_stores_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_window_256]
    mov rsi, [cu_module]
    lea rdx, [softmax_window_256_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_window_256]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_window_256_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_window_512]
    mov rsi, [cu_module]
    lea rdx, [softmax_window_512_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_window_512]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_window_512_kernel_name]
    call cuda_module_get_function
%endif
    lea rdi, [cu_func_softmax_window_stores]
    mov rsi, [cu_module]
    lea rdx, [softmax_window_stores_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_long_register]
    mov rsi, [cu_module]
    lea rdx, [softmax_long_register_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_long_register]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_long_register_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_window_register]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_window_register_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_window_stores]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_window_stores_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_mask_long_register]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_mask_long_register_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_softmax_backward_mask]
    mov rsi, [cu_module]
    lea rdx, [softmax_backward_mask_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_rmsnorm_backward]
    mov rsi, [cu_module]
    lea rdx, [rmsnorm_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_residual_add]
    mov rsi, [cu_module]
    lea rdx, [residual_add_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_interlayer_blend]
    mov rsi, [cu_module]
    lea rdx, [interlayer_blend_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_interlayer_blend_backward]
    mov rsi, [cu_module]
    lea rdx, [interlayer_blend_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_interlayer_blend_scalar_backward]
    mov rsi, [cu_module]
    lea rdx, [interlayer_blend_scalar_backward_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_interlayer_blend_backward_prepare]
    mov rsi, [cu_module]
    lea rdx, [interlayer_blend_backward_prepare_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_interlayer_blend_scalar_prepared]
    mov rsi, [cu_module]
    lea rdx, [interlayer_blend_scalar_prepared_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_microbatch]
    mov rsi, [cu_module]
    lea rdx, [microbatch_kernel_name]
    call cuda_module_get_function
    lea rdi, [cu_func_embedding_batch]
    mov rsi, [cu_module]
    lea rdx, [embedding_batch_kernel_name]
    call cuda_module_get_function

    lea rdi, [summary_buf + 16 * 8]
    lea rsi, [summary_buf + 17 * 8]
    call cuda_mem_get_info
    mov rax, [summary_buf + 16 * 8]
    mov rbx, [runtime_policy_in + POLICY_RESIDENCY_CAP_BYTES * 8]
    cmp rax, rbx
    jb fail

    xor rcx, rcx
    xor r10, r10
.policy_select_loop:
    cmp rcx, RUNTIME_POLICY_ROWS
    jge .policy_select_done
    mov r11, rcx
    imul r11, RUNTIME_POLICY_ROW_BYTES
    mov rax, [summary_buf + 16 * 8]
    cmp rax, [runtime_policy_in + r11 + POLICY_RESIDENCY_CAP_BYTES * 8]
    jb .policy_select_next
    mov r10, r11
.policy_select_next:
    inc rcx
    jmp .policy_select_loop
.policy_select_done:
    mov [active_policy_offset], r10
    mov rax, [runtime_policy_in + r10 + POLICY_RESIDENCY_CAP_BYTES * 8]
    mov [summary_buf + 20 * 8], rax
    mov qword [summary_buf + 21 * 8], 1
    mov rax, [runtime_policy_in + r10 + POLICY_ALLOCATION_TIER_ID * 8]
    mov [summary_buf + 22 * 8], rax
    mov rax, [runtime_policy_in + r10 + POLICY_PERSISTENT_ROW_MAX_BYTES * 8]
    mov [summary_buf + 23 * 8], rax
    mov rax, [runtime_policy_in + r10 + POLICY_WORKSPACE_ROW_MAX_BYTES * 8]
    mov [summary_buf + 24 * 8], rax
    mov rax, r10
    xor rdx, rdx
    mov rbx, RUNTIME_POLICY_ROW_BYTES
    div rbx
    mov [summary_buf + 25 * 8], rax

    xor r12, r12
    xor rbx, rbx
.real_persistent_alloc_loop:
    cmp r12, ALLOCATION_PLAN_ROWS
    jge .real_persistent_alloc_done

    mov r13, r12
    imul r13, ALLOCATION_PLAN_ROW_BYTES
    mov r15, [allocation_plan_in + r13 + ALLOC_BYTE_COUNT * 8]
    cmp r15, SMALL_PERSISTENT_ROW_MAX_BYTES
    jle .real_persistent_selected
    mov rax, [allocation_plan_in + r13 + ALLOC_TOPOLOGY_ROW * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_FC_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [attention_projection_in + ATTN_Q_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [attention_projection_in + ATTN_K_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [attention_projection_in + ATTN_V_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_attention_projection_in + ATTN_Q_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_attention_projection_in + ATTN_K_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_attention_projection_in + ATTN_V_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [attention_output_in + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_attention_output_in + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [block_mlp_in + BLOCK_FC_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [block_mlp_in + BLOCK_PROJ_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_block_mlp_in + BLOCK_FC_TOPOLOGY_ROW * 8]
    je .real_persistent_required_row
    cmp rax, [layer3_block_mlp_in + BLOCK_PROJ_TOPOLOGY_ROW * 8]
    jne .real_persistent_alloc_next
.real_persistent_required_row:
    mov rax, [allocation_plan_in + r13 + ALLOC_BUFFER_KIND_ID * 8]
    cmp rax, BUFFER_KIND_PARAM
    jne .real_persistent_alloc_next
.real_persistent_selected:
    mov rax, [active_policy_offset]
    cmp r15, [runtime_policy_in + rax + POLICY_PERSISTENT_ROW_MAX_BYTES * 8]
    jg .real_persistent_alloc_next
    mov rax, [summary_buf + 9 * 8]
    add rax, r15
    mov rbx, [active_policy_offset]
    cmp rax, [runtime_policy_in + rbx + POLICY_RESIDENCY_CAP_BYTES * 8]
    jg .real_persistent_alloc_next
    mov r14, [allocation_plan_in + r13 + ALLOC_DEVICE_SLOT * 8]
    lea rdi, [d_ptrs + r14]
    mov rsi, r15
    call cuda_mem_alloc

    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rbx, [summary_buf + 8 * 8]
    mov [real_slots + rbx * 8], r14
    test rbx, rbx
    jne .not_first_real_persistent_alloc
    mov [summary_buf + 10 * 8], rax
.not_first_real_persistent_alloc:
    mov [summary_buf + 11 * 8], rax
    inc qword [summary_buf + 8 * 8]
    add [summary_buf + 9 * 8], r15
    inc qword [summary_buf + 12 * 8]
    add [summary_buf + 13 * 8], r15
.real_persistent_alloc_next:
    inc r12
    jmp .real_persistent_alloc_loop
.real_persistent_alloc_done:

    xor r12, r12
.real_workspace_alloc_loop:
    cmp r12, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge .real_workspace_alloc_done

    mov r13, r12
    imul r13, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov r15, [activation_workspace_plan_in + r13 + ACT_BYTE_COUNT * 8]
    cmp r15, SMALL_WORKSPACE_ROW_MAX_BYTES
    jle .real_workspace_selected
    mov rax, [layer_probe_in + LAYER_PROBE_ACTIVATION_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_WORKSPACE_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [interlayer_probe_in + INTERLAYER_X0_INPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [interlayer_probe_in + INTERLAYER_BLEND_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [block_transition_in + INTERLAYER_BLEND_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [attention_projection_in + ATTN_Q_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [attention_projection_in + ATTN_K_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [attention_projection_in + ATTN_V_OUTPUT_ROW * 8]
    cmp r12, rax
    je .real_workspace_selected
    mov rax, [attention_value_in + VALUE_ATTN_OUTPUT_ROW * 8]
    cmp r12, rax
    jne .real_workspace_alloc_next
.real_workspace_selected:
    mov rax, [active_policy_offset]
    cmp r15, [runtime_policy_in + rax + POLICY_WORKSPACE_ROW_MAX_BYTES * 8]
    jg .real_workspace_alloc_next
    mov rax, [summary_buf + 9 * 8]
    add rax, r15
    mov rbx, [active_policy_offset]
    cmp rax, [runtime_policy_in + rbx + POLICY_RESIDENCY_CAP_BYTES * 8]
    jg .real_workspace_alloc_next
    mov r14, [activation_workspace_plan_in + r13 + ACT_WORKSPACE_SLOT * 8]
    lea rdi, [d_ptrs + r14]
    mov rsi, r15
    call cuda_mem_alloc

    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rbx, [summary_buf + 8 * 8]
    mov [real_slots + rbx * 8], r14
    test rbx, rbx
    jne .not_first_real_workspace_alloc
    mov [summary_buf + 10 * 8], rax
.not_first_real_workspace_alloc:
    mov [summary_buf + 11 * 8], rax
    inc qword [summary_buf + 8 * 8]
    add [summary_buf + 9 * 8], r15
    inc qword [summary_buf + 14 * 8]
    add [summary_buf + 15 * 8], r15
.real_workspace_alloc_next:
    inc r12
    jmp .real_workspace_alloc_loop
.real_workspace_alloc_done:

generation_reforward:
    ; Only the training replay fast path borrows the live embedding workspace.
    ; Validation and generation retain their ordinary host seed publication.
    mov qword [d_replay_embedding_seed], 0
%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 1
%endif
%ifdef FUSE_PROFILE
    mov dil, 'p'                        ; pass start
    call kloop_prof_mark
%endif
    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    cmp r15, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    ; gradient-accumulation microsteps advance the active plan row; the
    ; first pass anchors it at the invocation's smoke row
    cmp byte [accum_replay], 0
    jne .active_row_ready
    mov qword [microbatch_active_row], MICRO_SMOKE_ROW
    xor rcx, rcx
    xor rbx, rbx
.microstep_count_loop:
    cmp rcx, microbatch_plan_in_size / MICRO_BATCH_ROW_BYTES
    jge .microstep_count_done
    mov rax, rcx
    imul rax, MICRO_BATCH_ROW_BYTES
    cmp qword [microbatch_plan_in + rax + MICRO_SPLIT_ID * 8], 0
    jne .microstep_count_next
    inc rbx
.microstep_count_next:
    inc rcx
    jmp .microstep_count_loop
.microstep_count_done:
    test rbx, rbx
    jz fail
    ; microstep image names are built with a full itoa (build_microstep_path),
    ; so accumulation is no longer capped at single-digit counts
    mov [train_microstep_count], rbx
.active_row_ready:
    mov r13, [microbatch_active_row]
    imul r13, MICRO_BATCH_ROW_BYTES
    mov rax, [microbatch_active_row]
    cmp qword [microbatch_plan_in + r13 + MICRO_ORDINAL * 8], rax
    jne fail
    cmp qword [microbatch_plan_in + r13 + MICRO_SPLIT_ID * 8], 0
    jne fail
    mov rax, [microbatch_plan_in + r13 + MICRO_TARGET_TOKEN_OFFSET * 8]
    mov rbx, [microbatch_plan_in + r13 + MICRO_STREAM_TOKEN_OFFSET * 8]
    inc rbx
    cmp rax, rbx
    jne fail
    cmp qword [microbatch_plan_in + r13 + MICRO_TOKEN_COUNT * 8], MICRO_TOKEN_COUNT_VALUE
    jne fail
    mov rax, [microbatch_plan_in + r13 + MICRO_SEQUENCE_COUNT * 8]
    imul rax, [microbatch_plan_in + r13 + MICRO_SEQ_LEN * 8]
    cmp rax, MICRO_TOKEN_COUNT_VALUE
    jne fail
    cmp qword [d_microbatch_slice], 0
    jne .microbatch_slice_allocated
    lea rdi, [d_microbatch_slice]
    mov rsi, MICRO_SLICE_BYTES
    call cuda_mem_alloc
    cmp qword [d_microbatch_slice], 0
    je fail
.microbatch_slice_allocated:
    mov r13, [microbatch_active_row]
    imul r13, MICRO_BATCH_ROW_BYTES
    cmp byte [evaluation_requested], 0
    jne .microbatch_slice_ready
    ; generation replays already updated the host slice window in place
    cmp byte [gen_replay], 0
    jne .microbatch_slice_ready
    cmp byte [dl_active], 0
    je .microbatch_slice_from_corpus
    ; Full real stream slice: the plan's row offset is independent of shard
    ; boundaries and the next-token target can straddle the final stream wrap.
    mov rdi, [dl_cursor]
    mov rsi, [microbatch_plan_in + r13 + MICRO_GLOBAL_TOKEN_OFFSET * 8]
    test rsi, rsi
    js fail
    mov rdx, [dl_stream_len]
    call token_shards_next_cursor
    mov rcx, rax
    lea rdi, [dl_shards]
    lea rsi, [microbatch_host]
    mov rdx, MICRO_SLICE_TOKENS
    call token_shards_read
    test rax, rax
    jnz fail
    jmp .microbatch_slice_ready
.microbatch_slice_from_corpus:
    mov rdi, microbatch_train_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [microbatch_fd], rax
    mov byte [microbatch_file_open], 1
    mov rdi, [microbatch_fd]
    lea rsi, [microbatch_host]
    mov rdx, MICRO_SLICE_BYTES
    mov rcx, [microbatch_plan_in + r13 + MICRO_GLOBAL_TOKEN_OFFSET * 8]
    shl rcx, 2
    call sys_pread
    cmp rax, MICRO_SLICE_BYTES
    jne fail
.microbatch_slice_ready:
%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 2
%endif
    ; the token/target readbacks below reuse microbatch_host as scratch, so
    ; the bounded window is kept in a dedicated buffer (generation slides it;
    ; the value-embedding gather indexes the table with it) and emitted for
    ; the Python checker
    xor rcx, rcx
.gen_window_capture_loop:
    cmp rcx, D24_BOUNDED_TOKEN_ROWS + 1
    jge .gen_window_captured
    mov eax, [microbatch_host + rcx * 4]
    mov [gen_window_buf + rcx * 4], eax
    inc rcx
    jmp .gen_window_capture_loop
.gen_window_captured:
    cmp byte [evaluation_requested], 0
    jne .window_recorded
    cmp byte [val_active], 0
    jne .val_window_record
    WRITE_OUTPUT bounded_window_tokens_file, gen_window_buf, D24_BOUNDED_TOKEN_ROWS * 4
    jmp .window_recorded
.val_window_record:
    WRITE_OUTPUT val_window_tokens_output_file, gen_window_buf, D24_BOUNDED_TOKEN_ROWS * 4
.window_recorded:
%ifdef FUSE_KLOOP
    ; on outer steps >= 2 the kind-9 value-embed tables live (updated) in the
    ; resident AdamW state — gather this window's rows from there instead of the
    ; stale incbin seeds (mirrors the manifest-driven ve lookup the staged
    ; pipeline uses, sourcing the device state instead of the checkpoint file).
    cmp qword [kloop_step], 1
    jle .kloop_ve_skip
%ifndef FUSE_KLOOP_SKIP_VE_GATHER
    call kloop_gather_value_embedding_rows
    jmp .value_stream_rows_ready
%endif
.kloop_ve_skip:
%endif
    cmp byte [ve_active], 0
    je .value_stream_rows_ready
    call gather_value_embedding_rows
.value_stream_rows_ready:
    mov rdi, [d_microbatch_slice]
    lea rsi, [microbatch_host]
    mov rdx, MICRO_SLICE_BYTES
    call cuda_memcpy_htod
    mov dword [microbatch_base_step], 0
    mov eax, [microbatch_plan_in + r13 + MICRO_DEVICE_BATCH_SIZE * 8]
    mov [microbatch_batch_size], eax
    mov eax, [microbatch_plan_in + r13 + MICRO_SEQ_LEN * 8]
    mov [microbatch_seq_len], eax
    mov dword [microbatch_split_offset], 0
    lea rax, [d_microbatch_slice]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 2 * 8], rax
    lea rax, [microbatch_base_step]
    mov [kernel_args + 3 * 8], rax
    lea rax, [microbatch_batch_size]
    mov [kernel_args + 4 * 8], rax
    lea rax, [microbatch_seq_len]
    mov [kernel_args + 5 * 8], rax
    lea rax, [microbatch_split_offset]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_microbatch]
    mov rsi, MICRO_GRID_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, MICRO_THREAD_COUNT
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    lea rdi, [microbatch_host]
    mov rsi, [d_ptrs + r14]
    mov rdx, MICRO_TOKEN_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.microbatch_token_xor_loop:
    cmp rcx, MICRO_TOKEN_COUNT_VALUE
    jge .microbatch_token_xor_done
    mov eax, [microbatch_host + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .microbatch_token_xor_loop
.microbatch_token_xor_done:
    mov [summary_buf + 1210 * 8], rbx
    lea rdi, [microbatch_host]
    mov rsi, [d_ptrs + r15]
    mov rdx, MICRO_TOKEN_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.microbatch_target_xor_loop:
    cmp rcx, MICRO_TOKEN_COUNT_VALUE
    jge .microbatch_target_xor_done
    mov eax, [microbatch_host + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .microbatch_target_xor_loop
.microbatch_target_xor_done:
    mov [summary_buf + 1211 * 8], rbx
    mov rax, [microbatch_active_row]
    mov [summary_buf + 1205 * 8], rax
    mov rbx, rax
    imul rbx, MICRO_BATCH_ROW_BYTES
    mov rax, [microbatch_plan_in + rbx + MICRO_SPLIT_ID * 8]
    mov [summary_buf + 1206 * 8], rax
    mov rax, [microbatch_plan_in + rbx + MICRO_TOKEN_COUNT * 8]
    mov [summary_buf + 1207 * 8], rax
    mov [summary_buf + 1208 * 8], r14
    mov [summary_buf + 1209 * 8], r15

    cmp qword [activation_workspace_plan_in + 4 * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_BUFFER_KIND_ID * 8], ACT_SAVED_HIDDEN_KIND
    jne fail
    cmp qword [activation_workspace_plan_in + 4 * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_LAYER_IDX * 8], 0
    jne fail
    cmp qword [activation_workspace_plan_in + 4 * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_ELEMENT_COUNT * 8], MICRO_TOKEN_COUNT_VALUE * D24_HIDDEN_DIM
    jne fail
    mov r12, [activation_workspace_plan_in + 4 * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    cmp qword [d_embedding_wte], 0
    jne .embedding_seed_ready
    lea rdi, [d_embedding_wte]
    mov rsi, LM_HEAD_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_embedding_wte], 0
    je fail
    lea rdi, [d_embedding_pos]
    mov rsi, D24_POS_BYTES
    call cuda_mem_alloc
    cmp qword [d_embedding_pos], 0
    je fail
    mov rdi, [d_embedding_wte]
%ifdef FUSE_KLOOP
    cmp qword [kloop_resident_seed_mode], 0
    je .embedding_host_seed
    mov rsi, [adamw_kloop_d_wte]
    test rsi, rsi
    jz .embedding_host_seed
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call cuda_memcpy_dtod
    jmp .embedding_wte_uploaded
.embedding_host_seed:
%endif
    mov rsi, [wte_active_seed_ptr]
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call cuda_memcpy_htod
.embedding_wte_uploaded:
    mov rdi, [d_embedding_pos]
    lea rsi, [embedding_pos_zero]
    mov rdx, D24_POS_BYTES
    call cuda_memcpy_htod
.embedding_seed_ready:

    mov dword [embedding_batch_size], D24_BATCH_SIZE
    mov dword [embedding_seq_len], D24_SEQ_LEN
    mov dword [embedding_hidden_dim], D24_HIDDEN_DIM
    lea rax, [d_embedding_wte]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_embedding_pos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 3 * 8], rax
    lea rax, [embedding_batch_size]
    mov [kernel_args + 4 * 8], rax
    lea rax, [embedding_seq_len]
    mov [kernel_args + 5 * 8], rax
    lea rax, [embedding_hidden_dim]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_embedding_batch]
    mov rsi, MICRO_TOKEN_COUNT_VALUE
    mov rdx, D24_EMBED_GRID_Y
    mov rcx, 1
    mov r8, D24_EMBED_BLOCK_X
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifdef FUSE_RACE
%ifndef FUSE_KLOOP_DUMP
%if D24_FRONTIER_SEED_FROM_MICROBATCH
    cmp byte [accum_replay], 0
    je .embedding_host_publication
    ; The replay allocation stays alive through the whole backward pass.
    ; Residual x0 copies and the frontier seed can consume it on the GPU.
    mov rax, [d_ptrs + r12]
    mov [d_replay_embedding_seed], rax
    jmp .generation_frontier_reentry
.embedding_host_publication:
%endif
%endif
%endif
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    lea rsi, [probe_out]
    mov rdi, [microbatch_frontier_seed_host]
    mov rcx, RMS_PROBE_VALUES
    rep movsd
%if D24_FRONTIER_SEED_FROM_MICROBATCH
    WRITE_OUTPUT_PTR microbatch_frontier_seed_output_file, microbatch_frontier_seed_host, RMS_PROBE_BYTES
%endif
    ; generation/accumulation replays skip the probe/reference passes and go
    ; straight back to the frontier forward with the fresh embedding seed
    cmp byte [gen_replay], 0
    jne .generation_frontier_reentry
    cmp byte [accum_replay], 0
    jne .generation_frontier_reentry
    xor rcx, rcx
    xor rbx, rbx
.embedding_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_sample_xor_loop
.embedding_sample_xor_done:
    mov [summary_buf + 1212 * 8], r12
    mov qword [summary_buf + 1213 * 8], 0
    mov qword [summary_buf + 1214 * 8], MICRO_TOKEN_COUNT_VALUE
    mov qword [summary_buf + 1215 * 8], MICRO_TOKEN_COUNT_VALUE * D24_HIDDEN_DIM
    mov qword [summary_buf + 1216 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1217 * 8], 1
    mov [summary_buf + 1218 * 8], rbx

    mov dword [embedding_norm_token_rows], MICRO_TOKEN_COUNT_VALUE
    mov dword [embedding_norm_row_stride], D24_HIDDEN_DIM
    mov eax, [all_layer_forward_plan_in + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [embedding_norm_epsilon_bits], eax
    cmp qword [all_layer_forward_plan_in + FORWARD_PLAN_VERSION * 8], 1
    jne fail
    cmp qword [all_layer_forward_plan_in + FORWARD_PLAN_LAYER_IDX * 8], 0
    jne fail
    cmp qword [all_layer_forward_plan_in + FORWARD_PLAN_ROW_STRIDE * 8], D24_HIDDEN_DIM
    jne fail
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    cmp r10, r12
    jne fail
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [embedding_norm_token_rows]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 3 * 8], rax
    lea rax, [embedding_norm_epsilon_bits]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, MICRO_TOKEN_COUNT_VALUE
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT microbatch_embedding_norm_output_file, probe_out, RMS_PROBE_BYTES
%endif
    xor rcx, rcx
    xor rbx, rbx
.embedding_norm_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_norm_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_norm_sample_xor_loop
.embedding_norm_sample_xor_done:
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov [summary_buf + 1219 * 8], r11
    mov [summary_buf + 1220 * 8], r10
    mov qword [summary_buf + 1221 * 8], MICRO_TOKEN_COUNT_VALUE * D24_HIDDEN_DIM
    mov qword [summary_buf + 1222 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1223 * 8], 1
    mov [summary_buf + 1224 * 8], rbx
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [summary_buf + 1225 * 8], rax

    mov dword [embedding_q_token_rows], D24_QKV_PROBE_TOKEN_ROWS
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    lea rdi, [d_embedding_projection_weight]
    mov rsi, D24_HIDDEN_DIM * D24_HIDDEN_DIM * 4
    call cuda_mem_alloc
    cmp qword [d_embedding_projection_weight], 0
    je fail
    mov rdi, [d_embedding_projection_weight]
    lea rsi, [attention_q_weight_seed_in]
    mov rdx, D24_HIDDEN_DIM * D24_HIDDEN_DIM * 4
    call cuda_memcpy_htod

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_embedding_projection_weight]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 4 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func_matmul_transb]
    mov rsi, D24_EMBED_GRID_Y
    mov rdx, D24_QKV_PROBE_GRID_Y
    mov rcx, 1
    mov r8, D24_EMBED_BLOCK_X
    mov r9, D24_EMBED_BLOCK_X
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT microbatch_q_output_file, probe_out, RMS_PROBE_BYTES
%endif
    xor rcx, rcx
    xor rbx, rbx
.embedding_q_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_q_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_q_sample_xor_loop
.embedding_q_sample_xor_done:
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov [summary_buf + 1226 * 8], r14
    mov [summary_buf + 1227 * 8], r11
    mov [summary_buf + 1228 * 8], r10
    mov qword [summary_buf + 1229 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov qword [summary_buf + 1230 * 8], D24_QKV_PROBE_TOKEN_ROWS * D24_HIDDEN_DIM
    mov qword [summary_buf + 1231 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1232 * 8], 1
    mov [summary_buf + 1233 * 8], rbx

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_K_PARAM_SLOT * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rdi, [d_embedding_projection_weight]
    lea rsi, [attention_k_weight_seed_in]
    mov rdx, D24_HIDDEN_DIM * D24_HIDDEN_DIM * 4
    call cuda_memcpy_htod

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_K_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_embedding_projection_weight]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 4 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func_matmul_transb]
    mov rsi, D24_EMBED_GRID_Y
    mov rdx, D24_QKV_PROBE_GRID_Y
    mov rcx, 1
    mov r8, D24_EMBED_BLOCK_X
    mov r9, D24_EMBED_BLOCK_X
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_K_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT microbatch_k_output_file, probe_out, RMS_PROBE_BYTES
%endif
    xor rcx, rcx
    xor rbx, rbx
.embedding_k_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_k_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_k_sample_xor_loop
.embedding_k_sample_xor_done:
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_K_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov [summary_buf + 1234 * 8], r14
    mov [summary_buf + 1235 * 8], r11
    mov [summary_buf + 1236 * 8], r10
    mov qword [summary_buf + 1237 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov qword [summary_buf + 1238 * 8], D24_QKV_PROBE_TOKEN_ROWS * D24_HIDDEN_DIM
    mov qword [summary_buf + 1239 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1240 * 8], 1
    mov [summary_buf + 1241 * 8], rbx

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_V_PARAM_SLOT * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rdi, [d_embedding_projection_weight]
    lea rsi, [attention_v_weight_seed_in]
    mov rdx, D24_HIDDEN_DIM * D24_HIDDEN_DIM * 4
    call cuda_memcpy_htod

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_V_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_embedding_projection_weight]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 4 * 8], rax
    lea rax, [embedding_norm_row_stride]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func_matmul_transb]
    mov rsi, D24_EMBED_GRID_Y
    mov rdx, D24_QKV_PROBE_GRID_Y
    mov rcx, 1
    mov r8, D24_EMBED_BLOCK_X
    mov r9, D24_EMBED_BLOCK_X
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_V_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT microbatch_v_output_file, probe_out, RMS_PROBE_BYTES
%endif
    xor rcx, rcx
    xor rbx, rbx
.embedding_v_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_v_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_v_sample_xor_loop
.embedding_v_sample_xor_done:
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_V_PARAM_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_LN1_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov [summary_buf + 1242 * 8], r14
    mov [summary_buf + 1243 * 8], r11
    mov [summary_buf + 1244 * 8], r10
    mov qword [summary_buf + 1245 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov qword [summary_buf + 1246 * 8], D24_QKV_PROBE_TOKEN_ROWS * D24_HIDDEN_DIM
    mov qword [summary_buf + 1247 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1248 * 8], 1
    mov [summary_buf + 1249 * 8], rbx

    lea rdi, [d_rotary_cos]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_rotary_cos], 0
    je fail
    lea rdi, [d_rotary_sin]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_rotary_sin], 0
    je fail
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_rotary_qk]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rsi, D24_QKV_PROBE_TOKEN_ROWS
    mov rdx, 1
    mov rcx, 1
    mov r8, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.embedding_q_rotary_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_q_rotary_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_q_rotary_sample_xor_loop
.embedding_q_rotary_sample_xor_done:
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov [summary_buf + 1250 * 8], r14
    mov qword [summary_buf + 1251 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [summary_buf + 1252 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [summary_buf + 1253 * 8], rax
    mov qword [summary_buf + 1254 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1255 * 8], 1
    mov [summary_buf + 1256 * 8], rbx
    WRITE_OUTPUT microbatch_q_rotary_output_file, probe_out, RMS_PROBE_BYTES

    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_rotary_qk]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rsi, D24_QKV_PROBE_TOKEN_ROWS
    mov rdx, 1
    mov rcx, 1
    mov r8, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.embedding_k_rotary_sample_xor_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .embedding_k_rotary_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_k_rotary_sample_xor_loop
.embedding_k_rotary_sample_xor_done:
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov [summary_buf + 1257 * 8], r14
    mov qword [summary_buf + 1258 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [summary_buf + 1259 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [summary_buf + 1260 * 8], rax
    mov qword [summary_buf + 1261 * 8], RMS_PROBE_VALUES
    mov qword [summary_buf + 1262 * 8], 1
    mov [summary_buf + 1263 * 8], rbx
    WRITE_OUTPUT microbatch_k_rotary_output_file, probe_out, RMS_PROBE_BYTES

%ifndef FUSE_RACE
    ; The embedding pilot's attention section is diagnostic only: it allocates
    ; O(seq^2) score/probability buffers (201MB each at 2048 token rows), runs the
    ; naive attention kernels over them, XORs the results into summary slots, then
    ; frees both buffers. Nothing downstream reads it -- the real forward rewrites
    ; d_ptrs[attn_output_slot]. RACE skips it. (It also does not survive full width:
    ; at 2048 rows the attn output slot holds no valid allocation and the pilot's
    ; attention_value_f32 writes out of bounds.)
    lea rdi, [d_attention_scores]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_attention_scores], 0
    je fail
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
%ifdef D24_BLOCK_DIAG
    lea rax, [bdiag_subseq_len]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_attention_scores_f32_bdiag]
%else
    mov rdi, [cu_func_attention_scores]
%endif
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH score
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifdef FUSE_RACE
    ; the score probe is O(seq^2): 201MB per pass at 2048 token rows, purely to
    ; XOR it into a summary slot. RACE skips the mirror.
    xor rbx, rbx
%else
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.embedding_scores_sample_xor_loop:
    cmp rcx, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    jge .embedding_scores_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_scores_sample_xor_loop
.embedding_scores_sample_xor_done:
%endif
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_WORKSPACE_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov [summary_buf + 1264 * 8], r10
    mov [summary_buf + 1265 * 8], r11
    mov [summary_buf + 1266 * 8], r14
    mov qword [summary_buf + 1267 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    mov [summary_buf + 1268 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1269 * 8], rax
    mov qword [summary_buf + 1270 * 8], 1
    mov [summary_buf + 1271 * 8], rbx
    WRITE_OUTPUT microbatch_scores_output_file, probe_out, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]

    lea rdi, [d_attention_probs]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_attention_probs], 0
    je fail
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_attention_probs]
    mov [kernel_args + 1 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_COLS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_softmax]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_REGISTER_SOFTMAX_ROWS all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_COLS * 8
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_probs]
    mov rdx, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.embedding_probs_sample_xor_loop:
    cmp rcx, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    jge .embedding_probs_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_probs_sample_xor_loop
.embedding_probs_sample_xor_done:
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_WORKSPACE_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_SCORE_WORKSPACE_SLOT * 8]
    mov [summary_buf + 1272 * 8], r10
    mov [summary_buf + 1273 * 8], r11
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_ROWS * 8]
    mov [summary_buf + 1274 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_SOFTMAX_COLS * 8]
    mov [summary_buf + 1275 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    mov [summary_buf + 1276 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1277 * 8], rax
    mov qword [summary_buf + 1278 * 8], 1
    mov [summary_buf + 1279 * 8], rbx
%endif
    WRITE_OUTPUT microbatch_probs_output_file, probe_out, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]

    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    cmp r10, PTR_TABLE_BYTES
    jae fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 2 * 8], rax
    lea rax, [embedding_q_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_attention_value]
    mov rsi, [all_layer_forward_plan_in + FORWARD_PLAN_AGGREGATE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [all_layer_forward_plan_in + FORWARD_PLAN_AGGREGATE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifdef FUSE_RACE
    xor rbx, rbx
%else
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.embedding_attention_value_sample_xor_loop:
    cmp rcx, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jge .embedding_attention_value_sample_xor_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .embedding_attention_value_sample_xor_loop
.embedding_attention_value_sample_xor_done:
%endif
    mov r10, [all_layer_forward_plan_in + FORWARD_PLAN_PROBS_WORKSPACE_SLOT * 8]
    mov r11, [all_layer_forward_plan_in + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov r14, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    mov [summary_buf + 1280 * 8], r14
    mov [summary_buf + 1281 * 8], r10
    mov [summary_buf + 1282 * 8], r11
    mov qword [summary_buf + 1283 * 8], D24_QKV_PROBE_TOKEN_ROWS
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [summary_buf + 1284 * 8], rax
    mov rax, [all_layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    mov [summary_buf + 1285 * 8], rax
    mov qword [summary_buf + 1286 * 8], 1
    mov [summary_buf + 1287 * 8], rbx
    WRITE_OUTPUT microbatch_attention_value_output_file, probe_out, RMS_PROBE_BYTES
    mov rdi, [d_attention_probs]
    call cuda_mem_free
    mov qword [d_attention_probs], 0
    mov rdi, [d_attention_scores]
    call cuda_mem_free
    mov qword [d_attention_scores], 0
%endif

    mov rdi, [d_rotary_sin]
    call cuda_mem_free
    mov qword [d_rotary_sin], 0
    mov rdi, [d_rotary_cos]
    call cuda_mem_free
    mov qword [d_rotary_cos], 0
    mov rdi, [d_embedding_projection_weight]
    call cuda_mem_free
    mov qword [d_embedding_projection_weight], 0
    mov rdi, [d_embedding_pos]
    call cuda_mem_free
    mov qword [d_embedding_pos], 0
    mov rdi, [d_embedding_wte]
    call cuda_mem_free
    mov qword [d_embedding_wte], 0
    mov rdi, [d_microbatch_slice]
    call cuda_mem_free
    mov qword [d_microbatch_slice], 0
    cmp byte [microbatch_file_open], 0
    je .microbatch_file_closed
    mov rdi, [microbatch_fd]
    call sys_close
    test rax, rax
    js fail
    mov byte [microbatch_file_open], 0
.microbatch_file_closed:

    mov r14, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov r15, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rdi, [d_ptrs + r14]
    lea rsi, [probe_in]
    mov rdx, TOKEN_PROBE_BYTE_COUNT
    call cuda_memcpy_htod

    mov rdi, [d_ptrs + r15]
    lea rsi, [probe_in]
    mov rdx, TOKEN_PROBE_BYTE_COUNT
    call cuda_memcpy_htod

    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, TOKEN_PROBE_BYTE_COUNT
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
.probe_verify_loop:
    cmp rcx, TOKEN_PROBE_VALUE_COUNT
    jge .probe_verify_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [probe_in + rcx * 4]
    jne fail
    xor ebx, eax
    inc rcx
    jmp .probe_verify_loop
.probe_verify_done:
    mov [summary_buf + 26 * 8], r14
    mov [summary_buf + 27 * 8], r15
    mov qword [summary_buf + 28 * 8], TOKEN_PROBE_VALUE_COUNT
    mov qword [summary_buf + 29 * 8], TOKEN_PROBE_BYTE_COUNT
    mov qword [summary_buf + 30 * 8], 1
    mov [summary_buf + 31 * 8], rbx
%endif

    mov rax, [parameter_probe_in + PARAM_PROBE_TOPOLOGY_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, TOPOLOGY_ROWS
    jge fail
    mov r10, [parameter_probe_in + PARAM_PROBE_CHECKPOINT_ROW * 8]
    cmp r10, rax
    jne fail
    imul r10, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + r10 + CP_STATE_ID * 8]
    test rbx, rbx
    jne fail
    mov rbx, [checkpoint_index_in + r10 + CP_TOPOLOGY_ROW * 8]
    cmp rbx, rax
    jne fail
    mov rbx, [checkpoint_index_in + r10 + CP_PARAM_OFFSET * 8]
    cmp rbx, [parameter_probe_in + PARAM_PROBE_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [parameter_probe_in + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + r10 + CP_COUNT * 8]
    cmp rbx, [parameter_probe_in + PARAM_PROBE_COUNT * 8]
    jne fail
    mov rbx, [parameter_probe_in + PARAM_PROBE_COUNT * 8]
    shl rbx, 2
    cmp rbx, [parameter_probe_in + PARAM_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rbx, [parameter_probe_in + PARAM_PROBE_VALUES * 8]
    cmp rbx, PARAMETER_PROBE_VALUE_COUNT
    jne fail

    mov r14, [parameter_probe_in + PARAM_PROBE_PARAM_SLOT * 8]
    mov r15, [parameter_probe_in + PARAM_PROBE_SCRATCH_SLOT * 8]
    cmp r14, PTR_TABLE_BYTES
    jae fail
    cmp r15, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    mov rdi, [d_ptrs + r14]
    lea rsi, [probe_in]
    mov rdx, PARAMETER_PROBE_BYTE_COUNT
    call cuda_memcpy_htod

    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 1 * 8], rax
    push PARAMETER_PROBE_VALUE_COUNT
    mov rax, rsp
    mov [kernel_args + 2 * 8], rax

    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 32
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8

    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, PARAMETER_PROBE_BYTE_COUNT
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
.param_probe_verify_loop:
    cmp rcx, PARAMETER_PROBE_VALUE_COUNT
    jge .param_probe_verify_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [probe_in + rcx * 4]
    jne fail
    xor ebx, eax
    inc rcx
    jmp .param_probe_verify_loop
.param_probe_verify_done:
    mov rax, [parameter_probe_in + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [summary_buf + 32 * 8], rax
    mov [summary_buf + 33 * 8], r14
    mov [summary_buf + 34 * 8], r15
    mov rax, [parameter_probe_in + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    mov [summary_buf + 35 * 8], rax
    mov rax, [parameter_probe_in + PARAM_PROBE_VALUES * 8]
    mov [summary_buf + 36 * 8], rax
    mov qword [summary_buf + 37 * 8], PARAMETER_PROBE_BYTE_COUNT
    mov qword [summary_buf + 38 * 8], 1
    mov [summary_buf + 39 * 8], rbx
%endif

    xor r12, r12 ; stage row index
    xor r13, r13 ; staged byte total
    xor r14, r14 ; staged probe value total
    xor r15, r15 ; staged checksum
.parameter_stage_loop:
    cmp r12, PARAMETER_STAGE_PLAN_ROWS
    jge .parameter_stage_done

    mov r10, r12
    imul r10, PARAMETER_STAGE_PLAN_ROW_BYTES

    mov rax, [parameter_stage_plan_in + r10 + PARAM_PROBE_CHECKPOINT_ROW * 8]
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + rax + CP_STATE_ID * 8]
    test rbx, rbx
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_TOPOLOGY_ROW * 8]
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_COUNT * 8]
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_COUNT * 8]
    jne fail

    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_COUNT * 8]
    shl rbx, 2
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_BYTE_COUNT * 8]
    jne fail

    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_VALUES * 8]
    cmp rbx, 0
    jle fail
    cmp rbx, PROBE_VALUES
    jg fail
    cmp rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_COUNT * 8]
    jg fail
    mov r11, rbx
    shl r11, 2

    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_PARAM_SLOT * 8]
    cmp rbx, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + rbx]
    test rax, rax
    je fail
    mov rdi, rax
    lea rsi, [probe_in]
    mov rdx, r11
    call cuda_memcpy_htod

    mov r10, r12
    imul r10, PARAMETER_STAGE_PLAN_ROW_BYTES
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_PARAM_SLOT * 8]
    mov rsi, [d_ptrs + rbx]
    mov rdx, [parameter_stage_plan_in + r10 + PARAM_PROBE_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    mov r10, r12
    imul r10, PARAMETER_STAGE_PLAN_ROW_BYTES
    xor rcx, rcx
.parameter_stage_verify_loop:
    cmp rcx, [parameter_stage_plan_in + r10 + PARAM_PROBE_VALUES * 8]
    jge .parameter_stage_verify_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [probe_in + rcx * 4]
    jne fail
    xor r15d, eax
    inc rcx
    jmp .parameter_stage_verify_loop
%endif
.parameter_stage_verify_done:
    mov rax, [parameter_stage_plan_in + r10 + PARAM_PROBE_VALUES * 8]
    shl rax, 2
    add r13, rax
    add r14, [parameter_stage_plan_in + r10 + PARAM_PROBE_VALUES * 8]

    inc r12
    jmp .parameter_stage_loop
.parameter_stage_done:
    mov qword [summary_buf + 40 * 8], PARAMETER_STAGE_PLAN_ROWS
    mov [summary_buf + 41 * 8], r13
    mov [summary_buf + 42 * 8], r14
    mov rax, [parameter_stage_plan_in + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [summary_buf + 43 * 8], rax
    mov rax, (PARAMETER_STAGE_PLAN_ROWS - 1) * PARAMETER_STAGE_PLAN_ROW_BYTES
    mov rbx, [parameter_stage_plan_in + rax + PARAM_PROBE_TOPOLOGY_ROW * 8]
    mov [summary_buf + 44 * 8], rbx
    mov [summary_buf + 45 * 8], r15

    mov rax, [layer_probe_in + LAYER_PROBE_STAGE_PLAN_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, PARAMETER_STAGE_PLAN_ROWS
    jge fail
    mov r10, rax
    imul r10, PARAMETER_STAGE_PLAN_ROW_BYTES
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_TOPOLOGY_ROW * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_PARAM_SLOT * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_PARAM_SLOT * 8]
    jne fail
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_SCRATCH_SLOT * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_SCRATCH_SLOT * 8]
    jne fail
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_DIM0 * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    jne fail
    mov rbx, [parameter_stage_plan_in + r10 + PARAM_PROBE_DIM1 * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    jne fail
    mov rax, [layer_probe_in + LAYER_PROBE_LAYER_PARAM_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, LAYER_PARAM_INDEX_ROWS
    jge fail
    imul rax, LAYER_PARAM_INDEX_ROW_BYTES
    mov rbx, [layer_param_index_in + rax + LAYER_VE_GATE_SLOT * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_PARAM_SLOT * 8]
    jne fail
    mov rax, [layer_param_index_in + rax + LAYER_LAYER_IDX * 8]
    cmp rax, [layer_probe_in + LAYER_PROBE_LAYER_IDX * 8]
    jne fail

    mov rbx, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    cmp rbx, 0
    jle fail
    cmp rbx, LAYER_TILE_VALUES
    jg fail
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    imul rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    cmp rax, rbx
    jne fail
    mov rax, [layer_probe_in + LAYER_PROBE_GRID_BLOCKS * 8]
    cmp rax, 0
    jle fail
    mov rax, [layer_probe_in + LAYER_PROBE_THREAD_COUNT * 8]
    cmp rax, 32
    jne fail
    mov r14, [layer_probe_in + LAYER_PROBE_PARAM_SLOT * 8]
    mov r13, [layer_probe_in + LAYER_PROBE_ACTIVATION_SLOT * 8]
    mov r15, [layer_probe_in + LAYER_PROBE_SCRATCH_SLOT * 8]
    mov rax, [layer_probe_in + LAYER_PROBE_ACTIVATION_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rcx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rcx, r13
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rcx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_SCOPE_KIND_ID * 8]
    cmp rcx, ACT_SAVED_SCOPE
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    cmp rcx, [layer_probe_in + LAYER_PROBE_LAYER_IDX * 8]
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_DTYPE_ID * 8]
    cmp rcx, DTYPE_F32
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_DIM1 * 8]
    mov rdx, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    imul rdx, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    cmp rcx, rdx
    jne fail
    mov rcx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rcx, rbx
    jl fail
    cmp r14, PTR_TABLE_BYTES
    jae fail
    cmp r13, PTR_TABLE_BYTES
    jae fail
    cmp r15, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r13]
    test rax, rax
    je fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    mov rdi, [d_ptrs + r14]
    lea rsi, [gate_tile]
    mov rdx, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_htod

    xor r12, r12
.layer_hidden_seed_loop:
    cmp r12, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    jge .layer_hidden_seed_done
    mov rax, r12
    imul rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    shl rax, 2
    mov rdi, [d_ptrs + r13]
    add rdi, rax
    lea rsi, [hidden_lane_ones]
    mov rdx, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    shl rdx, 2
    call cuda_memcpy_htod
    inc r12
    jmp .layer_hidden_seed_loop
.layer_hidden_seed_done:

    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [kernel_args + 4 * 8], rax
    push qword [layer_probe_in + LAYER_PROBE_VALUES * 8]
    mov rax, rsp
    mov [kernel_args + 5 * 8], rax

    mov rdi, [cu_func_value_gate]
    mov rsi, [layer_probe_in + LAYER_PROBE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_probe_in + LAYER_PROBE_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
.layer_probe_verify_loop:
    cmp rcx, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    jge .layer_probe_verify_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [gate_tile + rcx * 4]
    jne fail
    xor ebx, eax
    inc rcx
    jmp .layer_probe_verify_loop
.layer_probe_verify_done:
    mov rax, [layer_probe_in + LAYER_PROBE_LAYER_IDX * 8]
    mov [summary_buf + 46 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_TOPOLOGY_ROW * 8]
    mov [summary_buf + 47 * 8], rax
    mov [summary_buf + 48 * 8], r14
    mov [summary_buf + 49 * 8], r13
    mov [summary_buf + 50 * 8], r15
    mov rax, [layer_probe_in + LAYER_PROBE_CHECKPOINT_OFFSET * 8]
    mov [summary_buf + 51 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    mov [summary_buf + 52 * 8], rax
%endif
    mov qword [summary_buf + 53 * 8], 1
    mov [summary_buf + 54 * 8], rbx
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    mov [summary_buf + 55 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [summary_buf + 56 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [summary_buf + 57 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_GRID_BLOCKS * 8]
    mov [summary_buf + 58 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_THREAD_COUNT * 8]
    mov [summary_buf + 59 * 8], rax

    mov rax, [value_stream_in + VALUE_STREAM_LAYER_IDX * 8]
    cmp rax, [layer_probe_in + LAYER_PROBE_LAYER_IDX * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_LAYER_PARAM_ROW * 8]
    cmp rax, [layer_probe_in + LAYER_PROBE_LAYER_PARAM_ROW * 8]
    jne fail
    imul rax, LAYER_PARAM_INDEX_ROW_BYTES
    mov rbx, [layer_param_index_in + rax + LAYER_VALUE_EMBED_TOPOLOGY_ROW * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [layer_param_index_in + rax + LAYER_VALUE_EMBED_SLOT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_PARAM_SLOT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_TOPOLOGY_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, TOPOLOGY_ROWS
    jge fail
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + rax + CP_STATE_ID * 8]
    test rbx, rbx
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_TOPOLOGY_ROW * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_TOPOLOGY_ROW * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_COUNT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_SOURCE_VALUES * 8]
    jne fail
    shl rbx, 2
    cmp rbx, [value_stream_in + VALUE_STREAM_SOURCE_BYTE_COUNT * 8]
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_VALUES * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_VALUES * 8]
    jne fail
    shl rbx, 2
    cmp rbx, [value_stream_in + VALUE_STREAM_BYTE_COUNT * 8]
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_TILE_SLOT * 8]
    cmp rbx, r15
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_OUTPUT_SLOT * 8]
    cmp rbx, r15
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_THREAD_COUNT * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_THREAD_COUNT * 8]
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_GRID_BLOCKS * 8]
    cmp rbx, [layer_probe_in + LAYER_PROBE_GRID_BLOCKS * 8]
    jne fail
    mov rbx, [value_stream_in + VALUE_STREAM_SOURCE_RESIDENT * 8]
    test rbx, rbx
    jne fail

    mov r14, [value_stream_in + VALUE_STREAM_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_WORKSPACE_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, r14
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_DTYPE_ID * 8]
    cmp rbx, DTYPE_F32
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_VALUES * 8]
    jl fail
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail

    xor r12, r12
.stream_seed_loop:
    cmp r12, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    jge .stream_seed_done
    mov rax, r12
    imul rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    shl rax, 2
    mov rdi, [d_ptrs + r14]
    add rdi, rax
    lea rsi, [stream_lane_twos]
    mov rdx, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    shl rdx, 2
    call cuda_memcpy_htod
    inc r12
    jmp .stream_seed_loop
.stream_seed_done:

    lea rax, [d_ptrs + r15]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 2 * 8], rax
    push qword [value_stream_in + VALUE_STREAM_VALUES * 8]
    mov rax, rsp
    mov [kernel_args + 3 * 8], rax

    mov rdi, [cu_func_value_stream]
    mov rsi, [value_stream_in + VALUE_STREAM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [value_stream_in + VALUE_STREAM_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
.stream_verify_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_VALUES * 8]
    jge .stream_verify_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [stream_product_tile + rcx * 4]
    jne fail
    xor ebx, eax
    inc rcx
    jmp .stream_verify_loop
.stream_verify_done:
    mov rax, [value_stream_in + VALUE_STREAM_TOPOLOGY_ROW * 8]
    mov [summary_buf + 60 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_PARAM_SLOT * 8]
    mov [summary_buf + 61 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_CHECKPOINT_OFFSET * 8]
    mov [summary_buf + 62 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_VOCAB_ROW * 8]
    mov [summary_buf + 63 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MODEL_DIM * 8]
    mov [summary_buf + 64 * 8], rax
%endif
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_VALUES * 8]
    mov [summary_buf + 65 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_BYTE_COUNT * 8]
    mov [summary_buf + 66 * 8], rax
    mov [summary_buf + 67 * 8], r14
    mov rax, [value_stream_in + VALUE_STREAM_TILE_SLOT * 8]
    mov [summary_buf + 68 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_OUTPUT_SLOT * 8]
    mov [summary_buf + 69 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_VALUES * 8]
    mov [summary_buf + 70 * 8], rax
    mov qword [summary_buf + 71 * 8], 1
    mov [summary_buf + 72 * 8], rbx
    mov rax, [value_stream_in + VALUE_STREAM_GRID_BLOCKS * 8]
    mov [summary_buf + 73 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_THREAD_COUNT * 8]
    mov [summary_buf + 74 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_RESIDENT * 8]
    mov [summary_buf + 75 * 8], rax

    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ACTIVATION_ROW * 8]
    cmp rax, [layer_probe_in + LAYER_PROBE_ACTIVATION_ROW * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ACTIVATION_SLOT * 8]
    cmp rax, r13
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROW * 8]
    test rax, rax
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROWS * 8]
    cmp rax, D24_BOUNDED_TOKEN_ROWS
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ROW_STRIDE * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MODEL_DIM * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    mov rbx, [value_stream_in + VALUE_STREAM_VALUES * 8]
    imul rbx, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROWS * 8]
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_BYTE_COUNT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_VERIFY_SLOT * 8]
    cmp rax, r14
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_THREAD_COUNT * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_THREAD_COUNT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_GRID_BLOCKS * 8]
    cmp rax, 0
    jle fail

    mov rdi, [d_ptrs + r13]
    lea rsi, [rmsnorm_activation_seed_in]
    mov rdx, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    lea rax, [d_ptrs + r15]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_VALUES * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_ACCUM_ROW_STRIDE * 8]
    mov [kernel_args + 6 * 8], rax
    push qword [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    mov rax, rsp
    mov [kernel_args + 7 * 8], rax

    mov rdi, [cu_func_value_accum]
    mov rsi, [value_stream_in + VALUE_STREAM_ACCUM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_ACCUM_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

    xor rbx, rbx
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
.accum_verify_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    jge .accum_verify_done
    mov eax, [probe_out + rcx * 4]
    mov r10, rax
    mov rax, rcx
    xor rdx, rdx
    mov r11, [value_stream_in + VALUE_STREAM_VALUES * 8]
    div r11
    test rax, rax
    je .accum_verify_row0
    cmp rax, 1
    jne .accum_verify_compared
    jmp .accum_verify_row1
.accum_verify_row0:
    cmp r10d, [accum_verify_tile + rdx * 4]
    jne fail
    jmp .accum_verify_compared
.accum_verify_row1:
    cmp r10d, [accum_verify_tile_row1 + rdx * 4]
    jne fail
.accum_verify_compared:
    xor ebx, r10d
    inc rcx
    jmp .accum_verify_loop
%endif
.accum_verify_done:
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ACTIVATION_ROW * 8]
    mov [summary_buf + 76 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ACTIVATION_SLOT * 8]
    mov [summary_buf + 77 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_VERIFY_SLOT * 8]
    mov [summary_buf + 78 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROW * 8]
    mov [summary_buf + 79 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    mov [summary_buf + 80 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_BYTE_COUNT * 8]
    mov [summary_buf + 81 * 8], rax
    mov qword [summary_buf + 82 * 8], 1
    mov [summary_buf + 83 * 8], rbx
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    mov [summary_buf + 84 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [summary_buf + 85 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [summary_buf + 86 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_GRID_BLOCKS * 8]
    mov [summary_buf + 87 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_THREAD_COUNT * 8]
    mov [summary_buf + 88 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_TILE_SLOT * 8]
    mov [summary_buf + 89 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROWS * 8]
    mov [summary_buf + 90 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_ROW_STRIDE * 8]
    mov [summary_buf + 91 * 8], rax

    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [value_stream_in + VALUE_STREAM_RESIDUAL_BYTE_COUNT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_VERIFY_SLOT * 8]
    cmp rax, r14
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_THREAD_COUNT * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_THREAD_COUNT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_GRID_BLOCKS * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_GRID_BLOCKS * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_TOKEN_ROWS * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROWS * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ROW_STRIDE * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_ACCUM_ROW_STRIDE * 8]
    jne fail

    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, r10
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_ATTN_PROJ_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_DTYPE_ID * 8]
    cmp rbx, DTYPE_F32
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    jl fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, r10
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_RES1_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_DTYPE_ID * 8]
    cmp rbx, DTYPE_F32
    jne fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [rmsnorm_attention_seed_in]
    mov rdx, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [rmsnorm_residual_seed_in]
    mov rdx, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    mov r10, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ROW_STRIDE * 8]
    mov [kernel_args + 7 * 8], rax
    push qword [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    mov rax, rsp
    mov [kernel_args + 8 * 8], rax

    mov rdi, [cu_func_value_residual]
    mov rsi, [value_stream_in + VALUE_STREAM_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

    xor rbx, rbx
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh

    xor rcx, rcx
.residual_verify_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    jge .residual_verify_done
    mov eax, [probe_out + rcx * 4]
    mov r10, rax
    mov rax, rcx
    xor rdx, rdx
    mov r11, [value_stream_in + VALUE_STREAM_VALUES * 8]
    div r11
    test rax, rax
    je .residual_verify_row0
    cmp rax, 1
    jne .residual_verify_compared
    jmp .residual_verify_row1
.residual_verify_row0:
    cmp r10d, [residual_verify_tile + rdx * 4]
    jne fail
    jmp .residual_verify_compared
.residual_verify_row1:
    cmp r10d, [residual_verify_tile_row1 + rdx * 4]
    jne fail
.residual_verify_compared:
    xor ebx, r10d
    inc rcx
    jmp .residual_verify_loop
%endif
.residual_verify_done:
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_ROW * 8]
    mov [summary_buf + 92 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ATTENTION_SLOT * 8]
    mov [summary_buf + 93 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_ROW * 8]
    mov [summary_buf + 94 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    mov [summary_buf + 95 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_VERIFY_SLOT * 8]
    mov [summary_buf + 96 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_ACCUM_TOKEN_ROW * 8]
    mov [summary_buf + 97 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_VALUES * 8]
    mov [summary_buf + 98 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_BYTE_COUNT * 8]
    mov [summary_buf + 99 * 8], rax
    mov qword [summary_buf + 100 * 8], 1
    mov [summary_buf + 101 * 8], rbx
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_COUNT * 8]
    mov [summary_buf + 102 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_GATE_CHANNELS * 8]
    mov [summary_buf + 103 * 8], rax
    mov rax, [layer_probe_in + LAYER_PROBE_HEAD_DIM * 8]
    mov [summary_buf + 104 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_GRID_BLOCKS * 8]
    mov [summary_buf + 105 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_THREAD_COUNT * 8]
    mov [summary_buf + 106 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_TOKEN_ROWS * 8]
    mov [summary_buf + 107 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RESIDUAL_ROW_STRIDE * 8]
    mov [summary_buf + 108 * 8], rax

    mov rax, [value_stream_in + VALUE_STREAM_RMS_INPUT_ROW * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_ROW * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RMS_INPUT_SLOT * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    jne fail
    mov r10, rax
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r11, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_ROW * 8]
    cmp r11, 0
    jl fail
    cmp r11, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    mov rax, r11
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_LN2_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_DTYPE_ID * 8]
    cmp rbx, DTYPE_F32
    jne fail
    mov r12, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_SLOT * 8]
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    mov rax, [value_stream_in + VALUE_STREAM_RMS_TOKEN_ROWS * 8]
    imul rax, [value_stream_in + VALUE_STREAM_RMS_ROW_STRIDE * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RMS_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RMS_GRID_BLOCKS * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RMS_TOKEN_ROWS * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_RMS_THREAD_COUNT * 8]
    cmp rax, 256
    jne fail
    mov eax, [value_stream_in + VALUE_STREAM_RMS_EPSILON_F32_BITS * 8]
    cmp eax, 0x3c000000
    jne fail

    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_RMS_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_RMS_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_RMS_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_rmsnorm]
    mov rsi, [value_stream_in + VALUE_STREAM_RMS_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_RMS_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh

    xor rcx, rcx
    xor rbx, rbx
.rmsnorm_checksum_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_RMS_VALUES * 8]
    jge .rmsnorm_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .rmsnorm_checksum_loop
.rmsnorm_checksum_done:
    mov rax, [value_stream_in + VALUE_STREAM_RMS_INPUT_ROW * 8]
    mov [summary_buf + 109 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_INPUT_SLOT * 8]
    mov [summary_buf + 110 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_ROW * 8]
    mov [summary_buf + 111 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_SLOT * 8]
    mov [summary_buf + 112 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_VALUES * 8]
    mov [summary_buf + 113 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_BYTE_COUNT * 8]
    mov [summary_buf + 114 * 8], rax
    mov qword [summary_buf + 115 * 8], 1
%endif
    mov [summary_buf + 116 * 8], rbx
    mov rax, [value_stream_in + VALUE_STREAM_RMS_THREAD_COUNT * 8]
    mov [summary_buf + 117 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_GRID_BLOCKS * 8]
    mov [summary_buf + 118 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_TOKEN_ROWS * 8]
    mov [summary_buf + 119 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_RMS_ROW_STRIDE * 8]
    mov [summary_buf + 120 * 8], rax
    mov eax, [value_stream_in + VALUE_STREAM_RMS_EPSILON_F32_BITS * 8]
    mov [summary_buf + 121 * 8], rax

    WRITE_OUTPUT rmsnorm_output_file, probe_out, RMS_PROBE_BYTES

    mov r14, [value_stream_in + VALUE_STREAM_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_ROW * 8]
    jne fail
    mov r10, [value_stream_in + VALUE_STREAM_MLP_FC_PARAM_SLOT * 8]
    cmp r10, [layer_param_index_in + r14 + LAYER_MLP_FC_SLOT * 8]
    jne fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_TOPOLOGY_ROW * 8]
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_FC_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_FC_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_COUNT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_VALUES * 8]
    jne fail
    shl rbx, 2
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_BYTE_COUNT * 8]
    jne fail

    mov r11, [value_stream_in + VALUE_STREAM_MLP_INPUT_SLOT * 8]
    cmp r11, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_ROW * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RMS_OUTPUT_ROW * 8]
    jne fail
    cmp r11, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r11]
    test rax, rax
    je fail

    mov r12, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_FC_KIND
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    mov r13, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_MLP_ACT_KIND
    jne fail
    cmp r13, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp r13, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r13]
    test rax, rax
    je fail

    mov rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_DIM * 8]
    imul rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_VALUES * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    mov rbx, [value_stream_in + VALUE_STREAM_MLP_MATMUL_THREAD_X * 8]
    dec rbx
    add rax, rbx
    inc rbx
    xor rdx, rdx
    div rbx
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_MATMUL_GRID_X * 8]
    jne fail

    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_fc_weight_seed_in]
    mov rdx, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r10, [value_stream_in + VALUE_STREAM_MLP_FC_PARAM_SLOT * 8]
    mov r11, [value_stream_in + VALUE_STREAM_MLP_INPUT_SLOT * 8]
    mov r12, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    mov [kernel_args + 5 * 8], rax

    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, MLP_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.mlp_fc_checksum_loop:
    cmp rcx, MLP_PROBE_VALUES
    jge .mlp_fc_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .mlp_fc_checksum_loop
.mlp_fc_checksum_done:
    mov [summary_buf + 138 * 8], rbx
    WRITE_OUTPUT mlp_fc_output_file, probe_out, MLP_PROBE_BYTES
%endif

    mov r12, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_SLOT * 8]
    mov r13, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_TOKEN_ROWS * 8]
    imul rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    push rax
    mov rax, rsp
    mov [kernel_args + 2 * 8], rax

    mov rdi, [cu_func_relu_squared]
    mov rsi, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

    mov r13, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r13]
    mov rdx, MLP_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.mlp_activation_checksum_loop:
    cmp rcx, MLP_PROBE_VALUES
    jge .mlp_activation_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .mlp_activation_checksum_loop
.mlp_activation_checksum_done:
    mov [summary_buf + 142 * 8], rbx
    WRITE_OUTPUT mlp_activation_output_file, probe_out, MLP_PROBE_BYTES
%endif

    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_TOPOLOGY_ROW * 8]
    mov [summary_buf + 122 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_PARAM_SLOT * 8]
    mov [summary_buf + 123 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_CHECKPOINT_OFFSET * 8]
    mov [summary_buf + 124 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_PARAM_OFFSET * 8]
    mov [summary_buf + 125 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_VALUES * 8]
    mov [summary_buf + 126 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_WEIGHT_BYTE_COUNT * 8]
    mov [summary_buf + 127 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_ROW * 8]
    mov [summary_buf + 128 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_SLOT * 8]
    mov [summary_buf + 129 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_ROW * 8]
    mov [summary_buf + 130 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_FC_OUTPUT_SLOT * 8]
    mov [summary_buf + 131 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_ROW * 8]
    mov [summary_buf + 132 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT * 8]
    mov [summary_buf + 133 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_TOKEN_ROWS * 8]
    mov [summary_buf + 134 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_INPUT_DIM * 8]
    mov [summary_buf + 135 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    mov [summary_buf + 136 * 8], rax
    mov qword [summary_buf + 137 * 8], 1
    mov rax, [value_stream_in + VALUE_STREAM_MLP_MATMUL_THREAD_X * 8]
    mov [summary_buf + 139 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_MATMUL_GRID_X * 8]
    mov [summary_buf + 140 * 8], rax
    mov qword [summary_buf + 141 * 8], 1
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_THREAD_COUNT * 8]
    mov [summary_buf + 143 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_GRID_BLOCKS * 8]
    mov [summary_buf + 144 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_TOKEN_ROWS * 8]
    imul rax, [value_stream_in + VALUE_STREAM_MLP_OUTPUT_DIM * 8]
    mov [summary_buf + 145 * 8], rax

    mov r14, [value_stream_in + VALUE_STREAM_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_ROW * 8]
    jne fail
    mov r10, [value_stream_in + VALUE_STREAM_MLP_PROJ_PARAM_SLOT * 8]
    cmp r10, [layer_param_index_in + r14 + LAYER_MLP_PROJ_SLOT * 8]
    jne fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOPOLOGY_ROW * 8]
    imul rax, CHECKPOINT_INDEX_ROW_BYTES
    mov rbx, [checkpoint_index_in + rax + CP_CHECKPOINT_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_PROJ_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_PARAM_OFFSET * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_PROJ_PARAM_OFFSET * 8]
    jne fail
    mov rbx, [checkpoint_index_in + rax + CP_COUNT * 8]
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_VALUES * 8]
    jne fail
    shl rbx, 2
    cmp rbx, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_BYTE_COUNT * 8]
    jne fail

    mov r11, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_SLOT * 8]
    cmp r11, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_ROW * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_ACTIVATION_OUTPUT_ROW * 8]
    jne fail
    mov r12, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_MLP_OUT_KIND
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    mov r13, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_INPUT_SLOT * 8]
    cmp r13, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_INPUT_ROW * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_RESIDUAL_OUTPUT_ROW * 8]
    jne fail
    mov r14, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_SLOT * 8]
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_ROW * 8]
    cmp rax, 0
    jl fail
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jge fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_RES2_KIND
    jne fail
    cmp r14, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp r14, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail

    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_DIM * 8]
    imul rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_DIM * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_VALUES * 8]
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOKEN_ROWS * 8]
    imul rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_DIM * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    jne fail

    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_proj_weight_seed_in]
    mov rdx, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r10, [value_stream_in + VALUE_STREAM_MLP_PROJ_PARAM_SLOT * 8]
    mov r11, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_SLOT * 8]
    mov r12, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_DIM * 8]
    mov [kernel_args + 5 * 8], rax

    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.mlp_proj_checksum_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    jge .mlp_proj_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .mlp_proj_checksum_loop
.mlp_proj_checksum_done:
    mov [summary_buf + 164 * 8], rbx
    WRITE_OUTPUT mlp_proj_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r12, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT * 8]
    mov r13, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_INPUT_SLOT * 8]
    mov r14, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax

    mov rdi, [cu_func_residual_add]
    mov rsi, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.res2_checksum_loop:
    cmp rcx, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    jge .res2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .res2_checksum_loop
.res2_checksum_done:
    mov [summary_buf + 168 * 8], rbx
    WRITE_OUTPUT res2_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOPOLOGY_ROW * 8]
    mov [summary_buf + 146 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_PARAM_SLOT * 8]
    mov [summary_buf + 147 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_CHECKPOINT_OFFSET * 8]
    mov [summary_buf + 148 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_PARAM_OFFSET * 8]
    mov [summary_buf + 149 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_VALUES * 8]
    mov [summary_buf + 150 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_WEIGHT_BYTE_COUNT * 8]
    mov [summary_buf + 151 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_ROW * 8]
    mov [summary_buf + 152 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_SLOT * 8]
    mov [summary_buf + 153 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_ROW * 8]
    mov [summary_buf + 154 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_SLOT * 8]
    mov [summary_buf + 155 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_INPUT_ROW * 8]
    mov [summary_buf + 156 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_INPUT_SLOT * 8]
    mov [summary_buf + 157 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_ROW * 8]
    mov [summary_buf + 158 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_SLOT * 8]
    mov [summary_buf + 159 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_TOKEN_ROWS * 8]
    mov [summary_buf + 160 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_INPUT_DIM * 8]
    mov [summary_buf + 161 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_DIM * 8]
    mov [summary_buf + 162 * 8], rax
    mov qword [summary_buf + 163 * 8], 1
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_MATMUL_THREAD_X * 8]
    mov [summary_buf + 165 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_MATMUL_GRID_X * 8]
    mov [summary_buf + 166 * 8], rax
    mov qword [summary_buf + 167 * 8], 1
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_THREAD_COUNT * 8]
    mov [summary_buf + 169 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_RESIDUAL_GRID_BLOCKS * 8]
    mov [summary_buf + 170 * 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_MLP_PROJ_OUTPUT_VALUES * 8]
    mov [summary_buf + 171 * 8], rax

    mov rax, [interlayer_probe_in + INTERLAYER_SOURCE_LAYER_IDX * 8]
    cmp rax, [value_stream_in + VALUE_STREAM_LAYER_IDX * 8]
    jne fail
    mov rax, [interlayer_probe_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    mov rbx, [interlayer_probe_in + INTERLAYER_SOURCE_LAYER_IDX * 8]
    inc rbx
    cmp rax, rbx
    jne fail
    cmp rax, [interlayer_probe_in + INTERLAYER_SCALAR_INDEX * 8]
    jne fail
    mov rax, [interlayer_probe_in + INTERLAYER_VALUES * 8]
    mov rbx, [interlayer_probe_in + INTERLAYER_TOKEN_ROWS * 8]
    imul rbx, [interlayer_probe_in + INTERLAYER_ROW_STRIDE * 8]
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [interlayer_probe_in + INTERLAYER_BYTE_COUNT * 8]
    jne fail

    mov r10, [interlayer_probe_in + INTERLAYER_RESID_PARAM_SLOT * 8]
    mov r11, [interlayer_probe_in + INTERLAYER_RESID_TOPOLOGY_ROW * 8]
    imul r11, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r11 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_RESID_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r11 + CP_PARAM_OFFSET * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_RESID_PARAM_OFFSET * 8]
    jne fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r12, [interlayer_probe_in + INTERLAYER_X0_PARAM_SLOT * 8]
    mov r11, [interlayer_probe_in + INTERLAYER_X0_TOPOLOGY_ROW * 8]
    imul r11, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r11 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_X0_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r11 + CP_PARAM_OFFSET * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_X0_PARAM_OFFSET * 8]
    jne fail
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    CHECK_LAMBDA_SEED_PROBES interlayer_probe_in

    mov rdi, [d_ptrs + r10]
    lea rsi, [resid_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
    mov r12, [interlayer_probe_in + INTERLAYER_X0_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r12]
    lea rsi, [x0_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod

    mov r13, [interlayer_probe_in + INTERLAYER_X0_INPUT_SLOT * 8]
    mov rax, [interlayer_probe_in + INTERLAYER_X0_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    test rbx, rbx
    jne fail
    cmp r13, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rdi, [d_ptrs + r13]
    mov rdx, [interlayer_probe_in + INTERLAYER_BYTE_COUNT * 8]
    COPY_INTERLAYER_X0_SEED_TO_RDI

    mov r14, [interlayer_probe_in + INTERLAYER_BLEND_OUTPUT_SLOT * 8]
    mov rax, [interlayer_probe_in + INTERLAYER_BLEND_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    cmp rbx, [interlayer_probe_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    jne fail
    cmp r14, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail

    mov r15, [interlayer_probe_in + INTERLAYER_CURRENT_INPUT_SLOT * 8]
    cmp r15, [value_stream_in + VALUE_STREAM_MLP_RES2_OUTPUT_SLOT * 8]
    jne fail
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    mov r10, [interlayer_probe_in + INTERLAYER_RESID_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 2 * 8], rax
    mov r12, [interlayer_probe_in + INTERLAYER_X0_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 4 * 8], rax
    lea rax, [interlayer_probe_in + INTERLAYER_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [interlayer_probe_in + INTERLAYER_VALUES * 8]
    mov [kernel_args + 6 * 8], rax

    mov rdi, [cu_func_interlayer_blend]
    mov rsi, [interlayer_probe_in + INTERLAYER_BLEND_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [interlayer_probe_in + INTERLAYER_BLEND_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [interlayer_probe_in + INTERLAYER_BLEND_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [interlayer_probe_in + INTERLAYER_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.interlayer_blend_checksum_loop:
    cmp rcx, [interlayer_probe_in + INTERLAYER_VALUES * 8]
    jge .interlayer_blend_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .interlayer_blend_checksum_loop
.interlayer_blend_checksum_done:
    mov [summary_buf + 203 * 8], rbx
    WRITE_OUTPUT interlayer_blend_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r15, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
    mov rax, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_LN1_KIND
    jne fail
    cmp r15, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 1 * 8], rax
    lea rax, [interlayer_probe_in + INTERLAYER_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [interlayer_probe_in + INTERLAYER_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [interlayer_probe_in + INTERLAYER_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_rmsnorm]
    mov rsi, [interlayer_probe_in + INTERLAYER_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [interlayer_probe_in + INTERLAYER_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r15, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [interlayer_probe_in + INTERLAYER_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.interlayer_norm_checksum_loop:
    cmp rcx, [interlayer_probe_in + INTERLAYER_VALUES * 8]
    jge .interlayer_norm_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .interlayer_norm_checksum_loop
.interlayer_norm_checksum_done:
    mov [summary_buf + 205 * 8], rbx
    WRITE_OUTPUT interlayer_norm_output_file, probe_out, RMS_PROBE_BYTES
%endif

    xor rcx, rcx
.interlayer_summary_copy_loop:
    cmp rcx, INTERLAYER_FIELDS
    jge .interlayer_summary_copy_done
    mov rax, [interlayer_probe_in + rcx * 8]
    mov [summary_buf + 172 * 8 + rcx * 8], rax
    inc rcx
    jmp .interlayer_summary_copy_loop
.interlayer_summary_copy_done:
    mov qword [summary_buf + 202 * 8], 1
    mov qword [summary_buf + 204 * 8], 1

    mov rax, [attention_projection_in + ATTN_LAYER_IDX * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    jne fail
    cmp rax, [attention_projection_in + ATTN_LAYER_PARAM_ROW * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_INPUT_ROW * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_ROW * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_INPUT_SLOT * 8]
    cmp rax, [interlayer_probe_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_TOKEN_ROWS * 8]
    imul rax, [attention_projection_in + ATTN_OUTPUT_DIM * 8]
    cmp rax, [attention_projection_in + ATTN_OUTPUT_VALUES * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_INPUT_DIM * 8]
    imul rax, [attention_projection_in + ATTN_OUTPUT_DIM * 8]
    cmp rax, [attention_projection_in + ATTN_WEIGHT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [attention_projection_in + ATTN_WEIGHT_BYTE_COUNT * 8]
    jne fail

    mov r14, [attention_projection_in + ATTN_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [attention_projection_in + ATTN_Q_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_ROW * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_Q_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_SLOT * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_K_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_ROW * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_K_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_SLOT * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_V_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_ROW * 8]
    jne fail
    mov rax, [attention_projection_in + ATTN_V_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_SLOT * 8]
    jne fail

    xor rcx, rcx
.attention_summary_copy_loop:
    cmp rcx, ATTENTION_PROJECTION_FIELDS
    jge .attention_summary_copy_done
    mov rax, [attention_projection_in + rcx * 8]
    mov [summary_buf + 206 * 8 + rcx * 8], rax
    inc rcx
    jmp .attention_summary_copy_loop
.attention_summary_copy_done:

    RUN_ATTN_PROJECTION attention_projection_in, ATTN_Q_TOPOLOGY_ROW, ATTN_Q_PARAM_SLOT, ATTN_Q_CHECKPOINT_OFFSET, ATTN_Q_PARAM_OFFSET, ATTN_Q_OUTPUT_ROW, ATTN_Q_OUTPUT_SLOT, ACT_Q_KIND, attention_q_weight_seed_in, attention_q_output_file, 238, 239
    RUN_ATTN_PROJECTION attention_projection_in, ATTN_K_TOPOLOGY_ROW, ATTN_K_PARAM_SLOT, ATTN_K_CHECKPOINT_OFFSET, ATTN_K_PARAM_OFFSET, ATTN_K_OUTPUT_ROW, ATTN_K_OUTPUT_SLOT, ACT_K_KIND, attention_k_weight_seed_in, attention_k_output_file, 240, 241
    RUN_ATTN_PROJECTION attention_projection_in, ATTN_V_TOPOLOGY_ROW, ATTN_V_PARAM_SLOT, ATTN_V_CHECKPOINT_OFFSET, ATTN_V_PARAM_OFFSET, ATTN_V_OUTPUT_ROW, ATTN_V_OUTPUT_SLOT, ACT_V_KIND, attention_v_weight_seed_in, attention_v_output_file, 242, 243

    mov rax, [rotary_qk_in + ROTARY_LAYER_IDX * 8]
    cmp rax, [attention_projection_in + ATTN_LAYER_IDX * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    cmp rax, [attention_projection_in + ATTN_TOKEN_ROWS * 8]
    jne fail
    cmp rax, [rotary_qk_in + ROTARY_POSITION_COUNT * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_HEAD_COUNT * 8]
    cmp rax, [attention_projection_in + ATTN_HEAD_COUNT * 8]
    jne fail
    imul rax, [rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    cmp rax, [rotary_qk_in + ROTARY_GRID_BLOCKS * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_HEAD_DIM * 8]
    cmp rax, [attention_projection_in + ATTN_HEAD_DIM * 8]
    jne fail
    cmp rax, [rotary_qk_in + ROTARY_THREAD_COUNT * 8]
    jne fail
    mov rbx, [rotary_qk_in + ROTARY_DIM * 8]
    shl rbx, 1
    cmp rax, rbx
    jne fail
    mov rax, [rotary_qk_in + ROTARY_Q_OUTPUT_ROW * 8]
    cmp rax, [attention_projection_in + ATTN_Q_OUTPUT_ROW * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_Q_OUTPUT_SLOT * 8]
    cmp rax, [attention_projection_in + ATTN_Q_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_K_OUTPUT_ROW * 8]
    cmp rax, [attention_projection_in + ATTN_K_OUTPUT_ROW * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_K_OUTPUT_SLOT * 8]
    cmp rax, [attention_projection_in + ATTN_K_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_TRIG_VALUES * 8]
    shl rax, 2
    cmp rax, [rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    jne fail
    mov rax, [rotary_qk_in + ROTARY_OUTPUT_VALUES * 8]
    cmp rax, [attention_projection_in + ATTN_OUTPUT_VALUES * 8]
    jne fail
    cmp qword [rotary_qk_in + ROTARY_THETA_F32_BITS * 8], 0x47c35000
    jne fail
    cmp qword [rotary_qk_in + ROTARY_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail
    cmp qword [rotary_qk_in + ROTARY_SCALE_F32_BITS * 8], 0x3f99999a
    jne fail

    xor rcx, rcx
.rotary_summary_copy_loop:
    cmp rcx, ROTARY_QK_FIELDS
    jge .rotary_summary_copy_done
    mov rax, [rotary_qk_in + rcx * 8]
    mov [summary_buf + 244 * 8 + rcx * 8], rax
    inc rcx
    jmp .rotary_summary_copy_loop
.rotary_summary_copy_done:

    lea rdi, [d_rotary_cos]
    mov rsi, [rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rax, [d_rotary_cos]
    test rax, rax
    je fail
    lea rdi, [d_rotary_sin]
    mov rsi, [rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rax, [d_rotary_sin]
    test rax, rax
    je fail
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    RUN_ROTARY_QK rotary_qk_in, ROTARY_Q_OUTPUT_SLOT, attention_q_rotary_output_file, 262, 263
    RUN_ROTARY_QK rotary_qk_in, ROTARY_K_OUTPUT_SLOT, attention_k_rotary_output_file, 264, 265

    mov rdi, [d_rotary_sin]
    call cuda_mem_free
    mov qword [d_rotary_sin], 0
    mov rdi, [d_rotary_cos]
    call cuda_mem_free
    mov qword [d_rotary_cos], 0

    mov rax, [attention_score_in + SCORE_LAYER_IDX * 8]
    cmp rax, [rotary_qk_in + ROTARY_LAYER_IDX * 8]
    jne fail
    cmp rax, [attention_score_in + SCORE_LAYER_PARAM_ROW * 8]
    jne fail
    mov r14, rax
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_ATTENTION_WINDOW * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_TOKEN_ROWS * 8]
    cmp rax, [rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_HEAD_COUNT * 8]
    cmp rax, [rotary_qk_in + ROTARY_HEAD_COUNT * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_HEAD_DIM * 8]
    cmp rax, [rotary_qk_in + ROTARY_HEAD_DIM * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_Q_OUTPUT_ROW * 8]
    cmp rax, [rotary_qk_in + ROTARY_Q_OUTPUT_ROW * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_Q_OUTPUT_SLOT * 8]
    cmp rax, [rotary_qk_in + ROTARY_Q_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_K_OUTPUT_ROW * 8]
    cmp rax, [rotary_qk_in + ROTARY_K_OUTPUT_ROW * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_K_OUTPUT_SLOT * 8]
    cmp rax, [rotary_qk_in + ROTARY_K_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_WORKSPACE_ROW * 8]
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jae fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, 11
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, [attention_score_in + SCORE_WORKSPACE_SLOT * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rbx, [attention_score_in + SCORE_WORKSPACE_VALUES * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_BYTE_COUNT * 8]
    cmp rbx, [attention_score_in + SCORE_WORKSPACE_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_HEAD_COUNT * 8]
    imul rax, [attention_score_in + SCORE_TOKEN_ROWS * 8]
%ifdef D24_BATCHED_TRAINING
    imul rax, D24_SEQ_LEN
%else
    imul rax, [attention_score_in + SCORE_TOKEN_ROWS * 8]
%endif
    cmp rax, [attention_score_in + SCORE_PROBE_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_score_in + SCORE_PROBE_VALUES * 8]
    mov rbx, [attention_score_in + SCORE_THREAD_COUNT * 8]
    dec rbx
    add rax, rbx
    inc rbx
    xor rdx, rdx
    div rbx
    cmp rax, [attention_score_in + SCORE_GRID_BLOCKS * 8]
    jne fail
    cmp qword [attention_score_in + SCORE_CAUSAL * 8], 1
    jne fail
    mov eax, 0xff800000
    cmp rax, [attention_score_in + SCORE_MASKED_F32_BITS * 8]
    jne fail

    xor rcx, rcx
.attention_score_summary_copy_loop:
    cmp rcx, ATTENTION_SCORE_FIELDS
    jge .attention_score_summary_copy_done
    mov rax, [attention_score_in + rcx * 8]
    mov [summary_buf + 266 * 8 + rcx * 8], rax
    inc rcx
    jmp .attention_score_summary_copy_loop
.attention_score_summary_copy_done:

    lea rdi, [d_attention_scores]
    mov rsi, [attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rax, [d_attention_scores]
    test rax, rax
    je fail

    mov r12, [attention_score_in + SCORE_Q_OUTPUT_SLOT * 8]
    mov r13, [attention_score_in + SCORE_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_score_in + SCORE_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [attention_score_in + SCORE_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [attention_score_in + SCORE_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [attention_score_in + SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax

%ifdef D24_BLOCK_DIAG
    lea rax, [bdiag_subseq_len]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_attention_scores_f32_bdiag]
%else
    mov rdi, [cu_func_attention_scores]
%endif
    mov rsi, [attention_score_in + SCORE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [attention_score_in + SCORE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH score
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.attention_score_checksum_loop:
    cmp rcx, [attention_score_in + SCORE_PROBE_VALUES * 8]
    jge .attention_score_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .attention_score_checksum_loop
.attention_score_checksum_done:
    mov qword [summary_buf + 287 * 8], 1
    mov [summary_buf + 288 * 8], rbx
    WRITE_OUTPUT attention_scores_output_file, probe_out, [attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
%endif

    mov rax, [attention_value_in + VALUE_LAYER_IDX * 8]
    cmp rax, [attention_score_in + SCORE_LAYER_IDX * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_TOKEN_ROWS * 8]
    cmp rax, [attention_score_in + SCORE_TOKEN_ROWS * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_HEAD_COUNT * 8]
    cmp rax, [attention_score_in + SCORE_HEAD_COUNT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_HEAD_DIM * 8]
    cmp rax, [attention_score_in + SCORE_HEAD_DIM * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_SCORE_PROBE_VALUES * 8]
    cmp rax, [attention_score_in + SCORE_PROBE_VALUES * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_SCORE_PROBE_BYTE_COUNT * 8]
    cmp rax, [attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_PROBS_WORKSPACE_ROW * 8]
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jae fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_PROBS_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, [attention_value_in + VALUE_PROBS_WORKSPACE_SLOT * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rbx, [attention_value_in + VALUE_PROBS_WORKSPACE_VALUES * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_BYTE_COUNT * 8]
    cmp rbx, [attention_value_in + VALUE_PROBS_WORKSPACE_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_PROBS_PROBE_VALUES * 8]
    cmp rax, [attention_value_in + VALUE_SCORE_PROBE_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_V_OUTPUT_ROW * 8]
    cmp rax, [attention_projection_in + ATTN_V_OUTPUT_ROW * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_V_OUTPUT_SLOT * 8]
    cmp rax, [attention_projection_in + ATTN_V_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_ATTN_OUTPUT_ROW * 8]
    cmp rax, ACTIVATION_WORKSPACE_PLAN_ROWS
    jae fail
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_ATTN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    cmp rbx, [attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_ELEMENT_COUNT * 8]
    cmp rbx, [attention_value_in + VALUE_ATTN_WORKSPACE_VALUES * 8]
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_BYTE_COUNT * 8]
    cmp rbx, [attention_value_in + VALUE_ATTN_WORKSPACE_BYTE_COUNT * 8]
    jne fail
    mov r12, [attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail
    mov rax, [attention_value_in + VALUE_TOKEN_ROWS * 8]
    imul rax, [attention_value_in + VALUE_HEAD_COUNT * 8]
    imul rax, [attention_value_in + VALUE_HEAD_DIM * 8]
    cmp rax, [attention_value_in + VALUE_OUTPUT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [attention_value_in + VALUE_OUTPUT_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_value_in + VALUE_HEAD_COUNT * 8]
    imul rax, [attention_value_in + VALUE_TOKEN_ROWS * 8]
    cmp rax, [attention_value_in + VALUE_SOFTMAX_ROWS * 8]
    jne fail
    cmp rax, [attention_value_in + VALUE_SOFTMAX_GRID_BLOCKS * 8]
    jne fail
%ifdef D24_BATCHED_TRAINING
    mov rax, D24_SEQ_LEN
%else
    mov rax, [attention_value_in + VALUE_TOKEN_ROWS * 8]
%endif
    cmp rax, [attention_value_in + VALUE_SOFTMAX_COLS * 8]
    jne fail
    cmp qword [attention_value_in + VALUE_MASKED_PROBABILITY_F32_BITS * 8], 0
    jne fail
    cmp qword [attention_value_in + VALUE_ROW_SUM_F32_BITS * 8], 0x3f800000
    jne fail

    xor rcx, rcx
.attention_value_summary_copy_loop:
    cmp rcx, ATTENTION_VALUE_FIELDS
    jge .attention_value_summary_copy_done
    mov rax, [attention_value_in + rcx * 8]
    mov [summary_buf + 289 * 8 + rcx * 8], rax
    inc rcx
    jmp .attention_value_summary_copy_loop
.attention_value_summary_copy_done:

    lea rdi, [d_attention_probs]
    mov rsi, [attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rax, [d_attention_probs]
    test rax, rax
    je fail

    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_attention_probs]
    mov [kernel_args + 1 * 8], rax
    lea rax, [attention_value_in + VALUE_SOFTMAX_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_value_in + VALUE_SOFTMAX_COLS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_softmax]
    mov rsi, [attention_value_in + VALUE_SOFTMAX_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [attention_value_in + VALUE_SOFTMAX_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_REGISTER_SOFTMAX_ROWS attention_value_in + VALUE_SOFTMAX_COLS * 8
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_probs]
    mov rdx, [attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.attention_probs_checksum_loop:
    cmp rcx, [attention_value_in + VALUE_PROBS_PROBE_VALUES * 8]
    jge .attention_probs_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .attention_probs_checksum_loop
.attention_probs_checksum_done:
    mov qword [summary_buf + 317 * 8], 1
    mov [summary_buf + 318 * 8], rbx
    WRITE_OUTPUT attention_probs_output_file, probe_out, [attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
%endif

    mov r13, [attention_value_in + VALUE_V_OUTPUT_SLOT * 8]
    mov r14, [attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_value_in + VALUE_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [attention_value_in + VALUE_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [attention_value_in + VALUE_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [attention_value_in + VALUE_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax

    mov rdi, [cu_func_attention_value]
    mov rsi, [attention_value_in + VALUE_AGGREGATE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [attention_value_in + VALUE_AGGREGATE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [attention_value_in + VALUE_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.attention_value_checksum_loop:
    cmp rcx, [attention_value_in + VALUE_OUTPUT_VALUES * 8]
    jge .attention_value_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .attention_value_checksum_loop
.attention_value_checksum_done:
    mov qword [summary_buf + 319 * 8], 1
    mov [summary_buf + 320 * 8], rbx
    WRITE_OUTPUT attention_value_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rdi, [d_attention_probs]
    call cuda_mem_free
    mov qword [d_attention_probs], 0
    jmp .after_layer3_value_stage

.layer3_value_stage:
    mov rax, [layer3_attention_value_in + VALUE_LAYER_IDX * 8]
    cmp rax, [layer3_attention_score_in + SCORE_LAYER_IDX * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_TOKEN_ROWS * 8]
    cmp rax, [layer3_attention_score_in + SCORE_TOKEN_ROWS * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_HEAD_COUNT * 8]
    cmp rax, [layer3_attention_score_in + SCORE_HEAD_COUNT * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_HEAD_DIM * 8]
    cmp rax, [layer3_attention_score_in + SCORE_HEAD_DIM * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_SCORE_PROBE_VALUES * 8]
    cmp rax, [layer3_attention_score_in + SCORE_PROBE_VALUES * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_V_OUTPUT_SLOT * 8]
    cmp rax, [layer3_value_residual_in + VR_V_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_value_in + VALUE_OUTPUT_VALUES * 8]
    mov rbx, [layer3_attention_value_in + VALUE_TOKEN_ROWS * 8]
    imul rbx, [layer3_attention_value_in + VALUE_HEAD_COUNT * 8]
    imul rbx, [layer3_attention_value_in + VALUE_HEAD_DIM * 8]
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [layer3_attention_value_in + VALUE_OUTPUT_BYTE_COUNT * 8]
    jne fail

    xor rcx, rcx
.layer3_value_summary_copy_loop:
    cmp rcx, ATTENTION_VALUE_FIELDS
    jge .layer3_value_summary_copy_done
    mov rax, [layer3_attention_value_in + rcx * 8]
    mov [summary_buf + 551 * 8 + rcx * 8], rax
    inc rcx
    jmp .layer3_value_summary_copy_loop
.layer3_value_summary_copy_done:

    lea rdi, [d_attention_probs]
    mov rsi, [layer3_attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_attention_probs]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_SOFTMAX_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_SOFTMAX_COLS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_softmax]
    mov rsi, [layer3_attention_value_in + VALUE_SOFTMAX_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer3_attention_value_in + VALUE_SOFTMAX_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_REGISTER_SOFTMAX_ROWS layer3_attention_value_in + VALUE_SOFTMAX_COLS * 8
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_probs]
    mov rdx, [layer3_attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.layer3_probs_checksum_loop:
    cmp rcx, [layer3_attention_value_in + VALUE_PROBS_PROBE_VALUES * 8]
    jge .layer3_probs_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .layer3_probs_checksum_loop
.layer3_probs_checksum_done:
    mov qword [summary_buf + 579 * 8], 1
    mov [summary_buf + 580 * 8], rbx
    WRITE_OUTPUT layer3_probs_output_file, probe_out, [layer3_attention_value_in + VALUE_PROBS_PROBE_BYTE_COUNT * 8]
%endif

    mov r13, [layer3_attention_value_in + VALUE_V_OUTPUT_SLOT * 8]
    mov r14, [layer3_attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer3_attention_value_in + VALUE_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax

    mov rdi, [cu_func_attention_value]
    mov rsi, [layer3_attention_value_in + VALUE_AGGREGATE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer3_attention_value_in + VALUE_AGGREGATE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [layer3_attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [layer3_attention_value_in + VALUE_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.layer3_attention_value_checksum_loop:
    cmp rcx, [layer3_attention_value_in + VALUE_OUTPUT_VALUES * 8]
    jge .layer3_attention_value_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .layer3_attention_value_checksum_loop
.layer3_attention_value_checksum_done:
    mov qword [summary_buf + 581 * 8], 1
    mov [summary_buf + 582 * 8], rbx
    WRITE_OUTPUT layer3_attention_value_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rdi, [d_attention_probs]
    call cuda_mem_free
    mov qword [d_attention_probs], 0
    ret

.after_layer3_value_stage:
    mov rax, [attention_output_in + OUTPUT_LAYER_IDX * 8]
    cmp rax, [attention_value_in + VALUE_LAYER_IDX * 8]
    jne fail
    cmp rax, [attention_output_in + OUTPUT_LAYER_PARAM_ROW * 8]
    jne fail
    mov r14, rax
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [attention_output_in + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_ROW * 8]
    jne fail
    mov rax, [attention_output_in + OUTPUT_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_SLOT * 8]
    jne fail
    mov r10, [attention_output_in + OUTPUT_PROJ_TOPOLOGY_ROW * 8]
    imul r10, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [attention_output_in + OUTPUT_PROJ_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_PARAM_OFFSET * 8]
    cmp rax, [attention_output_in + OUTPUT_PROJ_PARAM_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_COUNT * 8]
    cmp rax, [attention_output_in + OUTPUT_WEIGHT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [attention_output_in + OUTPUT_WEIGHT_BYTE_COUNT * 8]
    jne fail
    mov rax, [attention_output_in + OUTPUT_INPUT_ROW * 8]
    cmp rax, [attention_value_in + VALUE_ATTN_OUTPUT_ROW * 8]
    jne fail
    mov rax, [attention_output_in + OUTPUT_INPUT_SLOT * 8]
    cmp rax, [attention_value_in + VALUE_ATTN_OUTPUT_SLOT * 8]
    jne fail

    mov r12, [attention_output_in + OUTPUT_PROJECTION_SLOT * 8]
    mov rax, [attention_output_in + OUTPUT_PROJECTION_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_ATTN_PROJ_KIND
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail
    mov r13, [attention_output_in + OUTPUT_RESIDUAL_INPUT_SLOT * 8]
    mov rax, [attention_output_in + OUTPUT_RESIDUAL_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    cmp rbx, [attention_output_in + OUTPUT_LAYER_IDX * 8]
    jne fail
    cmp r13, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r13]
    test rax, rax
    je fail
    mov r14, [attention_output_in + OUTPUT_RES1_SLOT * 8]
    mov rax, [attention_output_in + OUTPUT_RES1_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_RES1_KIND
    jne fail
    cmp r14, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail
    mov rax, [attention_output_in + OUTPUT_INPUT_DIM * 8]
    imul rax, [attention_output_in + OUTPUT_DIM * 8]
    cmp rax, [attention_output_in + OUTPUT_WEIGHT_VALUES * 8]
    jne fail
    mov rax, [attention_output_in + OUTPUT_TOKEN_ROWS * 8]
    imul rax, [attention_output_in + OUTPUT_DIM * 8]
    cmp rax, [attention_output_in + OUTPUT_VALUES * 8]
    jne fail

    xor rcx, rcx
.attention_output_summary_copy_loop:
    cmp rcx, ATTENTION_OUTPUT_FIELDS
    jge .attention_output_summary_copy_done
    mov rax, [attention_output_in + rcx * 8]
    mov [summary_buf + 321 * 8 + rcx * 8], rax
    inc rcx
    jmp .attention_output_summary_copy_loop
.attention_output_summary_copy_done:

    mov r10, [attention_output_in + OUTPUT_PROJ_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [attention_output_weight_seed_in]
    mov rdx, [attention_output_in + OUTPUT_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r10, [attention_output_in + OUTPUT_PROJ_PARAM_SLOT * 8]
    mov r11, [attention_output_in + OUTPUT_INPUT_SLOT * 8]
    mov r12, [attention_output_in + OUTPUT_PROJECTION_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_output_in + OUTPUT_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [attention_output_in + OUTPUT_INPUT_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [attention_output_in + OUTPUT_DIM * 8]
    mov [kernel_args + 5 * 8], rax

    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [attention_output_in + OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.attention_output_projection_checksum_loop:
    cmp rcx, [attention_output_in + OUTPUT_VALUES * 8]
    jge .attention_output_projection_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .attention_output_projection_checksum_loop
.attention_output_projection_checksum_done:
    mov qword [summary_buf + 345 * 8], 1
    mov [summary_buf + 346 * 8], rbx
    WRITE_OUTPUT attention_output_projection_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [attention_output_in + OUTPUT_RESIDUAL_INPUT_SLOT * 8]
    mov r14, [attention_output_in + OUTPUT_RES1_SLOT * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_output_in + OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax

    mov rdi, [cu_func_residual_add]
    mov rsi, [attention_output_in + OUTPUT_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [attention_output_in + OUTPUT_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [attention_output_in + OUTPUT_VALUES * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.layer2_res1_checksum_loop:
    cmp rcx, [attention_output_in + OUTPUT_VALUES * 8]
    jge .layer2_res1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .layer2_res1_checksum_loop
.layer2_res1_checksum_done:
    mov qword [summary_buf + 347 * 8], 1
    mov [summary_buf + 348 * 8], rbx
    WRITE_OUTPUT layer2_res1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rax, [block_mlp_in + BLOCK_LAYER_IDX * 8]
    cmp rax, [attention_output_in + OUTPUT_LAYER_IDX * 8]
    jne fail
    cmp rax, [block_mlp_in + BLOCK_LAYER_PARAM_ROW * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_RES1_INPUT_ROW * 8]
    cmp rax, [attention_output_in + OUTPUT_RES1_ROW * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_RES1_INPUT_SLOT * 8]
    cmp rax, [attention_output_in + OUTPUT_RES1_SLOT * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_TOKEN_ROWS * 8]
    imul rax, [block_mlp_in + BLOCK_MODEL_DIM * 8]
    cmp rax, [block_mlp_in + BLOCK_MODEL_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [block_mlp_in + BLOCK_MODEL_BYTE_COUNT * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_TOKEN_ROWS * 8]
    imul rax, [block_mlp_in + BLOCK_MLP_DIM * 8]
    cmp rax, [block_mlp_in + BLOCK_MLP_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [block_mlp_in + BLOCK_MLP_BYTE_COUNT * 8]
    jne fail
    cmp qword [block_mlp_in + BLOCK_NORM_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail

    mov r14, [block_mlp_in + BLOCK_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [block_mlp_in + BLOCK_FC_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_ROW * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_FC_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_SLOT * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_ROW * 8]
    jne fail
    mov rax, [block_mlp_in + BLOCK_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_SLOT * 8]
    jne fail

    xor rcx, rcx
.block_mlp_summary_copy_loop:
    cmp rcx, BLOCK_MLP_FIELDS
    jge .block_mlp_summary_copy_done
    mov rax, [block_mlp_in + rcx * 8]
    mov [summary_buf + 349 * 8 + rcx * 8], rax
    inc rcx
    jmp .block_mlp_summary_copy_loop
.block_mlp_summary_copy_done:

    mov r10, [block_mlp_in + BLOCK_RES1_INPUT_SLOT * 8]
    mov r12, [block_mlp_in + BLOCK_LN2_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [block_mlp_in + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [block_mlp_in + BLOCK_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [block_mlp_in + BLOCK_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [block_mlp_in + BLOCK_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [block_mlp_in + BLOCK_LN2_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [block_mlp_in + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_ln2_checksum_loop:
    cmp rcx, [block_mlp_in + BLOCK_MODEL_VALUES * 8]
    jge .block_ln2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_ln2_checksum_loop
.block_ln2_checksum_done:
    mov qword [summary_buf + 393 * 8], 1
    mov [summary_buf + 394 * 8], rbx
    WRITE_OUTPUT layer2_ln2_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r10, [block_mlp_in + BLOCK_FC_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_fc_weight_seed_in]
    mov rdx, [block_mlp_in + BLOCK_FC_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov r10, [block_mlp_in + BLOCK_FC_PARAM_SLOT * 8]
    mov r11, [block_mlp_in + BLOCK_LN2_OUTPUT_SLOT * 8]
    mov r12, [block_mlp_in + BLOCK_FC_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [block_mlp_in + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [block_mlp_in + BLOCK_FC_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [block_mlp_in + BLOCK_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_fc_checksum_loop:
    cmp rcx, [block_mlp_in + BLOCK_MLP_VALUES * 8]
    jge .block_fc_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_fc_checksum_loop
.block_fc_checksum_done:
    mov qword [summary_buf + 395 * 8], 1
    mov [summary_buf + 396 * 8], rbx
    WRITE_OUTPUT layer2_mlp_fc_output_file, probe_out, MLP_PROBE_BYTES
%endif

    mov r12, [block_mlp_in + BLOCK_FC_OUTPUT_SLOT * 8]
    mov r13, [block_mlp_in + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MLP_VALUES * 8]
    mov [kernel_args + 2 * 8], rax
    mov rdi, [cu_func_relu_squared]
    mov rsi, [block_mlp_in + BLOCK_ACTIVATION_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [block_mlp_in + BLOCK_ACTIVATION_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r13, [block_mlp_in + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r13]
    mov rdx, [block_mlp_in + BLOCK_MLP_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_activation_checksum_loop:
    cmp rcx, [block_mlp_in + BLOCK_MLP_VALUES * 8]
    jge .block_activation_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_activation_checksum_loop
.block_activation_checksum_done:
    mov qword [summary_buf + 397 * 8], 1
    mov [summary_buf + 398 * 8], rbx
    WRITE_OUTPUT layer2_mlp_activation_output_file, probe_out, MLP_PROBE_BYTES
%endif

    mov r10, [block_mlp_in + BLOCK_PROJ_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    lea rsi, [mlp_proj_weight_seed_in]
    mov rdx, [block_mlp_in + BLOCK_PROJ_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov r10, [block_mlp_in + BLOCK_PROJ_PARAM_SLOT * 8]
    mov r11, [block_mlp_in + BLOCK_ACTIVATION_OUTPUT_SLOT * 8]
    mov r12, [block_mlp_in + BLOCK_PROJ_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [block_mlp_in + BLOCK_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MODEL_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r12, [block_mlp_in + BLOCK_PROJ_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r12]
    mov rdx, [block_mlp_in + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_proj_checksum_loop:
    cmp rcx, [block_mlp_in + BLOCK_MODEL_VALUES * 8]
    jge .block_proj_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_proj_checksum_loop
.block_proj_checksum_done:
    mov qword [summary_buf + 399 * 8], 1
    mov [summary_buf + 400 * 8], rbx
    WRITE_OUTPUT layer2_mlp_proj_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r12, [block_mlp_in + BLOCK_PROJ_OUTPUT_SLOT * 8]
    mov r13, [block_mlp_in + BLOCK_RES1_INPUT_SLOT * 8]
    mov r14, [block_mlp_in + BLOCK_RES2_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [block_mlp_in + BLOCK_MODEL_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [block_mlp_in + BLOCK_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [block_mlp_in + BLOCK_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    mov r14, [block_mlp_in + BLOCK_RES2_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r14]
    mov rdx, [block_mlp_in + BLOCK_MODEL_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_res2_checksum_loop:
    cmp rcx, [block_mlp_in + BLOCK_MODEL_VALUES * 8]
    jge .block_res2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_res2_checksum_loop
.block_res2_checksum_done:
    mov qword [summary_buf + 401 * 8], 1
    mov [summary_buf + 402 * 8], rbx
    WRITE_OUTPUT layer2_res2_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rax, [block_transition_in + INTERLAYER_SOURCE_LAYER_IDX * 8]
    cmp rax, [block_mlp_in + BLOCK_LAYER_IDX * 8]
    jne fail
    mov rbx, rax
    inc rbx
    cmp rbx, [block_transition_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    jne fail
    cmp rbx, [block_transition_in + INTERLAYER_SCALAR_INDEX * 8]
    jne fail
    mov rax, [block_transition_in + INTERLAYER_CURRENT_INPUT_ROW * 8]
    cmp rax, [block_mlp_in + BLOCK_RES2_OUTPUT_ROW * 8]
    jne fail
    mov rax, [block_transition_in + INTERLAYER_CURRENT_INPUT_SLOT * 8]
    cmp rax, [block_mlp_in + BLOCK_RES2_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [block_transition_in + INTERLAYER_VALUES * 8]
    mov rbx, [block_transition_in + INTERLAYER_TOKEN_ROWS * 8]
    imul rbx, [block_transition_in + INTERLAYER_ROW_STRIDE * 8]
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [block_transition_in + INTERLAYER_BYTE_COUNT * 8]
    jne fail

    mov r10, [block_transition_in + INTERLAYER_RESID_PARAM_SLOT * 8]
    mov r11, [block_transition_in + INTERLAYER_RESID_TOPOLOGY_ROW * 8]
    imul r11, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r11 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [block_transition_in + INTERLAYER_RESID_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r11 + CP_PARAM_OFFSET * 8]
    cmp rax, [block_transition_in + INTERLAYER_RESID_PARAM_OFFSET * 8]
    jne fail
    cmp r10, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail

    mov r12, [block_transition_in + INTERLAYER_X0_PARAM_SLOT * 8]
    mov r11, [block_transition_in + INTERLAYER_X0_TOPOLOGY_ROW * 8]
    imul r11, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r11 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [block_transition_in + INTERLAYER_X0_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r11 + CP_PARAM_OFFSET * 8]
    cmp rax, [block_transition_in + INTERLAYER_X0_PARAM_OFFSET * 8]
    jne fail
    cmp r12, PTR_TABLE_BYTES
    jae fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    CHECK_LAMBDA_SEED_PROBES block_transition_in

    mov r13, [block_transition_in + INTERLAYER_CURRENT_INPUT_SLOT * 8]
    mov rax, [block_transition_in + INTERLAYER_CURRENT_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_RES2_KIND
    jne fail
    cmp r13, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r13]
    test rax, rax
    je fail

    mov r14, [block_transition_in + INTERLAYER_X0_INPUT_SLOT * 8]
    mov rax, [block_transition_in + INTERLAYER_X0_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    test rbx, rbx
    jne fail
    cmp r14, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r14]
    test rax, rax
    je fail

    mov r15, [block_transition_in + INTERLAYER_BLEND_OUTPUT_SLOT * 8]
    mov rax, [block_transition_in + INTERLAYER_BLEND_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    cmp rbx, [block_transition_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    jne fail
    cmp r15, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    lea rax, [d_ptrs + r13]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 1 * 8], rax
    mov r10, [block_transition_in + INTERLAYER_RESID_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 2 * 8], rax
    mov r12, [block_transition_in + INTERLAYER_X0_PARAM_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 4 * 8], rax
    lea rax, [block_transition_in + INTERLAYER_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [block_transition_in + INTERLAYER_VALUES * 8]
    mov [kernel_args + 6 * 8], rax

    mov rdi, [cu_func_interlayer_blend]
    mov rsi, [block_transition_in + INTERLAYER_BLEND_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [block_transition_in + INTERLAYER_BLEND_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r15, [block_transition_in + INTERLAYER_BLEND_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [block_transition_in + INTERLAYER_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_transition_blend_checksum_loop:
    cmp rcx, [block_transition_in + INTERLAYER_VALUES * 8]
    jge .block_transition_blend_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_transition_blend_checksum_loop
.block_transition_blend_checksum_done:
    mov qword [summary_buf + 433 * 8], 1
    mov [summary_buf + 434 * 8], rbx
    WRITE_OUTPUT layer3_blend_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r14, [block_transition_in + INTERLAYER_BLEND_OUTPUT_SLOT * 8]
    mov r15, [block_transition_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
    mov rax, [block_transition_in + INTERLAYER_NORM_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, ACT_LN1_KIND
    jne fail
    cmp r15, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r15]
    test rax, rax
    je fail

    lea rax, [d_ptrs + r14]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 1 * 8], rax
    lea rax, [block_transition_in + INTERLAYER_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [block_transition_in + INTERLAYER_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [block_transition_in + INTERLAYER_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_rmsnorm]
    mov rsi, [block_transition_in + INTERLAYER_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [block_transition_in + INTERLAYER_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r15, [block_transition_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [block_transition_in + INTERLAYER_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.block_transition_norm_checksum_loop:
    cmp rcx, [block_transition_in + INTERLAYER_VALUES * 8]
    jge .block_transition_norm_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .block_transition_norm_checksum_loop
.block_transition_norm_checksum_done:
    mov qword [summary_buf + 435 * 8], 1
    mov [summary_buf + 436 * 8], rbx
    WRITE_OUTPUT layer3_ln1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    xor rcx, rcx
.block_transition_summary_copy_loop:
    cmp rcx, INTERLAYER_FIELDS
    jge .block_transition_summary_copy_done
    mov rax, [block_transition_in + rcx * 8]
    mov [summary_buf + 403 * 8 + rcx * 8], rax
    inc rcx
    jmp .block_transition_summary_copy_loop
.block_transition_summary_copy_done:

    mov rax, [layer3_attention_projection_in + ATTN_LAYER_IDX * 8]
    cmp rax, [block_transition_in + INTERLAYER_NEXT_LAYER_IDX * 8]
    jne fail
    cmp rax, [layer3_attention_projection_in + ATTN_LAYER_PARAM_ROW * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_INPUT_ROW * 8]
    cmp rax, [block_transition_in + INTERLAYER_NORM_OUTPUT_ROW * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_INPUT_SLOT * 8]
    cmp rax, [block_transition_in + INTERLAYER_NORM_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_TOKEN_ROWS * 8]
    imul rax, [layer3_attention_projection_in + ATTN_OUTPUT_DIM * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_OUTPUT_VALUES * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_INPUT_DIM * 8]
    imul rax, [layer3_attention_projection_in + ATTN_OUTPUT_DIM * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_WEIGHT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer3_attention_projection_in + ATTN_WEIGHT_BYTE_COUNT * 8]
    jne fail

    mov r14, [layer3_attention_projection_in + ATTN_LAYER_PARAM_ROW * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [layer3_attention_projection_in + ATTN_Q_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_ROW * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_Q_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_K_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_ROW * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_K_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_V_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_ROW * 8]
    jne fail
    mov rax, [layer3_attention_projection_in + ATTN_V_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_SLOT * 8]
    jne fail

    xor rcx, rcx
.layer3_attention_summary_copy_loop:
    cmp rcx, ATTENTION_PROJECTION_FIELDS
    jge .layer3_attention_summary_copy_done
    mov rax, [layer3_attention_projection_in + rcx * 8]
    mov [summary_buf + 437 * 8 + rcx * 8], rax
    inc rcx
    jmp .layer3_attention_summary_copy_loop
.layer3_attention_summary_copy_done:

    RUN_ATTN_PROJECTION layer3_attention_projection_in, ATTN_Q_TOPOLOGY_ROW, ATTN_Q_PARAM_SLOT, ATTN_Q_CHECKPOINT_OFFSET, ATTN_Q_PARAM_OFFSET, ATTN_Q_OUTPUT_ROW, ATTN_Q_OUTPUT_SLOT, ACT_Q_KIND, attention_q_weight_seed_in, layer3_q_output_file, 469, 470
    RUN_ATTN_PROJECTION layer3_attention_projection_in, ATTN_K_TOPOLOGY_ROW, ATTN_K_PARAM_SLOT, ATTN_K_CHECKPOINT_OFFSET, ATTN_K_PARAM_OFFSET, ATTN_K_OUTPUT_ROW, ATTN_K_OUTPUT_SLOT, ACT_K_KIND, attention_k_weight_seed_in, layer3_k_output_file, 471, 472
    RUN_ATTN_PROJECTION layer3_attention_projection_in, ATTN_V_TOPOLOGY_ROW, ATTN_V_PARAM_SLOT, ATTN_V_CHECKPOINT_OFFSET, ATTN_V_PARAM_OFFSET, ATTN_V_OUTPUT_ROW, ATTN_V_OUTPUT_SLOT, ACT_V_KIND, attention_v_weight_seed_in, layer3_v_projection_output_file, 473, 474

    mov rax, [layer3_value_residual_in + VR_LAYER_IDX * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_LAYER_IDX * 8]
    jne fail
    cmp rax, [layer3_value_residual_in + VR_LAYER_PARAM_ROW * 8]
    jne fail
    mov r14, rax
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    cmp qword [layer_param_index_in + r14 + LAYER_HAS_VALUE_EMBED * 8], 1
    jne fail
    mov rax, [layer3_value_residual_in + VR_GATE_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VE_GATE_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_GATE_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VE_GATE_SLOT * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_VALUE_EMBED_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VALUE_EMBED_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_VALUE_EMBED_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VALUE_EMBED_SLOT * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_INPUT_ROW * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_INPUT_ROW * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_INPUT_SLOT * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_INPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_V_OUTPUT_ROW * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_V_OUTPUT_ROW * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_V_OUTPUT_SLOT * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_V_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_value_residual_in + VR_STREAM_VALUES * 8]
    mov rbx, [layer3_value_residual_in + VR_TOKEN_ROWS * 8]
    imul rbx, [layer3_value_residual_in + VR_HEAD_COUNT * 8]
    imul rbx, [layer3_value_residual_in + VR_HEAD_DIM * 8]
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [layer3_value_residual_in + VR_STREAM_BYTE_COUNT * 8]
    jne fail

    mov r10, [layer3_value_residual_in + VR_GATE_TOPOLOGY_ROW * 8]
    imul r10, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [layer3_value_residual_in + VR_GATE_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_PARAM_OFFSET * 8]
    cmp rax, [layer3_value_residual_in + VR_GATE_PARAM_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_COUNT * 8]
    cmp rax, [layer3_value_residual_in + VR_GATE_WEIGHT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer3_value_residual_in + VR_GATE_WEIGHT_BYTE_COUNT * 8]
    jne fail

    mov r10, [layer3_value_residual_in + VR_VALUE_EMBED_TOPOLOGY_ROW * 8]
    imul r10, CHECKPOINT_INDEX_ROW_BYTES
    mov rax, [checkpoint_index_in + r10 + CP_CHECKPOINT_OFFSET * 8]
    cmp rax, [layer3_value_residual_in + VR_VALUE_EMBED_CHECKPOINT_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_PARAM_OFFSET * 8]
    cmp rax, [layer3_value_residual_in + VR_VALUE_EMBED_PARAM_OFFSET * 8]
    jne fail
    mov rax, [checkpoint_index_in + r10 + CP_COUNT * 8]
    cmp rax, [layer3_value_residual_in + VR_VALUE_EMBED_SOURCE_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer3_value_residual_in + VR_VALUE_EMBED_SOURCE_BYTE_COUNT * 8]
    jne fail

    mov r12, [layer3_value_residual_in + VR_STREAM_WORKSPACE_SLOT * 8]
    mov rax, [layer3_value_residual_in + VR_STREAM_WORKSPACE_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rbx, [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8]
    cmp rbx, 5
    jne fail
    cmp r12, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [d_ptrs + r12]
    test rax, rax
    je fail

    mov r10, [layer3_value_residual_in + VR_GATE_PARAM_SLOT * 8]
    mov rax, [d_ptrs + r10]
    test rax, rax
    je fail
    mov rdi, rax
    lea rsi, [layer3_value_gate_seed_in]
    mov rdx, [layer3_value_residual_in + VR_GATE_WEIGHT_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    mov r12, [layer3_value_residual_in + VR_STREAM_WORKSPACE_SLOT * 8]
    mov rdi, [d_ptrs + r12]
    mov rdx, [layer3_value_residual_in + VR_STREAM_BYTE_COUNT * 8]
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer3_value_residual_in + VR_LAYER_IDX * 8]

    xor rcx, rcx
.layer3_value_residual_summary_copy_loop:
    cmp rcx, VALUE_RESIDUAL_FIELDS
    jge .layer3_value_residual_summary_copy_done
    mov rax, [layer3_value_residual_in + rcx * 8]
    mov [summary_buf + 475 * 8 + rcx * 8], rax
    inc rcx
    jmp .layer3_value_residual_summary_copy_loop
.layer3_value_residual_summary_copy_done:

    mov r10, [layer3_value_residual_in + VR_INPUT_SLOT * 8]
    mov r11, [layer3_value_residual_in + VR_GATE_PARAM_SLOT * 8]
    mov r12, [layer3_value_residual_in + VR_STREAM_WORKSPACE_SLOT * 8]
    mov r13, [layer3_value_residual_in + VR_V_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer3_value_residual_in + VR_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer3_value_residual_in + VR_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer3_value_residual_in + VR_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer3_value_residual_in + VR_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer3_value_residual_in + VR_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [layer3_value_residual_in + VR_STREAM_VALUES * 8]
    mov [kernel_args + 9 * 8], rax

    mov rdi, [cu_func_value_residual_f32]
    mov rsi, [layer3_value_residual_in + VR_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer3_value_residual_in + VR_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r13, [layer3_value_residual_in + VR_V_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r13]
    mov rdx, [layer3_value_residual_in + VR_STREAM_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.layer3_value_residual_checksum_loop:
    cmp rcx, [layer3_value_residual_in + VR_STREAM_VALUES * 8]
    jge .layer3_value_residual_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .layer3_value_residual_checksum_loop
.layer3_value_residual_checksum_done:
    mov qword [summary_buf + 504 * 8], 1
    mov [summary_buf + 505 * 8], rbx
    WRITE_OUTPUT layer3_v_residual_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov rax, [layer3_rotary_qk_in + ROTARY_LAYER_IDX * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_LAYER_IDX * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_TOKEN_ROWS * 8]
    jne fail
    cmp rax, [layer3_rotary_qk_in + ROTARY_POSITION_COUNT * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_HEAD_COUNT * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_HEAD_COUNT * 8]
    jne fail
    imul rax, [layer3_rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_GRID_BLOCKS * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_HEAD_DIM * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_HEAD_DIM * 8]
    jne fail
    cmp rax, [layer3_rotary_qk_in + ROTARY_THREAD_COUNT * 8]
    jne fail
    mov rbx, [layer3_rotary_qk_in + ROTARY_DIM * 8]
    shl rbx, 1
    cmp rax, rbx
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_Q_OUTPUT_ROW * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_Q_OUTPUT_ROW * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_Q_OUTPUT_SLOT * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_Q_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_K_OUTPUT_ROW * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_K_OUTPUT_ROW * 8]
    jne fail
    mov rax, [layer3_rotary_qk_in + ROTARY_K_OUTPUT_SLOT * 8]
    cmp rax, [layer3_attention_projection_in + ATTN_K_OUTPUT_SLOT * 8]
    jne fail
    cmp qword [layer3_rotary_qk_in + ROTARY_THETA_F32_BITS * 8], 0x47c35000
    jne fail
    cmp qword [layer3_rotary_qk_in + ROTARY_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail
    cmp qword [layer3_rotary_qk_in + ROTARY_SCALE_F32_BITS * 8], 0x3f99999a
    jne fail

    xor rcx, rcx
.layer3_rotary_summary_copy_loop:
    cmp rcx, ROTARY_QK_FIELDS
    jge .layer3_rotary_summary_copy_done
    mov rax, [layer3_rotary_qk_in + rcx * 8]
    mov [summary_buf + 506 * 8 + rcx * 8], rax
    inc rcx
    jmp .layer3_rotary_summary_copy_loop
.layer3_rotary_summary_copy_done:

    lea rdi, [d_rotary_cos]
    mov rsi, [layer3_rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    lea rdi, [d_rotary_sin]
    mov rsi, [layer3_rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [layer3_rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [layer3_rotary_qk_in + ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    RUN_ROTARY_QK layer3_rotary_qk_in, ROTARY_Q_OUTPUT_SLOT, layer3_q_rotary_output_file, 524, 525
    RUN_ROTARY_QK layer3_rotary_qk_in, ROTARY_K_OUTPUT_SLOT, layer3_k_rotary_output_file, 526, 527

    mov rdi, [d_rotary_sin]
    call cuda_mem_free
    mov qword [d_rotary_sin], 0
    mov rdi, [d_rotary_cos]
    call cuda_mem_free
    mov qword [d_rotary_cos], 0

    mov rax, [layer3_attention_score_in + SCORE_LAYER_IDX * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_LAYER_IDX * 8]
    jne fail
    cmp rax, [layer3_attention_score_in + SCORE_LAYER_PARAM_ROW * 8]
    jne fail
    mov r14, rax
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [layer3_attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_ATTENTION_WINDOW * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_TOKEN_ROWS * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_TOKEN_ROWS * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_HEAD_COUNT * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_HEAD_COUNT * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_HEAD_DIM * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_HEAD_DIM * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_Q_OUTPUT_SLOT * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_Q_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_K_OUTPUT_SLOT * 8]
    cmp rax, [layer3_rotary_qk_in + ROTARY_K_OUTPUT_SLOT * 8]
    jne fail
    mov rax, [layer3_attention_score_in + SCORE_PROBE_VALUES * 8]
    mov rbx, [layer3_attention_score_in + SCORE_HEAD_COUNT * 8]
    imul rbx, [layer3_attention_score_in + SCORE_TOKEN_ROWS * 8]
%ifdef D24_BATCHED_TRAINING
    imul rbx, D24_SEQ_LEN
%else
    imul rbx, [layer3_attention_score_in + SCORE_TOKEN_ROWS * 8]
%endif
    cmp rax, rbx
    jne fail
    shl rax, 2
    cmp rax, [layer3_attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    jne fail
    cmp qword [layer3_attention_score_in + SCORE_CAUSAL * 8], 1
    jne fail

    xor rcx, rcx
.layer3_score_summary_copy_loop:
    cmp rcx, ATTENTION_SCORE_FIELDS
    jge .layer3_score_summary_copy_done
    mov rax, [layer3_attention_score_in + rcx * 8]
    mov [summary_buf + 528 * 8 + rcx * 8], rax
    inc rcx
    jmp .layer3_score_summary_copy_loop
.layer3_score_summary_copy_done:

    lea rdi, [d_attention_scores]
    mov rsi, [layer3_attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov r12, [layer3_attention_score_in + SCORE_Q_OUTPUT_SLOT * 8]
    mov r13, [layer3_attention_score_in + SCORE_K_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r12]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r13]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_ATTENTION_WINDOW * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer3_attention_score_in + SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax

%ifdef D24_BLOCK_DIAG
    lea rax, [bdiag_subseq_len]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_attention_scores_f32_bdiag]
%else
    mov rdi, [cu_func_attention_scores]
%endif
    mov rsi, [layer3_attention_score_in + SCORE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer3_attention_score_in + SCORE_THREAD_COUNT * 8]
    mov r9, 1
    BATCH_SCALAR_ATTENTION_LAUNCH score
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [layer3_attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.layer3_score_checksum_loop:
    cmp rcx, [layer3_attention_score_in + SCORE_PROBE_VALUES * 8]
    jge .layer3_score_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .layer3_score_checksum_loop
.layer3_score_checksum_done:
    mov qword [summary_buf + 549 * 8], 1
    mov [summary_buf + 550 * 8], rbx
    WRITE_OUTPUT layer3_scores_output_file, probe_out, [layer3_attention_score_in + SCORE_PROBE_BYTE_COUNT * 8]
%endif

    call .layer3_value_stage

    RUN_ATTENTION_OUTPUT layer3_attention_output_in, layer3_attention_value_in, 583, 607, layer3_attention_output_projection_file, layer3_res1_output_file
    RUN_BLOCK_MLP layer3_block_mlp_in, layer3_attention_output_in, 611, 655, layer3_ln2_output_file, layer3_mlp_fc_output_file, layer3_mlp_activation_output_file, layer3_mlp_proj_output_file, layer3_res2_output_file

    mov rdi, [d_attention_scores]
    call cuda_mem_free
    mov qword [d_attention_scores], 0

    mov qword [summary_buf + 984 * 8], ALL_LAYER_FORWARD_PLAN_ROWS
    xor r12, r12
    xor r15, r15
.all_layer_plan_row_loop:
    cmp r12, ALL_LAYER_FORWARD_PLAN_ROWS
    jge .all_layer_plan_done
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [all_layer_forward_plan_in + r13 + FORWARD_PLAN_VERSION * 8], 1
    jne fail
    cmp r12, [all_layer_forward_plan_in + r13 + FORWARD_PLAN_ORDINAL * 8]
    jne fail
    cmp r12, [all_layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    jne fail
    mov rax, r12
    dec rax
    cmp rax, [all_layer_forward_plan_in + r13 + FORWARD_PLAN_SOURCE_LAYER_IDX * 8]
    jne fail

    mov rax, [all_layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    cmp rax, D24_SHORT_WINDOW
    je .all_layer_plan_short
    cmp rax, D24_SEQ_LEN
    jne fail
    inc qword [summary_buf + 986 * 8]
    jmp .all_layer_plan_window_done
.all_layer_plan_short:
    inc qword [summary_buf + 985 * 8]
.all_layer_plan_window_done:
    cmp qword [all_layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .all_layer_plan_value_done
    inc qword [summary_buf + 987 * 8]
.all_layer_plan_value_done:
    cmp qword [all_layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je .all_layer_plan_terminal
    inc qword [summary_buf + 988 * 8]
    mov rax, r12
    inc rax
    cmp rax, [all_layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LAYER_IDX * 8]
    jne fail
    jmp .all_layer_plan_successor_done
.all_layer_plan_terminal:
    inc qword [summary_buf + 989 * 8]
    cmp r12, ALL_LAYER_FORWARD_PLAN_ROWS - 1
    jne fail
.all_layer_plan_successor_done:
    xor rcx, rcx
.all_layer_plan_field_loop:
    cmp rcx, LAYER_FORWARD_PLAN_FIELDS
    jge .all_layer_plan_row_done
    mov rax, [all_layer_forward_plan_in + r13 + rcx * 8]
    xor r15, rax
    inc rcx
    jmp .all_layer_plan_field_loop
.all_layer_plan_row_done:
    inc r12
    jmp .all_layer_plan_row_loop
.all_layer_plan_done:
    mov [summary_buf + 990 * 8], r15

    mov qword [summary_buf + 991 * 8], FORWARD_RESIDENCY_ROWS
    xor r12, r12
    xor r15, r15
.frontier_plan_loop:
    cmp r12, FORWARD_RESIDENCY_ROWS
    jge .frontier_plan_done
    mov r13, r12
    imul r13, FORWARD_RESIDENCY_ROW_BYTES
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_VERSION * 8], 1
    jne fail
    cmp r12, [forward_residency_plan_in + r13 + FRONTIER_ORDINAL * 8]
    jne fail
    cmp r12, [forward_residency_plan_in + r13 + FRONTIER_LAYER_IDX * 8]
    jne fail
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_Q_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_K_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_K_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_V_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_V_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_OUTPUT_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_PROJ_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_MLP_FC_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_MLP_FC_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_MLP_PROJ_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_MLP_PROJ_PARAM_SLOT * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_VE_GATE_LOGICAL_SLOT * 8]
    cmp rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8]
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_Q_PHYSICAL_ID * 8], 0
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_K_PHYSICAL_ID * 8], 1
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_V_PHYSICAL_ID * 8], 2
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_OUTPUT_PHYSICAL_ID * 8], 3
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_MLP_FC_PHYSICAL_ID * 8], 4
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_MLP_PROJ_PHYSICAL_ID * 8], 5
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_VE_GATE_PHYSICAL_ID * 8], 6
    jne fail
    cmp qword [forward_residency_plan_in + r13 + FRONTIER_X0_HIDDEN_PHYSICAL_ID * 8], 0
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_PARAMETER_CAPACITY_BYTES * 8]
    cmp r12, 0
    jne .frontier_capacity_check
    mov [summary_buf + 992 * 8], rax
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_HIDDEN_CAPACITY_BYTES * 8]
    mov [summary_buf + 993 * 8], rax
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_CAPACITY_BYTES * 8]
    mov [summary_buf + 994 * 8], rax
    jmp .frontier_capacity_done
.frontier_capacity_check:
    cmp rax, [summary_buf + 992 * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_HIDDEN_CAPACITY_BYTES * 8]
    cmp rax, [summary_buf + 993 * 8]
    jne fail
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_CAPACITY_BYTES * 8]
    cmp rax, [summary_buf + 994 * 8]
    jne fail
.frontier_capacity_done:
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_ACTIVE_PARAMETER_BYTES * 8]
    cmp rax, [summary_buf + 995 * 8]
    jle .frontier_active_done
    mov [summary_buf + 995 * 8], rax
.frontier_active_done:
    cmp qword [all_layer_forward_plan_in + r14 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .frontier_value_done
    inc qword [summary_buf + 996 * 8]
.frontier_value_done:
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_SUCCESSOR_HIDDEN_PHYSICAL_ID * 8]
    cmp rax, -1
    je .frontier_alias_done
    inc qword [summary_buf + 997 * 8]
.frontier_alias_done:
    xor rcx, rcx
.frontier_field_loop:
    cmp rcx, FORWARD_RESIDENCY_FIELDS
    jge .frontier_row_done
    mov rax, [forward_residency_plan_in + r13 + rcx * 8]
    xor r15, rax
    inc rcx
    jmp .frontier_field_loop
.frontier_row_done:
    inc r12
    jmp .frontier_plan_loop
.frontier_plan_done:
    mov [summary_buf + 998 * 8], r15

    xor rcx, rcx
.load_probe_dispatch_plan:
    cmp rcx, LAYER_FORWARD_PLAN_ROWS * LAYER_FORWARD_PLAN_FIELDS
    jge .load_probe_dispatch_done
    mov rax, [layer_forward_probe_plan_in + rcx * 8]
    mov [layer_forward_plan_in + rcx * 8], rax
    inc rcx
    jmp .load_probe_dispatch_plan
.load_probe_dispatch_done:

    lea rdi, [d_attention_scores]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    lea rdi, [d_attention_probs]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    lea rdi, [d_rotary_cos]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    lea rdi, [d_rotary_sin]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod

    xor rcx, rcx
.forward_plan_summary_copy_loop:
    cmp rcx, LAYER_FORWARD_PLAN_ROWS * LAYER_FORWARD_PLAN_FIELDS
    jge .forward_plan_summary_copy_done
    mov rax, [layer_forward_plan_in + rcx * 8]
    mov [summary_buf + 665 * 8 + rcx * 8], rax
    inc rcx
    jmp .forward_plan_summary_copy_loop
.forward_plan_summary_copy_done:
    mov qword [summary_buf + 927 * 8], LAYER_FORWARD_PLAN_ROWS
    mov qword [summary_buf + 928 * 8], LAYER_FORWARD_PLAN_FIELDS
    mov qword [summary_buf + 929 * 8], 2
    mov qword [summary_buf + 930 * 8], 3

    xor r12, r12
.forward_layer_loop:
    cmp r12, LAYER_FORWARD_PLAN_ROWS
    jge .forward_layer_loop_done
    mov [forward_loop_index], r12
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VERSION * 8], 1
    jne fail
    cmp r12, [layer_forward_plan_in + r13 + FORWARD_PLAN_ORDINAL * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOURCE_LAYER_IDX * 8]
    inc rax
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    jne fail

    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    imul r14, LAYER_PARAM_INDEX_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_ATTENTION_WINDOW * 8]
    jne fail
    cmp rax, D24_SEQ_LEN
    je .forward_layer_long_window
    cmp rax, D24_SHORT_WINDOW
    jne fail
    inc qword [summary_buf + 931 * 8]
    jmp .forward_layer_window_done
.forward_layer_long_window:
    inc qword [summary_buf + 932 * 8]
.forward_layer_window_done:

    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_HAS_VALUE_EMBED * 8]
    jne fail
    test rax, rax
    jnz .forward_layer_value_enabled
    inc qword [summary_buf + 933 * 8]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_TOPOLOGY_ROW * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_EMBED_TOPOLOGY_ROW * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_EMBED_PARAM_SLOT * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_ROW * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8], 0
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GRID_BLOCKS * 8], 0
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_STAGE_MASK * 8], 0xfb
    jne fail
    jmp .forward_layer_value_done
.forward_layer_value_enabled:
    inc qword [summary_buf + 934 * 8]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VE_GATE_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VE_GATE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_EMBED_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VALUE_EMBED_TOPOLOGY_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_EMBED_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_VALUE_EMBED_SLOT * 8]
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_STAGE_MASK * 8], 0xff
    jne fail
.forward_layer_value_done:

    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_Q_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_K_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_V_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_PROJ_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_FC_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_TOPOLOGY_ROW * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_ROW * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_PARAM_SLOT * 8]
    cmp rax, [layer_param_index_in + r14 + LAYER_MLP_PROJ_SLOT * 8]
    jne fail

    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_SAVED_HIDDEN_ROW * 8]
    imul r15, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    mov rax, [activation_workspace_plan_in + r15 + ACT_BUFFER_KIND_ID * 8]
    cmp rax, ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rax, [activation_workspace_plan_in + r15 + ACT_LAYER_IDX * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    jne fail
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    cmp r10, [activation_workspace_plan_in + r15 + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_LN1_KIND
    jne fail
    cmp r11, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_RES2_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_DIM * 8]
    shl rax, 1
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_POSITION_COUNT * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    jne fail
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_DIM * 8]
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8], 0x3f99999a
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_WORKSPACE_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], 11
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_WORKSPACE_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
%ifdef D24_BATCHED_TRAINING
    imul rax, D24_SEQ_LEN
%else
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
%endif
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_THREAD_COUNT * 8]
    dec rbx
    add rax, rbx
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_THREAD_COUNT * 8]
    xor rdx, rdx
    div rbx
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_GRID_BLOCKS * 8]
    jne fail
    mov eax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_MASKED_F32_BITS * 8]
    cmp eax, 0xff800000
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_CAUSAL * 8], 1
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_WORKSPACE_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_PROBS_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_WORKSPACE_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_ATTN_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_ROWS * 8]
    jne fail
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_GRID_BLOCKS * 8]
    jne fail
%ifdef D24_BATCHED_TRAINING
    mov rax, D24_SEQ_LEN
%else
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
%endif
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_ATTN_PROJ_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_RES1_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, rax
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_WEIGHT_BYTE_COUNT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_MATMUL_THREAD_X * 8]
    dec rbx
    add rax, rbx
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_MATMUL_THREAD_X * 8]
    xor rdx, rdx
    div rbx
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_MATMUL_GRID_X * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    dec rbx
    add rax, rbx
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    xor rdx, rdx
    div rbx
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_LN2_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_FC_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_MLP_ACT_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_MLP_OUT_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_VALUES * 8]
    jne fail
    shl rax, 2
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_BYTE_COUNT * 8]
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je .forward_successor_terminal
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    inc rax
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LAYER_IDX * 8]
    jne fail
    cmp rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_SAVED_HIDDEN_KIND
    jne fail
    cmp qword [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8], 0
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_SAVED_HIDDEN_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LAYER_IDX * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_LAYER_IDX * 8]
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], ACT_LN1_KIND
    jne fail
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_SLOT * 8]
    cmp rbx, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_NORM_EPSILON_F32_BITS * 8], 0x3c000000
    jne fail
    jmp .forward_successor_done
.forward_successor_terminal:
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LAYER_IDX * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT * 8], -1
    jne fail
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT * 8], -1
    jne fail
.forward_successor_done:

    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r11]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
.forward_layer_checksum_loop:
    cmp rcx, rax
    jge .forward_layer_checksum_done
    mov edx, [probe_out + rcx * 4]
    xor ebx, edx
    inc rcx
    jmp .forward_layer_checksum_loop
.forward_layer_checksum_done:
    mov [summary_buf + 936 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 935 * 8]
%endif

    RUN_FORWARD_PROJECTION FORWARD_PLAN_Q_PARAM_SLOT, FORWARD_PLAN_Q_OUTPUT_ROW, FORWARD_PLAN_Q_OUTPUT_SLOT, ACT_Q_KIND, attention_q_weight_seed_in, 0, attention_q_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_K_PARAM_SLOT, FORWARD_PLAN_K_OUTPUT_ROW, FORWARD_PLAN_K_OUTPUT_SLOT, ACT_K_KIND, attention_k_weight_seed_in, 1, attention_k_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_V_PARAM_SLOT, FORWARD_PLAN_V_OUTPUT_ROW, FORWARD_PLAN_V_OUTPUT_SLOT, ACT_V_KIND, attention_v_weight_seed_in, 2, attention_v_output_file

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .forward_value_residual_skip

    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_ROW * 8]
    imul rax, ACTIVATION_WORKSPACE_PLAN_ROW_BYTES
    cmp qword [activation_workspace_plan_in + rax + ACT_BUFFER_KIND_ID * 8], 5
    jne fail
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    cmp r10, [activation_workspace_plan_in + rax + ACT_WORKSPACE_SLOT * 8]
    jne fail

    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8]
    mov rdi, [d_ptrs + r11]
    lea rsi, [layer3_value_gate_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    shl rdx, 2
    call cuda_memcpy_htod

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    shl rdx, 2
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 9 * 8], rax

    mov rdi, [cu_func_value_residual_f32]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [forward_value_count]
    shl rdx, 2
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.forward_value_checksum_loop:
    cmp rcx, [forward_value_count]
    jge .forward_value_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .forward_value_checksum_loop
.forward_value_checksum_done:
    mov r12, [forward_loop_index]
    mov [summary_buf + 947 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 945 * 8]
%endif
    jmp .forward_value_residual_done

.forward_value_residual_skip:
    mov rax, r12
    imul rax, 3
    mov rbx, [summary_buf + 941 * 8 + rax * 8]
    mov [summary_buf + 947 * 8 + r12 * 8], rbx
    inc qword [summary_buf + 946 * 8]
.forward_value_residual_done:
    RUN_FORWARD_ROTARY FORWARD_PLAN_Q_OUTPUT_SLOT, 0, attention_q_rotary_output_file
    RUN_FORWARD_ROTARY FORWARD_PLAN_K_OUTPUT_SLOT, 1, attention_k_rotary_output_file
    RUN_FORWARD_SCORE attention_scores_output_file
    RUN_FORWARD_ATTENTION_VALUE attention_probs_output_file, attention_value_output_file
    RUN_FORWARD_ATTENTION_OUTPUT
    RUN_FORWARD_MLP
    RUN_FORWARD_TRANSITION

    mov r12, [forward_loop_index]
    inc r12
    jmp .forward_layer_loop
.forward_layer_loop_done:

    mov rdi, [d_rotary_sin]
    call cuda_mem_free
    mov qword [d_rotary_sin], 0
    mov rdi, [d_rotary_cos]
    call cuda_mem_free
    mov qword [d_rotary_cos], 0
    mov rdi, [d_attention_scores]
    call cuda_mem_free
    mov qword [d_attention_scores], 0
    mov rdi, [d_attention_probs]
    call cuda_mem_free
    mov qword [d_attention_probs], 0

    mov r12, [summary_buf + 8 * 8]
.real_free_loop:
    test r12, r12
    jz .real_free_done
    dec r12
    mov r14, [real_slots + r12 * 8]
    mov rdi, [d_ptrs + r14]
    call cuda_mem_free
    mov qword [d_ptrs + r14], 0
    jmp .real_free_loop
.real_free_done:

    xor rcx, rcx
.load_all_layer_dispatch_plan:
    cmp rcx, ALL_LAYER_FORWARD_PLAN_ROWS * LAYER_FORWARD_PLAN_FIELDS
    jge .load_all_layer_dispatch_done
    mov rax, [all_layer_forward_plan_in + rcx * 8]
    mov [layer_forward_plan_in + rcx * 8], rax
    inc rcx
    jmp .load_all_layer_dispatch_plan
.load_all_layer_dispatch_done:
    mov qword [forward_projection_frontier_mode], 1
    mov rdi, [frontier_source_path_ptr]
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [frontier_stream_fd], rax
    xor rdi, rdi
    mov rsi, FRONTIER_STREAM_MAX_BYTES
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    mov [frontier_stream_host], rax

%ifdef FUSE_KLOOP
    ; ---- K-step loop: build the resident frontier source (checkpoint layout) ----
    ; alloc + zero (hole regions read 0), then place each stream row's original
    ; source slice at its checkpoint offset (the promote's pass-1 stream-copy, done
    ; per-row through the existing host staging buffer). The forward then stages
    ; matrices from here via dtod, and the promote overlays updated params here.
    lea rdi, [d_frontier_source]
    mov rsi, FUSE_KLOOP_SOURCE_BYTES
    call cuda_mem_alloc
    cmp qword [d_frontier_source], 0
    je fail
    mov rdi, [d_frontier_source]
    xor rsi, rsi
    mov rdx, FUSE_KLOOP_SOURCE_BYTES
    call cuda_mem_set_d8
    mov qword [kloop_step], 1           ; outer training step counter (1..K)
    mov qword [kloop_init_row], 0
.kloop_source_init:
    mov rax, [kloop_init_row]
    cmp rax, FRONTIER_PARAMETER_STREAM_ROWS
    jge .kloop_source_init_done
    imul rax, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp qword [training_muon_ptr], 0
    jne .kloop_source_restored
    mov rdi, [frontier_stream_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rcx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_SOURCE_BYTE_OFFSET * 8]
    call sys_pread
    jmp .kloop_source_read_done
.kloop_source_restored:
    mov rsi, [training_muon_ptr]
    add rsi, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdi, [frontier_stream_host]
    mov rcx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rax, rcx
    rep movsb
.kloop_source_read_done:
    mov r10, [kloop_init_row]
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
    mov rdi, [d_frontier_source]
    add rdi, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    inc qword [kloop_init_row]
    jmp .kloop_source_init
.kloop_source_init_done:
%ifdef FUSE_RACE
%ifndef FUSE_KLOOP_DUMP
    mov qword [kloop_resident_seed_mode], 1
%endif
%endif
    ; Preserve the selected WTE image, including a carried inference checkpoint.
    ; Its initial default aliases the LM head, but trained untied images differ.
    cld
    mov rsi, [wte_active_seed_ptr]
    mov rdi, [kloop_wte_seed_ptr]
    mov rcx, (LM_HEAD_WEIGHT_VALUES * 4) / 8
    rep movsq
    mov rax, [kloop_wte_seed_ptr]
    mov [wte_active_seed_ptr], rax
%endif

    lea rdi, [d_rotary_cos]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_rotary_cos], 0
    je fail
    lea rdi, [d_rotary_sin]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_rotary_sin], 0
    je fail
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rax, [layer_forward_plan_in + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    shl rax, 1
    mov [summary_buf + 1021 * 8], rax
    lea rdi, [d_attention_scores]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_attention_scores], 0
    je fail
    mov rax, [layer_forward_plan_in + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1026 * 8], rax
    lea rdi, [d_attention_probs]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_attention_probs], 0
    je fail
%ifdef FUSE_RACE_ACTIVATION_CACHE
    mov rax, [d_attention_probs]
    mov [d_attention_probs_owned], rax
%endif
    mov rax, [layer_forward_plan_in + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1033 * 8], rax
%ifndef FUSE_RACE
    lea rdi, [d_kv_k_cache]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_kv_k_cache], 0
    je fail
    lea rdi, [d_kv_v_cache]
    mov rsi, [layer_forward_plan_in + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_mem_alloc
    cmp qword [d_kv_v_cache], 0
    je fail
    lea rdi, [d_kv_q_token]
    mov rsi, D24_HIDDEN_DIM * 4
    call cuda_mem_alloc
    cmp qword [d_kv_q_token], 0
    je fail
    lea rdi, [d_kv_decode_out]
    mov rsi, D24_HIDDEN_DIM * 4
    call cuda_mem_alloc
    cmp qword [d_kv_decode_out], 0
    je fail
%endif
    lea rdi, [d_transition_resid]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_transition_resid], 0
    je fail
    lea rdi, [d_transition_x0]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_transition_x0], 0
    je fail
    mov qword [summary_buf + 1069 * 8], D24_LAYER_SCALAR_BYTES * 2

    ALLOC_FRONTIER_BUFFER 0, FRONTIER_MODEL_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 1, FRONTIER_MODEL_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 2, FRONTIER_MODEL_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 3, FRONTIER_MODEL_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 4, FRONTIER_MLP_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 5, FRONTIER_MLP_MATRIX_BYTES
    ALLOC_FRONTIER_BUFFER 6, FRONTIER_VE_GATE_BYTES
    ALLOC_FRONTIER_BUFFER 7, FRONTIER_HIDDEN_BUFFER_BYTES
    ALLOC_FRONTIER_BUFFER 8, FRONTIER_HIDDEN_BUFFER_BYTES
    ALLOC_FRONTIER_BUFFER 9, FRONTIER_HIDDEN_BUFFER_BYTES
%ifdef FUSE_RACE
    cld
    lea rsi, [frontier_ptrs]
    lea rdi, [frontier_owned_ptrs]
    mov rcx, 10
    rep movsq
    ; dedicated recompute/forward activation buffers must exist before the
    ; first forward binds them (BW_ACTn)
    ALLOC_ONCE_DEVICE_PTR d_race_act0, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_race_act1, MLP_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_race_act2, MLP_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_race_act3, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_race_act4, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_race_act5, RMS_PROBE_BYTES
%ifdef FUSE_RACE_HIDDEN_CACHE
    cmp byte [gen_active], 0
    jne .hidden_cache_allocation_ready
    ; Cache allocations are optional: memory pressure keeps the original
    ; prefix replay and per-layer reconstruction paths available.
%if (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES) > (64 * 1024 * 1024)
    ; Keep 4 GiB free before admitting a newly eligible hidden cache.
    ; Existing <=64 MiB allocations retain their original policy.
    lea rdi, [hidden_cache_free_bytes]
    lea rsi, [hidden_cache_total_bytes]
    call cuda_mem_get_info
    mov rax, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES + 4 * 1024 * 1024 * 1024)
    cmp [hidden_cache_free_bytes], rax
    jb .hidden_cache_allocation_ready
%endif
    lea rdi, [d_forward_hidden_cache]
    mov rsi, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES)
    call cuda_mem_alloc_optional
    cmp qword [d_forward_hidden_cache], 0
    je .hidden_cache_allocation_ready
%ifdef FUSE_RACE_ACTIVATION_CACHE
%if (FORWARD_RESIDENCY_ROWS * ACTIVATION_CACHE_LAYER_BYTES) > (1024 * 1024 * 1024)
    ; Leave 4 GiB free for later mandatory backward/optimizer allocations.
    ; Existing <=1 GiB cache allocations retain their original policy.
    lea rdi, [activation_cache_free_bytes]
    lea rsi, [activation_cache_total_bytes]
    call cuda_mem_get_info
    mov rax, (FORWARD_RESIDENCY_ROWS * ACTIVATION_CACHE_LAYER_BYTES + 4 * 1024 * 1024 * 1024)
    cmp [activation_cache_free_bytes], rax
    jb .hidden_cache_allocation_ready
%endif
    lea rdi, [d_forward_activation_cache]
    mov rsi, (FORWARD_RESIDENCY_ROWS * ACTIVATION_CACHE_LAYER_BYTES)
    call cuda_mem_alloc_optional
%endif
.hidden_cache_allocation_ready:
%endif
%endif
    lea rdi, [d_frontier_norm]
    mov rsi, [forward_residency_plan_in + FRONTIER_HIDDEN_BUFFER_BYTES * 8]
    call cuda_mem_alloc
    cmp qword [d_frontier_norm], 0
    je fail
    mov rax, [forward_residency_plan_in + FRONTIER_HIDDEN_BUFFER_BYTES * 8]
    mov [summary_buf + 1007 * 8], rax
    lea rdi, [d_frontier_probe_src]
    mov rsi, 16
    call cuda_mem_alloc
    cmp qword [d_frontier_probe_src], 0
    je fail
    lea rdi, [d_frontier_probe_dst]
    mov rsi, 16
    call cuda_mem_alloc
    cmp qword [d_frontier_probe_dst], 0
    je fail

.generation_frontier_reentry:
%ifdef FUSE_RACE_FORWARD_GRAPH
    mov qword [frontier_forward_graph_active], 0
    cmp byte [gen_active], 0
    jne .frontier_graph_walk
    cmp byte [val_active], 0
    jne .frontier_graph_walk
    cmp qword [d_replay_embedding_seed], 0
    je .frontier_graph_walk
    mov qword [frontier_forward_graph_active], 1
    cmp qword [frontier_forward_graph], 0
    jne .frontier_graph_begin
    ; A failed optional capture must repeat device work but count the host
    ; traversal only once. Snapshot counters before the first capture attempt.
    cld
    lea rsi, [summary_buf]
    lea rdi, [frontier_graph_summary_backup]
    mov ecx, SUMMARY_VALUES
    rep movsq
.frontier_graph_begin:
    lea rdi, [frontier_forward_graph]
    call cuda_graph_walk_begin
.frontier_graph_walk:
%endif
    ; reset the frontier row counter and the parameter stream cursor so the
    ; replayed pass re-seeds from the fresh embedding and re-streams the full
    ; parameter table (both are always zero on first entry)
    mov qword [summary_buf + 1001 * 8], 0
    mov qword [frontier_stream_index], 0
    xor r12, r12
.frontier_rebind_loop:
    cmp r12, FORWARD_RESIDENCY_ROWS
    jge .frontier_rebind_done
    mov r13, r12
    imul r13, FORWARD_RESIDENCY_ROW_BYTES
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES

    mov rax, [forward_residency_plan_in + r13 + FRONTIER_Q_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 0 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_K_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 1 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_V_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 2 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_OUTPUT_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 3 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_MLP_FC_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 4 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_MLP_PROJ_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 5 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_VE_GATE_LOGICAL_SLOT * 8]
    cmp rax, -1
    je .frontier_gate_bound
    mov rbx, [frontier_ptrs + 6 * 8]
    mov [d_ptrs + rax], rbx
.frontier_gate_bound:
    mov [forward_loop_index], r12
    STREAM_FRONTIER_PARAMETER 0
    STREAM_FRONTIER_PARAMETER 1
    STREAM_FRONTIER_PARAMETER 2
    mov r12, [forward_loop_index]
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r14 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .frontier_initial_stream_done
    STREAM_FRONTIER_PARAMETER 6
.frontier_initial_stream_done:

    mov rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    mov rbx, [forward_residency_plan_in + r13 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    mov rbx, [frontier_ptrs + rbx * 8]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail
    inc qword [summary_buf + 1004 * 8]

    mov r12, [summary_buf + 1001 * 8]
    test r12, r12
    jne .frontier_chained_input_ready
    mov rdi, rbx
%if D24_FRONTIER_SEED_FROM_MICROBATCH
    mov rdx, RMS_PROBE_BYTES
    COPY_MICROBATCH_SEED_TO_RDI
%else
    mov rdx, [forward_residency_plan_in + r13 + FRONTIER_HIDDEN_BUFFER_BYTES * 8]
    COPY_INTERLAYER_X0_SEED_TO_RDI
%endif
    mov r12, [summary_buf + 1001 * 8]
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    lea rax, [d_ptrs + rax]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_frontier_norm]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r14 + FORWARD_PLAN_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r14 + FORWARD_PLAN_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_frontier_norm]
    mov rdx, [summary_buf + 1007 * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
    mov r12, [summary_buf + 1001 * 8]
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_ROW_STRIDE * 8]
.frontier_norm_checksum_loop:
    cmp rcx, rax
    jge .frontier_norm_checksum_done
    mov edx, [probe_out + rcx * 4]
    xor ebx, edx
    inc rcx
    jmp .frontier_norm_checksum_loop
.frontier_norm_checksum_done:
    mov [summary_buf + 1009 * 8], rbx
    inc qword [summary_buf + 1008 * 8]
    inc qword [summary_buf + 1010 * 8]
    WRITE_OUTPUT frontier_norm_output_file, probe_out, RMS_PROBE_BYTES
%endif
.frontier_chained_input_ready:
%ifdef FUSE_RACE_HIDDEN_CACHE
    ; Capture before the ping-pong frontier overwrites this layer's input.
    ; Every training pass refreshes all slots, including accumulation replays.
    cmp qword [d_forward_hidden_cache], 0
    je .hidden_cache_snapshot_ready
    cmp byte [val_active], 0
    jne .hidden_cache_snapshot_ready
    mov r12, [summary_buf + 1001 * 8]
    mov rax, r12
    imul rax, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + rax + FORWARD_PLAN_SAVED_HIDDEN_SLOT * 8]
    mov rsi, [d_ptrs + rax]
    mov rdi, r12
    imul rdi, RMS_PROBE_BYTES
    add rdi, [d_forward_hidden_cache]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtod
.hidden_cache_snapshot_ready:
%endif
    mov r12, [summary_buf + 1001 * 8]
    mov [forward_loop_index], r12
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_LN1_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT4]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r14 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT5]
    mov [d_ptrs + rax], rbx
%ifdef FUSE_RACE_ACTIVATION_CACHE
    mov qword [forward_activation_snapshot_active], 1
%endif
%ifdef FUSE_RACE_QKV_CACHE
    mov r13, r14
    BIND_FORWARD_CACHE_VIEW FORWARD_PLAN_Q_OUTPUT_SLOT, (ACTIVATION_CACHE_BASE_LAYER_BYTES + 2 * RMS_PROBE_BYTES + ACTIVATION_CACHE_QKV_LN1_BYTES)
    BIND_FORWARD_CACHE_VIEW FORWARD_PLAN_K_OUTPUT_SLOT, (ACTIVATION_CACHE_BASE_LAYER_BYTES + 3 * RMS_PROBE_BYTES + ACTIVATION_CACHE_QKV_LN1_BYTES)
    BIND_FORWARD_CACHE_VIEW FORWARD_PLAN_V_OUTPUT_SLOT, (ACTIVATION_CACHE_BASE_LAYER_BYTES + RMS_PROBE_BYTES + ACTIVATION_CACHE_QKV_LN1_BYTES)
%endif
    RUN_FORWARD_PROJECTION FORWARD_PLAN_Q_PARAM_SLOT, FORWARD_PLAN_Q_OUTPUT_ROW, FORWARD_PLAN_Q_OUTPUT_SLOT, ACT_Q_KIND, attention_q_weight_seed_in, 0, frontier_q_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_K_PARAM_SLOT, FORWARD_PLAN_K_OUTPUT_ROW, FORWARD_PLAN_K_OUTPUT_SLOT, ACT_K_KIND, attention_k_weight_seed_in, 1, frontier_k_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_V_PARAM_SLOT, FORWARD_PLAN_V_OUTPUT_ROW, FORWARD_PLAN_V_OUTPUT_SLOT, ACT_V_KIND, attention_v_weight_seed_in, 2, frontier_v_output_file
%ifdef FUSE_RACE_QKV_CACHE
%ifndef FUSE_RACE_QKV_RECOMPUTE_LN1
    ; Q/K/V are produced in their cache slices; LN1 keeps its original copy.
    COPY_CACHED_ACTIVATION_SLICES 0, 1, d_frontier_norm, (ACTIVATION_CACHE_BASE_LAYER_BYTES + RMS_PROBE_BYTES), BW_ACT4, 0, BW_ACT4, 0
%endif
%endif
    RUN_FORWARD_ROTARY FORWARD_PLAN_Q_OUTPUT_SLOT, 0, frontier_q_rotary_output_file
    RUN_FORWARD_ROTARY FORWARD_PLAN_K_OUTPUT_SLOT, 1, frontier_k_rotary_output_file
    RUN_FORWARD_SCORE frontier_scores_output_file
    RUN_FORWARD_KV_PRESERVE_Q

    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .frontier_value_residual_skip
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov rdi, [d_ptrs + r10]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    shl rdx, 2
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    mov r11, [layer_forward_plan_in + r13 + FORWARD_PLAN_VE_GATE_PARAM_SLOT * 8]
    mov r14, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    lea rax, [d_ptrs + r10]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_ptrs + r11]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_ptrs + r14]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_ptrs + r15]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_value_residual_f32]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    inc qword [summary_buf + 1028 * 8]
    jmp .frontier_value_residual_check
.frontier_value_residual_skip:
    inc qword [summary_buf + 1029 * 8]
.frontier_value_residual_check:
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r15, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r15]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
.frontier_value_residual_checksum_loop:
    cmp rcx, rax
    jge .frontier_value_residual_checksum_done
    mov edx, [probe_out + rcx * 4]
    xor ebx, edx
    inc rcx
    jmp .frontier_value_residual_checksum_loop
.frontier_value_residual_checksum_done:
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    jne .frontier_value_residual_enabled
    mov [summary_buf + 1030 * 8], rbx
    WRITE_OUTPUT frontier_v_disabled_output_file, probe_out, RMS_PROBE_BYTES
%endif
    jmp .frontier_value_residual_matched
.frontier_value_residual_enabled:
    mov [summary_buf + 1031 * 8], rbx
    WRITE_OUTPUT frontier_v_enabled_output_file, probe_out, RMS_PROBE_BYTES
.frontier_value_residual_matched:
    inc qword [summary_buf + 1032 * 8]
    cmp r12, FORWARD_RESIDENCY_ROWS - 1
    jne .frontier_value_residual_output_done
    WRITE_OUTPUT frontier_v_residual_output_file, probe_out, RMS_PROBE_BYTES
.frontier_value_residual_output_done:
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT4]
    mov [d_ptrs + rax], rbx
%ifdef FUSE_RACE_ATTENTION_CACHE
    BIND_FORWARD_CACHE_VIEW FORWARD_PLAN_ATTN_OUTPUT_SLOT, ACTIVATION_CACHE_BASE_LAYER_BYTES
%endif
    RUN_FORWARD_KV_CACHE_DECODE frontier_kv_decode_attention_output_file
%ifdef FUSE_RACE_ACTIVATION_CACHE
    ; Training produces probabilities directly in the layer cache. Generation,
    ; validation, and denied optional allocation use the original workspace.
    mov rax, [d_attention_probs_owned]
    mov [d_attention_probs], rax
    cmp qword [d_forward_activation_cache], 0
    je .forward_probs_cache_bound
    cmp byte [gen_active], 0
    jne .forward_probs_cache_bound
    cmp byte [val_active], 0
    jne .forward_probs_cache_bound
    mov rax, [forward_loop_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, (10 * RMS_PROBE_BYTES)
    mov [d_attention_probs], rax
.forward_probs_cache_bound:
%endif
    RUN_FORWARD_ATTENTION_VALUE frontier_probs_output_file, frontier_attention_value_output_file
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    mov rbx, [BW_ACT5]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    mov rbx, [BW_ACT0]
    mov [d_ptrs + rax], rbx
    ; The fused residual/normalization launch writes LN2 immediately.
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
    STREAM_FRONTIER_PARAMETER 3
    RUN_FORWARD_ATTENTION_OUTPUT
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT1]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    mov rbx, [BW_ACT2]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
    mov rbx, [BW_ACT1]
    mov [d_ptrs + rax], rbx
    STREAM_FRONTIER_PARAMETER 4
    STREAM_FRONTIER_PARAMETER 5
    RUN_FORWARD_MLP
%ifdef FUSE_RACE_ACTIVATION_CACHE
    mov qword [forward_activation_snapshot_active], 0
%endif
    mov r12, [forward_loop_index]
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je .frontier_transition_bound
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT * 8]
    mov rbx, [d_transition_resid]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT * 8]
    mov rbx, [d_transition_x0]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT * 8]
    mov rbx, [frontier_ptrs + 7 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, r12
    imul rax, FORWARD_RESIDENCY_ROW_BYTES
    mov rbx, [forward_residency_plan_in + rax + FRONTIER_SUCCESSOR_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    mov rbx, [frontier_ptrs + rbx * 8]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
.frontier_transition_bound:
    RUN_FORWARD_TRANSITION

    mov r12, [summary_buf + 1001 * 8]
    mov r13, r12
    imul r13, FORWARD_RESIDENCY_ROW_BYTES
    mov r14, r12
    imul r14, LAYER_FORWARD_PLAN_ROW_BYTES
    mov rax, [forward_residency_plan_in + r13 + FRONTIER_SUCCESSOR_HIDDEN_PHYSICAL_ID * 8]
    cmp rax, -1
    je .frontier_successor_bound
    mov rbx, rax
    add rbx, 7
    mov rbx, [frontier_ptrs + rbx * 8]
    mov rax, [all_layer_forward_plan_in + r14 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail
    inc qword [summary_buf + 1006 * 8]
.frontier_successor_bound:

%ifdef FUSE_RACE
    inc qword [summary_buf + 1002 * 8]
    inc qword [summary_buf + 1001 * 8]
    mov r12, [summary_buf + 1001 * 8]
    jmp .frontier_rebind_loop
%endif
    mov rdi, [d_frontier_probe_src]
    lea rsi, [probe_in]
    mov rdx, 16
    call cuda_memcpy_htod

    lea rax, [d_frontier_probe_src]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_frontier_probe_dst]
    mov [kernel_args + 1 * 8], rax
    push 4
    mov rax, rsp
    mov [kernel_args + 2 * 8], rax
    mov rdi, [cu_func]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 32
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    add rsp, 8
    call cuda_ctx_synchronize

    lea rdi, [probe_out]
    mov rsi, [d_frontier_probe_dst]
    mov rdx, 16
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_probe_check_loop:
    cmp rcx, 4
    jge .frontier_probe_check_done
    mov eax, [probe_out + rcx * 4]
    cmp eax, [probe_in + rcx * 4]
    jne fail
    xor ebx, eax
    inc rcx
    jmp .frontier_probe_check_loop
.frontier_probe_check_done:
    add [summary_buf + 1003 * 8], rbx
    inc qword [summary_buf + 1002 * 8]
    inc qword [summary_buf + 1001 * 8]
    mov r12, [summary_buf + 1001 * 8]
    jmp .frontier_rebind_loop
.frontier_rebind_done:
%ifdef FUSE_RACE_FORWARD_GRAPH
    cmp qword [frontier_forward_graph_active], 0
    je .frontier_graph_done
    call cuda_graph_walk_end
    test eax, eax
    jz .frontier_graph_done
    cld
    lea rsi, [frontier_graph_summary_backup]
    lea rdi, [summary_buf]
    mov ecx, SUMMARY_VALUES
    rep movsq
    jmp .frontier_graph_walk
.frontier_graph_done:
%endif
    cmp qword [d_lm_head_weight], 0
    jne .lm_head_targets_refresh    ; buffers persist; targets are per-window
    lea rdi, [d_lm_head_weight]
    mov rsi, LM_HEAD_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_weight], 0
    je fail
    mov rdi, [d_lm_head_weight]
%ifdef FUSE_KLOOP
    cmp qword [kloop_resident_seed_mode], 0
    je .lm_head_host_seed
    mov rsi, [adamw_kloop_d_lm_head]
    test rsi, rsi
    jz .lm_head_host_seed
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call cuda_memcpy_dtod
    jmp .lm_head_seed_uploaded
.lm_head_host_seed:
%endif
    mov rsi, [lm_head_active_seed_ptr]
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call cuda_memcpy_htod
.lm_head_seed_uploaded:
%if D24_FORWARD_BF16
    ; tensor-core forward LM head: keep a bf16 copy of the weights (rounded
    ; once) plus a bf16 activation scratch; the mma matmul reads both
    lea rdi, [d_lm_head_weight_bf16]
    mov rsi, LM_HEAD_WEIGHT_BYTES / 2
    call cuda_mem_alloc
    cmp qword [d_lm_head_weight_bf16], 0
    je fail
    lea rdi, [d_lm_head_res2_bf16]
    mov rsi, RMS_PROBE_BYTES / 2
    call cuda_mem_alloc
    cmp qword [d_lm_head_res2_bf16], 0
    je fail
    lea rax, [d_lm_head_weight]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_weight_bf16]
    mov [kernel_args + 1 * 8], rax
    lea rax, [lm_head_weight_values]
    mov [kernel_args + 2 * 8], rax
    mov rsi, LM_HEAD_WEIGHT_VALUES
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    call cuda_ctx_synchronize
%endif
    lea rdi, [d_lm_head_logits]
    mov rsi, LM_HEAD_LOGIT_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_logits], 0
    je fail
    lea rdi, [d_lm_head_dlogits]
%ifdef FUSE_RACE_REGISTER_CE
    mov rsi, (LM_HEAD_LOGIT_BYTES + D24_BOUNDED_TOKEN_ROWS * 4)
%else
    mov rsi, LM_HEAD_LOGIT_BYTES
%endif
    call cuda_mem_alloc
    cmp qword [d_lm_head_dlogits], 0
    je fail
    lea rdi, [d_lm_head_grad]
    mov rsi, LM_HEAD_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_grad], 0
    je fail
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    ; AdamW consumes the mean over every microstep. Keep the running sum on
    ; device so only the final 201MB mean crosses to the host once per step.
    lea rdi, [d_lm_head_grad_accum]
    mov rsi, LM_HEAD_WEIGHT_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_grad_accum], 0
    je fail
    mov rdi, [d_lm_head_grad_accum]
    xor rsi, rsi
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call cuda_mem_set_d8
%endif
    lea rdi, [d_lm_head_targets]
    mov rsi, LM_HEAD_TARGET_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_targets], 0
    je fail
    ; real next-token targets: token r's target is slice token r + 1
    ; (gen_window_buf holds the captured slice; microbatch_host is probe
    ; scratch by the time the LM head runs). the val replay re-allocates
    ; these buffers but never consumes ce_grad targets, so the training
    ; target record must not be rewritten from the val window
.lm_head_targets_refresh:
    ; dres2 becomes d_backward_res2 and is freed by the backward pass, so it
    ; remains per-train-pass even when the other LM-head buffers persist. Val
    ; and generation replays do not consume it, so retain their live scratch.
    cmp qword [d_lm_head_dres2], 0
    jne .lm_head_dres2_ready
    lea rdi, [d_lm_head_dres2]
    mov rsi, RMS_PROBE_BYTES
    call cuda_mem_alloc
    cmp qword [d_lm_head_dres2], 0
    je fail
.lm_head_dres2_ready:
    cmp byte [val_active], 0
    jne .lm_head_allocs_ready
    mov rdi, [d_lm_head_targets]
    lea rsi, [gen_window_buf + 4]
    mov rdx, LM_HEAD_TARGET_BYTES
    call cuda_memcpy_htod
    WRITE_OUTPUT lm_head_targets_output_file, gen_window_buf + 4, LM_HEAD_TARGET_BYTES
.lm_head_allocs_ready:

%if D24_FORWARD_BF16
    ; tensor-core forward LM head: round the res2 activations to bf16, then
    ; run the wmma matmul against the bf16 weights (fp32 accumulation)
    lea rax, [BW_ACT1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_res2_bf16]
    mov [kernel_args + 1 * 8], rax
    lea rax, [lm_head_res2_values]
    mov [kernel_args + 2 * 8], rax
    mov rsi, RMS_PROBE_VALUES
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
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
    lea rax, [d_lm_head_res2_bf16]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_weight_bf16]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_lm_head_logits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_model_dim]
    mov [kernel_args + 4 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 5 * 8], rax
    mov rdi, [cu_func_matmul_transb_mma_tiled]
    mov rsi, (LM_HEAD_BOUND_VOCAB + 63) / 64
    mov rdx, (D24_BOUNDED_TOKEN_ROWS + 63) / 64
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%else
    lea rax, [BW_ACT1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_weight]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_lm_head_logits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_model_dim]
    mov [kernel_args + 4 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 5 * 8], rax
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endif
    cmp byte [evaluation_requested], 0
    jne evaluation_window_complete
%ifdef FUSE_RACE
    ; train passes keep the logits on device (ce_loss_rows consumes them
    ; there); val/gen replays still need the host mirror for window commits
    ; and token selection
    cmp byte [val_active], 0
    jne .lm_head_logits_dtoh
    cmp byte [gen_active], 0
    jne .lm_head_logits_dtoh
    jmp .lm_head_logits_resident
.lm_head_logits_dtoh:
%endif
    mov rdi, [lm_head_logit_out_ptr]
    mov rsi, [d_lm_head_logits]
    mov rdx, LM_HEAD_LOGIT_BYTES
    call cuda_memcpy_dtoh
%ifdef FUSE_RACE
.lm_head_logits_resident:
%endif
    cmp byte [val_active], 0
    jne .val_pass_outputs
%ifndef FUSE_RACE
    WRITE_OUTPUT_PTR lm_head_logits_output_file, lm_head_logit_out_ptr, LM_HEAD_LOGIT_BYTES
%endif

    ; in generation mode the runtime owns token selection and the multi-token
    ; loop; gradients are not produced on generation invocations
    cmp byte [gen_active], 0
    je .generation_hook_done
    cmp byte [gen_decode], 0
    je .replay_generation
    call kv_decode_generate
    jmp generation_cleanup
.replay_generation:
    call generation_step
    test rax, rax
    jz generation_reforward
    jmp generation_cleanup
.generation_hook_done:

%ifdef FUSE_RACE
    call compute_ce_loss_device
%else
    call compute_ce_loss
%endif
    mov eax, [ce_loss_record + 24]
    call f32_loss_bits
    test eax, eax
    jnz fail
    WRITE_OUTPUT_KEEP ce_loss_output_file, ce_loss_record, CE_LOSS_RECORD_BYTES
    jmp .train_loss_committed

    ; validation replay: one held-out window per re-entry. Commit this
    ; window's logits (indexed) and accumulate its CE, then advance to the
    ; next val-split row; after the last window commit the mean CE, restore
    ; the verified training summary, and finish through the shared cleanup.
.val_pass_outputs:
    mov rax, [val_window_index]
    cmp rax, 10
    jae fail                     ; single-digit indexed val-logits filenames
    add al, '0'
    mov [val_logits_win_digit], al
    WRITE_OUTPUT_PTR val_logits_win_path, lm_head_logit_out_ptr, LM_HEAD_LOGIT_BYTES
    call compute_ce_loss
    mov eax, [ce_loss_record + 24]
    call f32_loss_bits
    test eax, eax
    jnz fail
    movss xmm0, [val_ce_sum]
    addss xmm0, [ce_loss_record + 24]
    movss [val_ce_sum], xmm0
    inc qword [val_window_index]
    mov rcx, [val_row_cursor]
    inc rcx
.val_next_scan:
    cmp rcx, microbatch_plan_in_size / MICRO_BATCH_ROW_BYTES
    jge .val_windows_done
    mov rax, rcx
    imul rax, MICRO_BATCH_ROW_BYTES
    cmp qword [microbatch_plan_in + rax + MICRO_SPLIT_ID * 8], 1
    je .val_next_found
    inc rcx
    jmp .val_next_scan
.val_next_found:
    mov [val_row_cursor], rcx
    mov rbx, [microbatch_plan_in + rax + MICRO_GLOBAL_TOKEN_OFFSET * 8]
    call load_val_window
    call ensure_replay_workspace
    mov byte [gen_replay], 1
    jmp generation_reforward
.val_windows_done:
    movss xmm0, [val_ce_sum]
    cvtsi2ss xmm1, qword [val_window_index]
    divss xmm0, xmm1
    movss [ce_loss_record + 24], xmm0
    ; Validation means must remain finite too, including their accumulation.
    mov eax, [ce_loss_record + 24]
    call f32_loss_bits
    test eax, eax
    jnz fail
    mov rax, [ce_loss_magic_ref]
    mov [ce_loss_record], rax
    mov qword [ce_loss_record + 8], 1
    mov rax, [lm_head_token_rows]
    imul rax, [val_window_index]
    mov [ce_loss_record + 16], rax
    mov dword [ce_loss_record + 28], 0
    WRITE_OUTPUT_KEEP val_ce_loss_output_file, ce_loss_record, CE_LOSS_RECORD_BYTES
    cld
    lea rsi, [val_summary_backup]
    lea rdi, [summary_buf]
    mov rcx, SUMMARY_VALUES
    rep movsq
    jmp generation_cleanup
.train_loss_committed:
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    call prepare_device_token_accum
%endif

%ifndef FUSE_RACE_REGISTER_CE
    lea rax, [d_lm_head_logits]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_targets]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_lm_head_dlogits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_ce_grad]
    mov rsi, D24_BOUNDED_TOKEN_ROWS
    mov rdx, 1
    mov rcx, 1
    mov r8, 64
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endif
%ifndef FUSE_RACE
    ; dlogits mirror only feeds the (lean-suppressed) file write; the backward
    ; consumes d_lm_head_dlogits on device
    mov rdi, [lm_head_logit_out_ptr]
    mov rsi, [d_lm_head_dlogits]
    mov rdx, LM_HEAD_LOGIT_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT_PTR lm_head_dlogits_output_file, lm_head_logit_out_ptr, LM_HEAD_LOGIT_BYTES
%endif

    lea rax, [d_lm_head_dlogits]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_weight]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_lm_head_dres2]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_model_dim]
    mov [kernel_args + 4 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 5 * 8], rax
    SELECT_BACKWARD_F32_TILE a
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_lm_head_dres2]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT lm_head_dres2_output_file, probe_out, RMS_PROBE_BYTES
%endif

    lea rax, [BW_ACT1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_dlogits]
    mov [kernel_args + 1 * 8], rax
%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 6
%endif
    lea rax, [d_lm_head_grad]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_model_dim]
    mov [kernel_args + 4 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 5 * 8], rax
    SELECT_BACKWARD_F32_TILE b
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    ; Per-microstep AdamW-side accumulation (mean written after the loop).
    ; Race builds keep the 201MB running sum on device; single-microstep
    ; profiles retain the existing sample output contract.
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
%ifdef FUSE_KLOOP
    jmp .lm_head_grad_accumulate_device
%else
    cmp qword [train_microstep_count], 1
    jne .lm_head_grad_accumulate_device
%endif
%endif
    mov rdi, [lm_head_grad_out_ptr]
    mov rsi, [d_lm_head_grad]
    mov rdx, LM_HEAD_SAMPLE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT_PTR lm_head_weight_grad_sample_output_file, lm_head_grad_out_ptr, LM_HEAD_SAMPLE_BYTES
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .lm_head_grad_accumulated
%endif
    mov rdi, [adamw_lm_head_grad_accum_ptr]
    mov rsi, [lm_head_grad_out_ptr]
    mov rcx, LM_HEAD_SAMPLE_VALUES
    call adamw_grad_accumulate
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    jmp .lm_head_grad_accumulated
.lm_head_grad_accumulate_device:
    mov rax, [d_lm_head_grad_accum]
    mov [reduce_dst_ptr], rax
    mov qword [reduce_divisor], 1
    mov qword [reduce_value_count], LM_HEAD_SAMPLE_VALUES
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_grad]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_accum
%endif
.lm_head_grad_accumulated:

%ifndef FUSE_RACE
    FREE_DEVICE_PTR d_lm_head_targets
    FREE_DEVICE_PTR d_lm_head_grad
    FREE_DEVICE_PTR d_lm_head_dlogits
    FREE_DEVICE_PTR d_lm_head_logits
    FREE_DEVICE_PTR d_lm_head_weight
%endif

    ; single-train-row profiles keep the legacy image name; with gradient
    ; accumulation every pass writes the per-microstep contribution image
    ; named by its plan row's microstep (the reducer's rank-block shape)
%ifdef FUSE_KLOOP
    ; K-loop: the reduction is on-device (D24_INRUNTIME_REDUCE) and PERSIST skips the
    ; per-microstep image pwrite -- so this per-microstep file was opened + closed
    ; (0-byte) for nothing. At 512 microsteps that open leaked ~1 fd/microstep (the
    ; matching close is once-per-pass, after the loop) and exhausted the fd table at
    ; microstep ~495. Skip the open entirely; leave the fd 0 (the close is guarded).
    mov qword [backward_gradient_fd], 0
%else
    mov rdi, frontier_backward_parameter_gradient_file
    cmp qword [train_microstep_count], 1
    je .grad_image_path_ready
    mov rax, [microbatch_active_row]
    imul rax, MICRO_BATCH_ROW_BYTES
    mov r8, [microbatch_plan_in + rax + MICRO_RANK * 8]
    mov rax, [microbatch_plan_in + rax + MICRO_MICROSTEP * 8]
    call build_microstep_path
    lea rdi, [backward_grad_micro_buf]
.grad_image_path_ready:
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [backward_gradient_fd], rax
%endif
%if D24_INRUNTIME_REDUCE
    ; Phase 3 S1: per-pass reduction params + one-time resident accumulators.
    ; Fused optimizers consume d_reduced even when the entire batch is one
    ; microstep. Its sole contribution uses the same scale/divisor (both1).
    ; Standalone single-row fixtures retain their original sample-only contract.
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    jle .reduce_setup_done
%endif
    mov rax, [microbatch_active_row]
    imul rax, MICRO_BATCH_ROW_BYTES
    mov rax, [microbatch_plan_in + rax + MICRO_ORDINAL * 8]
    imul rax, REDUCE_CONTRIBUTION_ROW_BYTES
    mov ebx, [reduce_contribution_plan_in + rax + REDUCE_CONTRIBUTION_SCALE_BITS * 8]
    mov [reduce_scale_bits], rbx
    mov rbx, [reduce_contribution_plan_in + rax + REDUCE_CONTRIBUTION_DIVISOR * 8]
    mov [reduce_divisor], rbx
    cmp qword [d_reduced], 0
    jne .reduce_setup_done
    ; full reduced byte span = max(checkpoint_off + probe_bytes) over stream rows
    xor rbx, rbx
    xor r15, r15
.reduce_span_loop:
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge .reduce_span_done
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    add rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    cmp rax, rbx
    jbe .reduce_span_next
    mov rbx, rax
.reduce_span_next:
    inc r15
    jmp .reduce_span_loop
.reduce_span_done:
    mov [reduce_total_bytes], rbx
    lea rdi, [d_reduced]
    mov rsi, [reduce_total_bytes]
    call cuda_mem_alloc
    cmp qword [d_reduced], 0
    je fail
    ; Retain small deferred gradients without a pageable-host round trip.
    ; Bound extra storage at 256 MiB and release it before the optimizer;
    ; larger models keep the host staging path and its original memory bound.
    cmp qword [train_microstep_count], 1
    jbe .reduce_h_anchor_ready
    cmp qword [reduce_total_bytes], 256 * 1024 * 1024
    ja .reduce_host_anchor
    lea rdi, [d_reduced_anchor]
    mov rsi, [reduce_total_bytes]
    call cuda_mem_alloc_optional
    cmp qword [d_reduced_anchor], 0
    je .reduce_host_anchor
    mov rdi, [d_reduced_anchor]
    xor esi, esi
    mov rdx, [reduce_total_bytes]
    call cuda_mem_set_d8
    jmp .reduce_h_anchor_ready
.reduce_host_anchor:
    ; Large deferred contributions stay in host memory, mapped once and
    ; overwritten every step, so they cannot crowd the optimizer state.
    cmp qword [h_reduced_anchor], 0
    jne .reduce_h_anchor_ready
    xor rdi, rdi
    mov rsi, [reduce_total_bytes]
    mov rdx, PROT_READ | PROT_WRITE
    mov rcx, MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    mov [h_reduced_anchor], rax
.reduce_h_anchor_ready:
    lea rdi, [d_reduce_scratch]
    mov rsi, FRONTIER_STREAM_MAX_BYTES
    call cuda_mem_alloc
    cmp qword [d_reduce_scratch], 0
    je fail
    mov rdi, [d_reduced]
    xor rsi, rsi
    mov rdx, [reduce_total_bytes]
    call cuda_mem_set_d8
.reduce_setup_done:
%endif
    SET_BACKWARD_ROW FORWARD_RESIDENCY_ROWS - 1
    mov rax, [d_lm_head_dres2]
    mov [d_backward_res2], rax
    mov qword [d_lm_head_dres2], 0
    lea rdi, [d_backward_x0_accum]
    mov rsi, RMS_PROBE_BYTES
    call cuda_mem_alloc
    cmp qword [d_backward_x0_accum], 0
    je fail
    mov rdi, [d_backward_x0_accum]
    lea rsi, [backward_zero_seed]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_htod
%ifdef FUSE_RACE
    ; The previous pass leaves master aliases for its last replayed layer.
    ; Terminal forward stages current weights into owned buffers, so restore
    ; those bindings before its first backward read on every training pass.
    cld
    lea rsi, [frontier_owned_ptrs]
    lea rdi, [frontier_ptrs]
    mov rcx, 10
    rep movsq
%endif
    call run_backward_block
    jmp backward_block_complete

recompute_backward_row:
    sub rsp, 8

    ; Forward recomputation is diagnostic-neutral. Existing forward macros still
    ; validate their outputs, but their counters/checksums are restored before
    ; returning to the reverse traversal.
    cld
    lea rsi, [summary_buf]
    lea rdi, [backward_summary_backup]
    mov rcx, SUMMARY_VALUES
    rep movsq

    mov rax, [backward_forward_index]
    mov [forward_loop_index], rax
    mov r13, [backward_forward_plan_offset]
    mov r14, [backward_residency_offset]

    ; Restore the authoritative logical-to-physical bindings. The forward
    ; alias probe intentionally perturbs the Q logical slot after each row.
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_Q_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 0 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_K_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 1 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_V_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 2 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_OUTPUT_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 3 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_MLP_FC_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 4 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_MLP_PROJ_LOGICAL_SLOT * 8]
    mov rbx, [frontier_ptrs + 5 * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [forward_residency_plan_in + r14 + FRONTIER_VE_GATE_LOGICAL_SLOT * 8]
    cmp rax, -1
    je .recompute_gate_parameter_bound
    mov rbx, [frontier_ptrs + 6 * 8]
    mov [d_ptrs + rax], rbx
.recompute_gate_parameter_bound:

    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN1_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT4]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT5]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT4]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_PROJECTION_SLOT * 8]
    mov rbx, [BW_ACT5]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES1_SLOT * 8]
    mov rbx, [BW_ACT0]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_LN2_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT1]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_SLOT * 8]
    mov rbx, [BW_ACT2]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_OUTPUT_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_RES2_SLOT * 8]
    mov rbx, [BW_ACT1]
    mov [d_ptrs + rax], rbx

    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je .recompute_transition_bound
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_RESID_PARAM_SLOT * 8]
    mov rbx, [d_transition_resid]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_PARAM_SLOT * 8]
    mov rbx, [d_transition_x0]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_X0_INPUT_SLOT * 8]
    mov rbx, [frontier_ptrs + 7 * 8]
    mov [d_ptrs + rax], rbx
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_SUCCESSOR_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    mov rbx, [frontier_ptrs + rbx * 8]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_SAVED_HIDDEN_SLOT * 8]
    mov [d_ptrs + rax], rbx
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SUCCESSOR_LN1_SLOT * 8]
    mov rbx, [d_frontier_norm]
    mov [d_ptrs + rax], rbx
.recompute_transition_bound:
%ifdef FUSE_RACE_ACTIVATION_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .recompute_activation_uncached
    cmp qword [backward_replay_mode], 0
    jne .recompute_activation_uncached
    ; The shared backward block recreates Q/K/V later. Its live entry inputs
    ; are RES1, LN2, activated FC values, probabilities, and current weights.
    RELOAD_BACKWARD_PARAMETER_BIND 0, 0
    RELOAD_BACKWARD_PARAMETER_BIND 1, 1
    RELOAD_BACKWARD_PARAMETER_BIND 2, 2
    RELOAD_BACKWARD_PARAMETER_BIND 3, 3
    RELOAD_BACKWARD_PARAMETER_BIND 4, 4
    RELOAD_BACKWARD_PARAMETER_BIND 5, 5
    mov r13, [backward_forward_plan_offset]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .recompute_cached_gate_ready
    RELOAD_BACKWARD_PARAMETER_BIND 6, 6
.recompute_cached_gate_ready:
    ; The backward MLP reads its three retained inputs directly. Only the
    ; current probability binding needs to be restored here.
    mov rax, [backward_forward_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, 10 * RMS_PROBE_BYTES
    mov [d_attention_probs], rax
    jmp .recompute_forward_done
.recompute_activation_uncached:
%endif

    ; Reconstruct LN1 from the retained current hidden frontier.
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_frontier_norm]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [frontier_ptrs + rbx * 8]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_hidden_output_file, probe_out, RMS_PROBE_BYTES
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_frontier_norm]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_ln1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    RELOAD_BACKWARD_PARAMETER_BIND 0, 0
    RELOAD_BACKWARD_PARAMETER_BIND 1, 1
    RELOAD_BACKWARD_PARAMETER_BIND 2, 2
    RUN_FORWARD_PROJECTION FORWARD_PLAN_Q_PARAM_SLOT, FORWARD_PLAN_Q_OUTPUT_ROW, FORWARD_PLAN_Q_OUTPUT_SLOT, ACT_Q_KIND, attention_q_weight_seed_in, 0, attention_q_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_K_PARAM_SLOT, FORWARD_PLAN_K_OUTPUT_ROW, FORWARD_PLAN_K_OUTPUT_SLOT, ACT_K_KIND, attention_k_weight_seed_in, 1, attention_k_output_file
    RUN_FORWARD_PROJECTION FORWARD_PLAN_V_PARAM_SLOT, FORWARD_PLAN_V_OUTPUT_ROW, FORWARD_PLAN_V_OUTPUT_SLOT, ACT_V_KIND, attention_v_weight_seed_in, 2, attention_v_output_file

    mov r13, [backward_forward_plan_offset]
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r10]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_q_projected_output_file, probe_out, RMS_PROBE_BYTES
%endif

%ifndef FUSE_RACE
    mov rdi, [d_rotary_cos]
    lea rsi, [rotary_cos_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
    mov rdi, [d_rotary_sin]
    lea rsi, [rotary_sin_seed_in]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_TRIG_BYTE_COUNT * 8]
    call cuda_memcpy_htod
%endif

    RUN_FORWARD_ROTARY FORWARD_PLAN_Q_OUTPUT_SLOT, 0, attention_q_rotary_output_file
    RUN_FORWARD_ROTARY FORWARD_PLAN_K_OUTPUT_SLOT, 1, attention_k_rotary_output_file
    RUN_FORWARD_SCORE attention_scores_output_file
    mov r13, [backward_forward_plan_offset]
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_Q_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r10]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_q_output_file, probe_out, RMS_PROBE_BYTES
%endif
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_K_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r10]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_k_output_file, probe_out, RMS_PROBE_BYTES
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_scores_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
%endif

    mov r13, [backward_forward_plan_offset]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .recompute_value_residual_done
    RELOAD_BACKWARD_PARAMETER_BIND 6, 6
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_STREAM_SLOT * 8]
    mov rbx, [BW_ACT3]
    mov [d_ptrs + rax], rbx
    mov rdi, rbx
    mov rdx, RMS_PROBE_BYTES
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_frontier_norm]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 6 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [BW_ACT5]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_value_residual_f32]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.recompute_value_residual_done:
    RUN_FORWARD_ATTENTION_VALUE attention_probs_output_file, attention_value_output_file

    mov r13, [backward_forward_plan_offset]
    mov r10, [layer_forward_plan_in + r13 + FORWARD_PLAN_V_OUTPUT_SLOT * 8]
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_ptrs + r10]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_v_output_file, probe_out, RMS_PROBE_BYTES
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_probs]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_recompute_probs_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
%endif

    RELOAD_BACKWARD_PARAMETER_BIND 3, 3
    RUN_FORWARD_ATTENTION_OUTPUT

    RELOAD_BACKWARD_PARAMETER_BIND 4, 4
    cmp qword [backward_replay_mode], 0
    jne .recompute_complete_mlp
    mov qword [forward_recompute_mode], 1
    RUN_FORWARD_MLP
    mov qword [forward_recompute_mode], 0
    RELOAD_BACKWARD_PARAMETER_BIND 5, 5
    jmp .recompute_forward_done

.recompute_complete_mlp:
    RELOAD_BACKWARD_PARAMETER_BIND 5, 5
    mov qword [forward_recompute_mode], 0
    RUN_FORWARD_MLP
    RUN_FORWARD_TRANSITION

.recompute_forward_done:

    cld
    lea rsi, [backward_summary_backup]
    lea rdi, [summary_buf]
    mov rcx, SUMMARY_VALUES
    rep movsq
    add rsp, 8
    ret

replay_backward_prefix:
    sub rsp, 8
    mov rdi, [frontier_ptrs + 7 * 8]
    mov rdx, RMS_PROBE_BYTES
    COPY_INTERLAYER_X0_SEED_TO_RDI
%ifdef FUSE_RACE_HIDDEN_CACHE
    cmp qword [d_forward_hidden_cache], 0
    je .replay_prefix_uncached
    ; Prefix replay leaves the target input and its immediate predecessor in
    ; the two frontier buffers. Restore exactly that pair from this pass.
    mov r12, [backward_replay_target]
    dec r12
.replay_cached_pair:
    mov rax, r12
    imul rax, FORWARD_RESIDENCY_ROW_BYTES
    mov rbx, [forward_residency_plan_in + rax + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    mov rdi, [frontier_ptrs + rbx * 8]
    mov rsi, r12
    imul rsi, RMS_PROBE_BYTES
    add rsi, [d_forward_hidden_cache]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtod
    inc r12
    cmp r12, [backward_replay_target]
    jbe .replay_cached_pair
    jmp .replay_row_done
.replay_prefix_uncached:
%endif
    mov qword [backward_replay_index], 0
    mov qword [backward_replay_mode], 1
.replay_row_loop:
    mov r12, [backward_replay_index]
    cmp r12, [backward_replay_target]
    jge .replay_row_done
    SET_BACKWARD_ROW r12
    call recompute_backward_row
    inc qword [backward_replay_index]
    jmp .replay_row_loop
.replay_row_done:
    mov qword [backward_replay_mode], 0
    mov r12, [backward_replay_target]
    SET_BACKWARD_ROW r12
    add rsp, 8
    ret

; Add reconstruction to the existing parallel transition pass for large scans.
; The scalar-gradient kernel retains its original 256 lanes and reduction tree.
%macro SELECT_TRANSITION_BACKWARD_PREPARE 0
    mov rdi, [cu_func_interlayer_blend_backward]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8], 262144
    jb %%ready
    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [frontier_ptrs + 7 * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [d_backward_transition_scalars]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_interlayer_blend_backward_prepare]
%%ready:
%endmacro

run_backward_transition:
    sub rsp, 8
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_res2, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_x0, RMS_PROBE_BYTES
%if RMS_PROBE_VALUES >= 262144
    ; Two outputs followed by per-element residual reconstruction scratch.
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_scalars, (8 + RMS_PROBE_BYTES)
%else
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_scalars, 8
%endif

    mov r13, [backward_transition_predecessor]
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_transition_resid]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_transition_x0]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_backward_transition_res2]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_backward_transition_x0]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    SELECT_TRANSITION_BACKWARD_PREPARE
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_ptrs + 7 * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_transition_resid]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_transition_x0]
    mov [kernel_args + 4 * 8], rax
    lea rax, [d_backward_transition_scalars]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_interlayer_blend_scalar_backward]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8], 262144
    mov rax, [cu_func_interlayer_blend_scalar_prepared]
    cmovae rdi, rax
    mov rsi, 2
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
    call cuda_ctx_synchronize

%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .backward_transition_scalar_host_sample
%endif
    ACCUMULATE_TRANSITION_SCALARS_DEVICE [backward_transition_predecessor]
    jmp .backward_transition_scalar_sample_done
.backward_transition_scalar_host_sample:
%endif
    mov rax, [backward_transition_predecessor]
    lea rdi, [backward_transition_scalar_host + rax * 8]
    mov rsi, [d_backward_transition_scalars]
    mov rdx, 8
    call cuda_memcpy_dtoh
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
.backward_transition_scalar_sample_done:
%endif

    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_transition_x0]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 2 * 8], rax
    mov r13, [backward_transition_predecessor]
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    add rsp, 8
    ret

run_backward_block:
    sub rsp, 8
    mov rax, [d_frontier_norm]
    mov [backward_attention_ln1_ptr], rax
    mov rax, [BW_ACT5]
    mov [backward_attention_value_ptr], rax
    mov rax, [BW_ACT4]
    mov [backward_attention_output_ptr], rax
    mov rax, [BW_ACT2]
    mov [backward_attention_q_rotary_ptr], rax
    mov rax, [BW_ACT3]
    mov [backward_attention_k_rotary_ptr], rax
    mov rax, [BW_ACT2]
    mov [backward_attention_q_projection_ptr], rax
    mov rax, [BW_ACT3]
    mov [backward_attention_k_projection_ptr], rax
%ifdef FUSE_RACE_QKV_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .attention_read_views_ready
    mov rax, [backward_forward_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, ACTIVATION_CACHE_BASE_LAYER_BYTES
    mov [backward_attention_output_ptr], rax
    add rax, RMS_PROBE_BYTES
%ifndef FUSE_RACE_QKV_RECOMPUTE_LN1
    mov [backward_attention_ln1_ptr], rax
    add rax, RMS_PROBE_BYTES
%endif
    mov [backward_attention_value_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_attention_q_projection_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_attention_k_projection_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_attention_q_rotary_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_attention_k_rotary_ptr], rax
.attention_read_views_ready:
%endif
    mov rax, [BW_ACT0]
    mov [backward_mlp_res1_ptr], rax
    mov rax, [d_frontier_norm]
    mov [backward_mlp_ln2_ptr], rax
    mov rax, [BW_ACT2]
    mov [backward_mlp_activated_ptr], rax
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    mov qword [backward_mlp_derivative_fused], 0
%endif
%ifdef FUSE_RACE_ACTIVATION_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .mlp_read_views_ready
    mov rax, [backward_forward_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    mov [backward_mlp_res1_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_mlp_ln2_ptr], rax
    add rax, RMS_PROBE_BYTES
    mov [backward_mlp_activated_ptr], rax
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    add rax, 4 * RMS_PROBE_BYTES
    mov [backward_mlp_preactivation_ptr], rax
%endif
.mlp_read_views_ready:
%endif
    ALLOC_ONCE_DEVICE_PTR d_backward_mlp_activation, MLP_PROBE_BYTES
    mov r13, [backward_forward_plan_offset]
    ALLOC_ONCE_DEVICE_PTR d_backward_mlp_weight, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_PROJ_WEIGHT_BYTE_COUNT * 8]
    mov r10, [backward_plan_offset]
    mov rax, [backward_plan_in + r10 + BACKWARD_PLAN_MLP_PROJ_SCRATCH_SLOT * 8]
    mov rbx, [d_backward_mlp_weight]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail
    lea rax, [d_backward_res2]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 5 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dAct = dRes2 @ W_proj (backward_a). M=tr N=row_stride K=MLP_DIM.
    cmp qword [forward_projection_frontier_mode], 0
    je .mlpproj_bwd_a_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_weight_count], rax
    ; dRes2 (grad) stays f32; backward_a_f32a converts it in-kernel
    ; resident bf16 weight mirror (backward mlp-proj): the forward already converted
    ; this exact weight into mlpproj_weight_mirror[layer] this step (same generation,
    ; before the optimizer runs), so reuse that slot and drop the conversion launch.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_res2]
    mov [kernel_args + 0 * 8], rax
    mov r12, [backward_forward_index]
    lea rax, [mlpproj_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_a_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .mlpproj_bwd_a_done
.mlpproj_bwd_a_f32:
%endif
    SELECT_BACKWARD_F32_TILE a
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    ; Preserve the selected tile/grid/block and its ordered dot accumulation.
    ; The retained FC input permits the derivative before the dA store.
    cmp qword [d_forward_activation_cache], 0
    je .mlpproj_derivative_ready
    cmp rdi, [cu_func_matmul_transb_backward_a_reg32]
    jne .mlpproj_derivative_ready
    lea rax, [backward_mlp_preactivation_ptr]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_matmul_transb_backward_a_reg32_relu]
    mov qword [backward_mlp_derivative_fused], 1
.mlpproj_derivative_ready:
%endif
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.mlpproj_bwd_a_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_mlp_activation]
    mov rdx, MLP_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_mlp_checksum_loop:
    cmp rcx, MLP_PROBE_VALUES
    jge .frontier_backward_mlp_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_mlp_checksum_loop
.frontier_backward_mlp_checksum_done:
    mov qword [summary_buf + 1077 * 8], MLP_PROBE_BYTES
    mov qword [summary_buf + 1078 * 8], 1
    mov [summary_buf + 1079 * 8], rbx
    WRITE_OUTPUT frontier_backward_mlp_output_file, probe_out, MLP_PROBE_BYTES
%endif

    lea rax, [backward_mlp_activated_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_res2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dW_proj = dRes2^T @ act (backward_b). M=tr N=row_stride K=MLP_DIM.
    cmp qword [forward_projection_frontier_mode], 0
    je .mlpproj_bwd_b_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_weight_count], rax
    ; BW_ACT2 (input) stays f32; backward_b_f32both converts it in-kernel
    ; d_backward_res2 (grad) stays f32; backward_b_f32both converts it in-kernel
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_mlp_activated_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_res2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_b_f32both]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .mlpproj_bwd_b_done
.mlpproj_bwd_b_f32:
%endif
    SELECT_BACKWARD_F32_TILE b, 5
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.mlpproj_bwd_b_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_mlp_weight]
    mov rdx, MLP_WEIGHT_SAMPLE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_mlp_weight_checksum_loop:
    cmp rcx, MLP_WEIGHT_SAMPLE_VALUES
    jge .frontier_backward_mlp_weight_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_mlp_weight_checksum_loop
.frontier_backward_mlp_weight_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE backward_all_mlp_proj_samples, MLP_WEIGHT_SAMPLE_VALUES, MLP_WEIGHT_SAMPLE_VALUES
%endif
    PERSIST_BACKWARD_PARAMETER d_backward_mlp_weight, 5
%ifndef FUSE_RACE
    mov qword [summary_buf + 1081 * 8], MLP_WEIGHT_SAMPLE_BYTES
    mov qword [summary_buf + 1082 * 8], 1
    mov [summary_buf + 1083 * 8], rbx
    WRITE_OUTPUT frontier_backward_mlp_weight_output_file, probe_out, MLP_WEIGHT_SAMPLE_BYTES
%endif

%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
    cmp qword [backward_mlp_derivative_fused], 0
    jne .backward_fc_derivative_ready
%endif
    ; The derivative only reads the FC preactivation. Borrow the retained
    ; slice directly instead of copying all four hidden widths into scratch.
    mov rax, [BW_ACT1]
    mov [backward_mlp_preactivation_ptr], rax
%ifdef FUSE_RACE_ACTIVATION_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .backward_fc_preactivation_uncached
    mov rax, [backward_forward_index]
    imul rax, ACTIVATION_CACHE_LAYER_BYTES
    add rax, [d_forward_activation_cache]
    add rax, 6 * RMS_PROBE_BYTES
    mov [backward_mlp_preactivation_ptr], rax
    jmp .backward_fc_preactivation_ready
.backward_fc_preactivation_uncached:
%endif
    ; Recompute the terminal FC pre-activation from retained LN2 and FC weights.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_frontier_norm]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 4 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT1]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_0
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_0_done
.recompute_f32b_0:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_0_done:
%endif

%ifdef FUSE_RACE_ACTIVATION_CACHE
.backward_fc_preactivation_ready:
%endif
    ; Convert d(MLP activation) to d(FC pre-activation) in place.
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_mlp_preactivation_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 1 * 8], rax
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_relu_squared_backward]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_ACTIVATION_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifdef FUSE_RACE_CACHED_MLP_DERIVATIVE
.backward_fc_derivative_ready:
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_mlp_activation]
    mov rdx, MLP_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_mlp_fc_checksum_loop:
    cmp rcx, MLP_PROBE_VALUES
    jge .frontier_backward_mlp_fc_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_mlp_fc_checksum_loop
.frontier_backward_mlp_fc_checksum_done:
    mov qword [summary_buf + 1085 * 8], MLP_PROBE_BYTES
    mov qword [summary_buf + 1086 * 8], 1
    mov [summary_buf + 1087 * 8], rbx
    mov qword [summary_buf + 1088 * 8], 1
    WRITE_OUTPUT frontier_backward_mlp_fc_output_file, probe_out, MLP_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    ALLOC_ONCE_DEVICE_PTR d_backward_ln2, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_mlp_fc_weight, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_FC_WEIGHT_BYTE_COUNT * 8]
    mov r10, [backward_plan_offset]
    mov rax, [backward_plan_in + r10 + BACKWARD_PLAN_MLP_FC_SCRATCH_SLOT * 8]
    mov rbx, [d_backward_mlp_fc_weight]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail

    ; FC activation gradient: dLN2 = dFC @ FC_weight.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 4 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dLN2 = dFC @ W_fc (backward_a). M=tr N=MLP_DIM K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je .mlpfc_bwd_a_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_weight_count], rax
    ; d_backward_mlp_activation (grad) stays f32; backward_a_f32a converts it in-kernel
    ; resident bf16 weight mirror (backward mlp-fc): reuse the forward mirror slot for
    ; this layer (same weight, converted this step) -> conversion launch removed.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 0 * 8], rax
    mov r12, [backward_forward_index]
    lea rax, [fc_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_a_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .mlpfc_bwd_a_done
.mlpfc_bwd_a_f32:
%endif
    SELECT_BACKWARD_F32_TILE a
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.mlpfc_bwd_a_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln2]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_ln2_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_ln2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_ln2_checksum_loop
.frontier_backward_ln2_checksum_done:
    mov qword [summary_buf + 1089 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1090 * 8], 1
    mov [summary_buf + 1091 * 8], rbx
    mov qword [summary_buf + 1092 * 8], 1
    WRITE_OUTPUT frontier_backward_ln2_output_file, probe_out, RMS_PROBE_BYTES
%endif

    ; FC parameter gradient into the generated terminal scratch slot.
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_mlp_ln2_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_fc_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dW_fc = dFC^T @ LN2 (backward_b). M=tr N=MLP_DIM K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je .mlpfc_bwd_b_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [frontier_proj_weight_count], rax
    ; mlp-fc backward_b inputs stay f32; f32both converts both in-kernel
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_mlp_ln2_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_mlp_activation]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_mlp_fc_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_DIM * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_b_f32both]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .mlpfc_bwd_b_done
.mlpfc_bwd_b_f32:
%endif
    SELECT_BACKWARD_F32_TILE b, 4
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.mlpfc_bwd_b_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_mlp_fc_weight]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_mlp_fc_weight_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_mlp_fc_weight_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_mlp_fc_weight_checksum_loop
.frontier_backward_mlp_fc_weight_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE_PTR backward_all_mlp_fc_samples_ptr, RMS_PROBE_VALUES, RMS_PROBE_VALUES
%endif
    PERSIST_BACKWARD_PARAMETER d_backward_mlp_fc_weight, 4
%ifndef FUSE_RACE
    mov qword [summary_buf + 1093 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1094 * 8], 1
    mov [summary_buf + 1095 * 8], rbx
    mov qword [summary_buf + 1096 * 8], 1
    WRITE_OUTPUT frontier_backward_mlp_fc_weight_output_file, probe_out, RMS_PROBE_BYTES
%endif

    ; Route dLN2 through RMSNorm and add the residual branch gradient.
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_mlp_res1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 1 * 8], rax
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 5 * 8], rax
%ifdef FUSE_RACE
    lea rax, [d_backward_res2]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_rmsnorm_backward_residual]
%else
    mov rdi, [cu_func_rmsnorm_backward]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_RMS_BACKWARD_WARP_ROWS
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rax, [d_backward_res2]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 1 * 8], rax
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln2]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_res1_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_res1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_res1_checksum_loop
.frontier_backward_res1_checksum_done:
    mov qword [summary_buf + 1097 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1098 * 8], 2
    mov [summary_buf + 1099 * 8], rbx
    mov qword [summary_buf + 1100 * 8], 2
    WRITE_OUTPUT frontier_backward_res1_output_file, probe_out, RMS_PROBE_BYTES
%endif

%ifdef FUSE_RACE_QKV_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .backward_value_inputs_uncached
%ifdef FUSE_RACE_QKV_RECOMPUTE_LN1
    ; The compact cache retains the expensive projections and reconstructs
    ; only LN1 into its ordinary scratch view before any backward reader.
    jmp .backward_value_inputs_uncached
.backward_value_inputs_cached:
%endif
    ; Residual V and attention output remain read-only cached views.
    ; Keep parameter aliases live for the later projection/gate derivatives.
    RELOAD_BACKWARD_PARAMETER_BIND 2, 2
    mov r13, [backward_forward_plan_offset]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .backward_attention_output_ready
    RELOAD_BACKWARD_PARAMETER_BIND 6, 6
    jmp .backward_attention_output_ready
.backward_value_inputs_uncached:
%endif
    ; Recompute terminal LN1 from the retained hidden ping-pong row.
    mov r13, [backward_forward_plan_offset]
    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 0 * 8], rax
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 4 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_THREAD_COUNT * 8]
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifdef FUSE_RACE_QKV_RECOMPUTE_LN1
    cmp qword [d_forward_activation_cache], 0
    jne .backward_value_inputs_cached
%endif
    ; Reload V and, when enabled for this row, the value-gate parameters.
    RELOAD_BACKWARD_PARAMETER_BIND 2, 2

    ; Recompute projected V into physical buffer 5.
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 2 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT5]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_1
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_1_done
.recompute_f32b_1:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_1_done:
%endif

    mov r13, [backward_forward_plan_offset]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .backward_value_residual_recompute_done
    RELOAD_BACKWARD_PARAMETER_BIND 6, 6

    ; Recreate the terminal value-residual branch in place on projected V.
    mov rdi, [BW_ACT3]
    mov rdx, RMS_PROBE_BYTES
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 6 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [BW_ACT5]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_value_residual_f32]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

.backward_value_residual_recompute_done:

%ifdef FUSE_RACE_ATTENTION_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .backward_attention_output_uncached
    RESTORE_BACKWARD_ACTIVATION BW_ACT4, ACTIVATION_CACHE_BASE_LAYER_BYTES, RMS_PROBE_BYTES
    jmp .backward_attention_output_ready
.backward_attention_output_uncached:
%endif
    ; Aggregate retained probabilities against recomputed V into buffer 4.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [BW_ACT5]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT4]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .frontier_bwval_f32
    ; bf16 recompute: probs stay f32; attention_value_mma converts probs+V in-kernel.
    ; grid = (hd/64, rows/64, heads), block 128. Matches the bf16 forward value so the
    ; recomputed attention output is consistent with the (bf16) forward output.
    mov rdi, [cu_func_attention_value_mma]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .frontier_bwval_done
.frontier_bwval_f32:
%endif
    mov rdi, [cu_func_attention_value_tiled]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 15
    shr rdx, 4
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    ATTENTION_REGISTER_PRODUCT_DISPATCH
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.frontier_bwval_done:
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [BW_ACT4]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_attention_recompute_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_attention_recompute_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_attention_recompute_checksum_loop
.frontier_backward_attention_recompute_checksum_done:
    mov qword [summary_buf + 1101 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1102 * 8], 4
    mov [summary_buf + 1103 * 8], rbx
    mov qword [summary_buf + 1104 * 8], 3
    WRITE_OUTPUT frontier_backward_attention_recompute_output_file, probe_out, RMS_PROBE_BYTES
%endif

%ifdef FUSE_RACE_ATTENTION_CACHE
.backward_attention_output_ready:
%endif
    ; Reload output projection and differentiate it in both directions.
    RELOAD_BACKWARD_PARAMETER_BIND 3, 3
    mov r13, [backward_forward_plan_offset]
    ALLOC_ONCE_DEVICE_PTR d_backward_attention, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_output_weight, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_WEIGHT_BYTE_COUNT * 8]
    mov r10, [backward_plan_offset]
    mov rax, [backward_plan_in + r10 + BACKWARD_PLAN_PROJ_SCRATCH_SLOT * 8]
    mov rbx, [d_backward_output_weight]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_ln2]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 3 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_attention]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dAttn = dRes1 @ W_out (backward_a). M=tr N=K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je .attnout_bwd_a_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_weight_count], rax
    ; d_backward_ln2 (grad) stays f32; backward_a_f32a converts it in-kernel
    ; resident bf16 weight mirror (backward attn-out): reuse the forward mirror slot for
    ; this layer (same weight, converted this step) -> conversion launch removed.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_ln2]
    mov [kernel_args + 0 * 8], rax
    mov r12, [backward_forward_index]
    lea rax, [attnout_weight_mirror + r12*8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_attention]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_a_f32a]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .attnout_bwd_a_done
.attnout_bwd_a_f32:
%endif
    SELECT_BACKWARD_F32_TILE a
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.attnout_bwd_a_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_attention]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_attention_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_attention_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_attention_checksum_loop
.frontier_backward_attention_checksum_done:
    mov qword [summary_buf + 1105 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1106 * 8], 1
    mov [summary_buf + 1107 * 8], rbx
    mov qword [summary_buf + 1108 * 8], 1
    WRITE_OUTPUT frontier_backward_attention_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_output_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_output_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    ; bf16 tensor-core dW_out = dRes1^T @ attn (backward_b). M=tr N=K=row_stride.
    cmp qword [forward_projection_frontier_mode], 0
    je .attnout_bwd_b_f32
    mov r13, [backward_forward_plan_offset]
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    imul rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [frontier_proj_ln1_count], rax
    mov [frontier_proj_weight_count], rax
    ; attn-out backward_b inputs stay f32; f32both converts both in-kernel
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_output_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln2]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_output_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    mov rdi, [cu_func_matmul_transb_mma_backward_b_f32both]
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .attnout_bwd_b_done
.attnout_bwd_b_f32:
%endif
    SELECT_BACKWARD_F32_TILE b, 3
    mov rcx, 1
    mov r8, 16
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
.attnout_bwd_b_done:
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_output_weight]
    mov rdx, QKV_WEIGHT_SAMPLE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_output_weight_checksum_loop:
    cmp rcx, QKV_WEIGHT_SAMPLE_VALUES
    jge .frontier_backward_output_weight_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_output_weight_checksum_loop
.frontier_backward_output_weight_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE backward_all_output_samples, QKV_WEIGHT_SAMPLE_VALUES, QKV_WEIGHT_SAMPLE_VALUES
%endif
    PERSIST_BACKWARD_PARAMETER d_backward_output_weight, 3
%ifndef FUSE_RACE
    mov qword [summary_buf + 1109 * 8], QKV_WEIGHT_SAMPLE_BYTES
    mov qword [summary_buf + 1110 * 8], 1
    mov [summary_buf + 1111 * 8], rbx
    mov qword [summary_buf + 1112 * 8], 1
    WRITE_OUTPUT frontier_backward_output_weight_file, probe_out, QKV_WEIGHT_SAMPLE_BYTES
%endif

    ; Differentiate token-major attention aggregation without layout transposes.
    mov r13, [backward_forward_plan_offset]
    ALLOC_ONCE_DEVICE_PTR d_backward_probs, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    ALLOC_ONCE_DEVICE_PTR d_backward_v, RMS_PROBE_BYTES

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_attention]
    mov [kernel_args + 0 * 8], rax
    lea rax, [backward_attention_value_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_probs]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 6 * 8], rax
%ifdef FUSE_RACE
    ; tiled: grid = (32-col tiles, 32-row tiles, heads), block = 256. Masked
    ; tiles store 0; only softmax_backward reads this, and it scales by probs,
    ; which is exactly +0.0 there. Non-RACE keeps the naive kernel because it
    ; checksums the buffer directly.
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_attention_value_backward_probs_tiled]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rsi, 31
    shr rsi, 5
    mov rdx, rsi
    SELECT_WINDOW_SCORE_TILES attention_value_backward_probs_window_tiled
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH score
%else
    mov rdi, [cu_func_attention_value_backward_probs]
    mov rsi, rbx
    add rsi, 255
    shr rsi, 8
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
%ifdef D24_BATCHED_TRAINING
    BATCH_ATTENTION_ROWS
    mov rsi, ((D24_HEAD_COUNT * D24_SEQ_LEN * D24_SEQ_LEN + 255) / 256)
    mov rcx, D24_BATCH_SIZE
%endif
%endif
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_probs]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_probs_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_VALUES * 8]
    jge .frontier_backward_probs_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_probs_checksum_loop
.frontier_backward_probs_checksum_done:
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1113 * 8], rax
    mov qword [summary_buf + 1114 * 8], 1
    mov [summary_buf + 1115 * 8], rbx
    mov qword [summary_buf + 1116 * 8], 1
    WRITE_OUTPUT frontier_backward_probs_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_PROBS_PROBE_BYTE_COUNT * 8]
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_attention]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_v]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_attention_backward_colreduce_tiled]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 15
    shr rdx, 4
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    ATTENTION_REGISTER_PRODUCT_DISPATCH
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_v]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_v_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_v_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_v_checksum_loop
.frontier_backward_v_checksum_done:
    mov qword [summary_buf + 1117 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1118 * 8], 1
    mov [summary_buf + 1119 * 8], rbx
    mov qword [summary_buf + 1120 * 8], 1
    WRITE_OUTPUT frontier_backward_v_output_file, probe_out, RMS_PROBE_BYTES
%endif

    ; Softmax backward followed by exact sliding-window causal scale routing.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_probs]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_probs]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_attention_scores]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8]
    mov [kernel_args + 4 * 8], rax
%ifdef FUSE_RACE
%ifndef D24_BF16_ACT
%define FUSE_F32_SOFTMAX_MASK 1
%endif
%endif
%ifdef FUSE_F32_SOFTMAX_MASK
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_softmax_backward_mask]
%else
    mov rdi, [cu_func_softmax_backward]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_REGISTER_SOFTMAX_ROWS layer_forward_plan_in + r13 + FORWARD_PLAN_SOFTMAX_COLS * 8
    SELECT_WINDOW_SOFTMAX_STORES
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_F32_SOFTMAX_MASK
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    mov [kernel_args + 1 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 5 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 6 * 8], rax
%ifdef D24_BATCHED_TRAINING
    lea rax, [attention_sequence_rows]
    mov [kernel_args + 2 * 8], rax
    lea rax, [attention_batch_heads]
    mov [kernel_args + 3 * 8], rax
%endif
    mov rdi, [cu_func_attention_score_mask_backward]
    mov rsi, rbx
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
    call cuda_ctx_synchronize
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_attention_scores]
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_scores_checksum_loop:
    cmp rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_VALUES * 8]
    jge .frontier_backward_scores_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_scores_checksum_loop
.frontier_backward_scores_checksum_done:
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
    mov [summary_buf + 1121 * 8], rax
    mov qword [summary_buf + 1122 * 8], 2
    mov [summary_buf + 1123 * 8], rbx
    mov qword [summary_buf + 1124 * 8], 2
    WRITE_OUTPUT frontier_backward_scores_output_file, probe_out, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_PROBE_BYTE_COUNT * 8]
%endif

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_probs

    ; Recompute terminal rotary-normalized Q/K from retained LN1.
    RELOAD_BACKWARD_PARAMETER_BIND 0, 0
    RELOAD_BACKWARD_PARAMETER_BIND 1, 1
%ifdef FUSE_RACE_QKV_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .backward_rotary_inputs_uncached
    ; These cached Q/K inputs are read-only throughout their derivative.
    jmp .backward_rotary_inputs_ready
.backward_rotary_inputs_uncached:
%endif
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 0 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT2]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_2
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_2_done
.recompute_f32b_2:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_2_done:
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 1 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_3
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_3_done
.recompute_f32b_3:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_3_done:
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [BW_ACT2]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
%ifdef FUSE_RACE
    lea rax, [BW_ACT3]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_rotary_qk_pair]
%else
    mov rdi, [cu_func_rotary_qk]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
%ifdef FUSE_RACE
    mov rdx, 2
%else
    mov rdx, 1
%endif
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE


    mov r13, [backward_forward_plan_offset]
    lea rax, [BW_ACT3]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_rotary_qk]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%endif

%ifdef FUSE_RACE_QKV_CACHE
.backward_rotary_inputs_ready:
%endif
    ALLOC_ONCE_DEVICE_PTR d_backward_q, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_k, RMS_PROBE_BYTES

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [backward_attention_k_rotary_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_q]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax
%ifdef D24_BF16_ACT
    mov rdi, [cu_func_attention_value_tiled_bf16in]
%else
    mov rdi, [cu_func_attention_value_tiled]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 15
    shr rdx, 4
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    ATTENTION_REGISTER_PRODUCT_DISPATCH
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_q]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_q_rotary_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_q_rotary_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_q_rotary_checksum_loop
.frontier_backward_q_rotary_checksum_done:
    mov qword [summary_buf + 1125 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1126 * 8], 1
    mov [summary_buf + 1127 * 8], rbx
    mov qword [summary_buf + 1128 * 8], 1
    WRITE_OUTPUT frontier_backward_q_rotary_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_attention_scores]
    mov [kernel_args + 0 * 8], rax
    lea rax, [backward_attention_q_rotary_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_k]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    mov rbx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [forward_value_count], rbx
    lea rax, [forward_value_count]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTENTION_WINDOW * 8]
    mov [kernel_args + 7 * 8], rax
%ifdef D24_BF16_ACT
    mov rdi, [cu_func_attention_backward_colreduce_tiled_bf16in]
%else
    mov rdi, [cu_func_attention_backward_colreduce_tiled]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    add rsi, 63
    shr rsi, 6
    mov rdx, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    add rdx, 15
    shr rdx, 4
    mov rcx, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 256
    ATTENTION_REGISTER_PRODUCT_DISPATCH
    mov r9, 1
    BATCH_TILED_ATTENTION_LAUNCH value
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_k]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_k_rotary_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_k_rotary_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_k_rotary_checksum_loop
.frontier_backward_k_rotary_checksum_done:
    mov qword [summary_buf + 1129 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1130 * 8], 1
    mov [summary_buf + 1131 * 8], rbx
    mov qword [summary_buf + 1132 * 8], 1
    WRITE_OUTPUT frontier_backward_k_rotary_output_file, probe_out, RMS_PROBE_BYTES
%endif

    ; Recompute pre-rotary projections, then route gradients through rotary RMSNorm.
%ifdef FUSE_RACE_QKV_CACHE
    cmp qword [d_forward_activation_cache], 0
    je .backward_projection_inputs_uncached
    ; These cached Q/K inputs are read-only throughout their derivative.
    jmp .backward_projection_inputs_ready
.backward_projection_inputs_uncached:
%endif
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 0 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT2]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_4
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_4_done
.recompute_f32b_4:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_4_done:
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 1 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    mov [kernel_args + 5 * 8], rax
%if D24_FRONTIER_BF16
    cmp qword [forward_projection_frontier_mode], 0
    je .recompute_f32b_5
    ; bf16-frontier: recompute the projection with f32->bf16 in-kernel (matches the
    ; bf16 forward, runs on tensor cores). grid = (ceil(N/64), ceil(M/64)), block 128.
    mov rdi, [cu_func_matmul_transb_mma_tiled_f32both]
    mov rsi, [kernel_args + 5 * 8]
    mov rsi, [rsi]
    add rsi, 63
    shr rsi, 6
    mov rdx, [kernel_args + 3 * 8]
    mov rdx, [rdx]
    add rdx, 63
    shr rdx, 6
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    jmp .recompute_f32b_5_done
.recompute_f32b_5:
%endif
    SETUP_MATMUL_TRANSB_F32
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%if D24_FRONTIER_BF16
.recompute_f32b_5_done:
%endif

%ifdef FUSE_RACE_QKV_CACHE
.backward_projection_inputs_ready:
%endif
    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_q_projection_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_q]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_backward_q]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 9 * 8], rax
%ifdef FUSE_RACE
    lea rax, [backward_attention_k_projection_ptr]
    mov [kernel_args + 10 * 8], rax
    lea rax, [d_backward_k]
    mov [kernel_args + 11 * 8], rax
    mov [kernel_args + 12 * 8], rax
    mov rdi, [cu_func_rotary_qk_backward_pair]
%else
    mov rdi, [cu_func_rotary_qk_backward]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
%ifdef FUSE_RACE
    mov rdx, 2
%else
    mov rdx, 1
%endif
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_q]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_q_projection_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_q_projection_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_q_projection_checksum_loop
.frontier_backward_q_projection_checksum_done:
    mov qword [summary_buf + 1133 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1134 * 8], 1
    mov [summary_buf + 1135 * 8], rbx
    mov qword [summary_buf + 1136 * 8], 1
    WRITE_OUTPUT frontier_backward_q_projection_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_k_projection_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_k]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_rotary_cos]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_rotary_sin]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_backward_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_rotary_qk_backward]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_k]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_k_projection_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_k_projection_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_k_projection_checksum_loop
.frontier_backward_k_projection_checksum_done:
    mov qword [summary_buf + 1137 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1138 * 8], 1
    mov [summary_buf + 1139 * 8], rbx
    mov qword [summary_buf + 1140 * 8], 1
    WRITE_OUTPUT frontier_backward_k_projection_output_file, probe_out, RMS_PROBE_BYTES
%endif

%endif

    ; Route Q/K/V projection gradients through one reusable parameter scratch.
    mov r13, [backward_forward_plan_offset]
    ALLOC_ONCE_DEVICE_PTR d_backward_ln1, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_projection_temp, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_projection_weight, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_WEIGHT_BYTE_COUNT * 8]

    RUN_BACKWARD_PROJECTION d_backward_q, 0, d_backward_ln1, BACKWARD_PLAN_Q_SCRATCH_SLOT, frontier_backward_q_ln1_output_file, frontier_backward_q_weight_output_file, 1141, backward_all_q_samples
    RUN_BACKWARD_PROJECTION d_backward_k, 1, d_backward_projection_temp, BACKWARD_PLAN_K_SCRATCH_SLOT, frontier_backward_k_ln1_output_file, frontier_backward_k_weight_output_file, 1149, backward_all_k_samples

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_projection_temp]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    RELOAD_BACKWARD_PARAMETER_BIND 2, 2
    RUN_BACKWARD_PROJECTION d_backward_v, 2, d_backward_projection_temp, BACKWARD_PLAN_V_SCRATCH_SLOT, frontier_backward_v_ln1_output_file, frontier_backward_v_weight_output_file, 1157, backward_all_v_samples

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_projection_temp]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln1]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_qkv_ln1_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_qkv_ln1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_qkv_ln1_checksum_loop
.frontier_backward_qkv_ln1_checksum_done:
    mov qword [summary_buf + 1165 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1166 * 8], 2
    mov [summary_buf + 1167 * 8], rbx
    mov qword [summary_buf + 1168 * 8], 3
    WRITE_OUTPUT frontier_backward_qkv_ln1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .backward_gate_done

    ; Differentiate an enabled value-residual branch.
    mov rdi, [BW_ACT3]
    mov rdx, RMS_PROBE_BYTES
    COPY_VALUE_STREAM_SEED_TO_RDI qword [layer_forward_plan_in + r13 + FORWARD_PLAN_LAYER_IDX * 8]
    ALLOC_ONCE_DEVICE_PTR d_backward_gate_logits, BACKWARD_GATE_LOGIT_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_gate_ln1, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_gate_weight, BACKWARD_GATE_SAMPLE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_value_stream, RMS_PROBE_BYTES
    mov r10, [backward_plan_offset]
    mov rax, [backward_plan_in + r10 + BACKWARD_PLAN_VE_GATE_SCRATCH_SLOT * 8]
    mov rbx, [d_backward_gate_weight]
    mov [d_ptrs + rax], rbx
    cmp rbx, [d_ptrs + rax]
    jne fail

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 6 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [BW_ACT3]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_backward_v]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_backward_gate_logits]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 9 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 10 * 8], rax
    mov qword [forward_value_count], BACKWARD_GATE_LOGIT_VALUES
    lea rax, [forward_value_count]
    mov [kernel_args + 11 * 8], rax
    mov rdi, [cu_func_value_residual_gate_backward]
    ; Each token/head needs a logit gradient, including contexts above one block.
    mov rsi, ((BACKWARD_GATE_LOGIT_VALUES + 255) / 256)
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
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_gate_logits]
    mov rdx, BACKWARD_GATE_LOGIT_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_gate_logits_checksum_loop:
    cmp rcx, BACKWARD_GATE_LOGIT_VALUES
    jge .frontier_backward_gate_logits_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_gate_logits_checksum_loop
.frontier_backward_gate_logits_checksum_done:
    mov qword [summary_buf + 1169 * 8], BACKWARD_GATE_LOGIT_BYTES
    mov qword [summary_buf + 1170 * 8], 1
    mov [summary_buf + 1171 * 8], rbx
    mov qword [summary_buf + 1172 * 8], 1
    WRITE_OUTPUT frontier_backward_gate_logits_output_file, probe_out, BACKWARD_GATE_LOGIT_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_gate_logits]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 6 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_gate_ln1]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 6 * 8], rax
    mov qword [forward_value_count], RMS_PROBE_VALUES
    lea rax, [forward_value_count]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_value_residual_backward_ln1]
    mov rsi, RMS_PROBE_GRID_BLOCKS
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
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_gate_ln1]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_gate_ln1_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_gate_ln1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_gate_ln1_checksum_loop
.frontier_backward_gate_ln1_checksum_done:
    mov qword [summary_buf + 1173 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1174 * 8], 1
    mov [summary_buf + 1175 * 8], rbx
    mov qword [summary_buf + 1176 * 8], 1
    WRITE_OUTPUT frontier_backward_gate_ln1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_gate_logits]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_gate_weight]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 6 * 8], rax
    mov qword [forward_value_count], BACKWARD_GATE_SAMPLE_VALUES
    lea rax, [forward_value_count]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_value_residual_backward_gate]
    mov rsi, 1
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
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_gate_weight]
    mov rdx, BACKWARD_GATE_SAMPLE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_gate_weight_checksum_loop:
    cmp rcx, BACKWARD_GATE_SAMPLE_VALUES
    jge .frontier_backward_gate_weight_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_gate_weight_checksum_loop
.frontier_backward_gate_weight_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE backward_all_gate_samples, BACKWARD_GATE_SAMPLE_VALUES, BACKWARD_GATE_SAMPLE_VALUES
%endif
    PERSIST_BACKWARD_PARAMETER d_backward_gate_weight, 6
%ifndef FUSE_RACE
    mov qword [summary_buf + 1177 * 8], BACKWARD_GATE_SAMPLE_BYTES
    mov qword [summary_buf + 1178 * 8], 1
    mov [summary_buf + 1179 * 8], rbx
    mov qword [summary_buf + 1180 * 8], 1
    WRITE_OUTPUT frontier_backward_gate_weight_output_file, probe_out, BACKWARD_GATE_SAMPLE_BYTES
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [backward_attention_ln1_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + 6 * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_v]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_backward_value_stream]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    mov qword [forward_value_count], RMS_PROBE_VALUES
    lea rax, [forward_value_count]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_value_residual_backward_stream]
    mov rsi, RMS_PROBE_GRID_BLOCKS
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
    call cuda_ctx_synchronize
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cmp qword [d_token_accum], 0
    je .token_value_stream_host
    mov rdi, [backward_forward_index]
    inc rdi
    imul rdi, ADAMW_X0_ACCUM_BYTES
    add rdi, [d_token_accum]
    mov rsi, [d_backward_value_stream]
    call accumulate_device_token_rows
    jmp .token_value_stream_done
.token_value_stream_host:
%endif
%ifdef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .frontier_backward_value_stream_host_sample
%endif
    cmp qword [d_value_stream_accum], 0
    jne .frontier_backward_value_stream_accum_ready
    lea rdi, [d_value_stream_accum]
    mov rsi, FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES
    call cuda_mem_alloc
    cmp qword [d_value_stream_accum], 0
    je fail
    mov rdi, [d_value_stream_accum]
    xor rsi, rsi
    mov rdx, FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES
    call cuda_mem_set_d8
.frontier_backward_value_stream_accum_ready:
    mov rax, [backward_forward_index]
    imul rax, RMS_PROBE_BYTES
    add rax, [d_value_stream_accum]
    mov [value_stream_accum_dst_ptr], rax
    mov qword [value_stream_accum_divisor], 1
    mov qword [value_stream_accum_value_count], RMS_PROBE_VALUES
    lea rax, [value_stream_accum_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_value_stream]
    mov [kernel_args + 1 * 8], rax
    lea rax, [value_stream_accum_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [value_stream_accum_value_count]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_accum]
    mov rsi, RMS_PROBE_GRID_BLOCKS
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
    jmp .frontier_backward_value_stream_sample_done
.frontier_backward_value_stream_host_sample:
%endif
    lea rdi, [probe_out]
    mov rsi, [d_backward_value_stream]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_value_stream_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_value_stream_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_value_stream_checksum_loop
.frontier_backward_value_stream_checksum_done:
    STORE_BACKWARD_ROW_SAMPLE_PTR backward_all_value_stream_samples_ptr, RMS_PROBE_VALUES, RMS_PROBE_VALUES
    mov qword [summary_buf + 1181 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1182 * 8], 1
    mov [summary_buf + 1183 * 8], rbx
    mov qword [summary_buf + 1184 * 8], 1
    WRITE_OUTPUT frontier_backward_value_stream_output_file, probe_out, RMS_PROBE_BYTES
%ifdef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
.frontier_backward_value_stream_sample_done:
%endif
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
.token_value_stream_done:
%endif

    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_gate_ln1]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln1]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_attention_ln1_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_attention_ln1_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_attention_ln1_checksum_loop
.frontier_backward_attention_ln1_checksum_done:
    mov qword [summary_buf + 1185 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1186 * 8], 1
    mov [summary_buf + 1187 * 8], rbx
    mov qword [summary_buf + 1188 * 8], 1
    WRITE_OUTPUT frontier_backward_attention_ln1_output_file, probe_out, RMS_PROBE_BYTES
%endif

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_value_stream
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_gate_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_gate_ln1
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_gate_logits

.backward_gate_done:

    ; Route complete dLN1 through RMSNorm and add the attention residual branch.
    mov r13, [backward_forward_plan_offset]
    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 1 * 8], rax
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROW_STRIDE * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    mov [kernel_args + 5 * 8], rax
%ifdef FUSE_RACE
    lea rax, [d_backward_ln2]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_rmsnorm_backward_residual]
%else
    mov rdi, [cu_func_rmsnorm_backward]
%endif
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_THREAD_COUNT * 8]
    mov r9, 1
    SELECT_RMS_BACKWARD_WARP_ROWS
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rax, [d_backward_ln2]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 1 * 8], rax
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
%endif
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln1]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_hidden_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_hidden_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_hidden_checksum_loop
.frontier_backward_hidden_checksum_done:
    mov qword [summary_buf + 1189 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1190 * 8], 2
    mov [summary_buf + 1191 * 8], rbx
    mov qword [summary_buf + 1192 * 8], 1
    WRITE_OUTPUT frontier_backward_hidden_output_file, probe_out, RMS_PROBE_BYTES
%endif
    add rsp, 8
    ret

backward_block_complete:
    ; Reverse the layer-22 to layer-23 residual/x0 transition.
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_res2, RMS_PROBE_BYTES
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_x0, RMS_PROBE_BYTES
%if RMS_PROBE_VALUES >= 262144
    ; Two outputs followed by per-element residual reconstruction scratch.
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_scalars, (8 + RMS_PROBE_BYTES)
%else
    ALLOC_ONCE_DEVICE_PTR d_backward_transition_scalars, 8
%endif

    mov r13, (FORWARD_RESIDENCY_ROWS - 2) * LAYER_FORWARD_PLAN_ROW_BYTES
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_transition_resid]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_transition_x0]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_backward_transition_res2]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_backward_transition_x0]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 6 * 8], rax
    SELECT_TRANSITION_BACKWARD_PREPARE
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_BLEND_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_transition_res2]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_transition_res2_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_transition_res2_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_transition_res2_checksum_loop
.frontier_backward_transition_res2_checksum_done:
    mov qword [summary_buf + 1193 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1194 * 8], 1
    mov [summary_buf + 1195 * 8], rbx
    mov qword [summary_buf + 1196 * 8], 1
    WRITE_OUTPUT frontier_backward_transition_res2_output_file, probe_out, RMS_PROBE_BYTES
%endif

%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_transition_x0]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    xor rcx, rcx
    xor rbx, rbx
.frontier_backward_transition_x0_checksum_loop:
    cmp rcx, RMS_PROBE_VALUES
    jge .frontier_backward_transition_x0_checksum_done
    mov eax, [probe_out + rcx * 4]
    xor ebx, eax
    inc rcx
    jmp .frontier_backward_transition_x0_checksum_loop
.frontier_backward_transition_x0_checksum_done:
    mov qword [summary_buf + 1197 * 8], RMS_PROBE_BYTES
    mov qword [summary_buf + 1198 * 8], 1
    mov [summary_buf + 1199 * 8], rbx
    mov qword [summary_buf + 1200 * 8], 1
    WRITE_OUTPUT frontier_backward_transition_x0_output_file, probe_out, RMS_PROBE_BYTES
%endif

    mov r14, [backward_residency_offset]
    mov rbx, [forward_residency_plan_in + r14 + FRONTIER_CURRENT_HIDDEN_PHYSICAL_ID * 8]
    add rbx, 7
    lea rax, [d_backward_ln1]
    mov [kernel_args + 0 * 8], rax
    lea rax, [frontier_ptrs + rbx * 8]
    mov [kernel_args + 1 * 8], rax
    lea rax, [frontier_ptrs + 7 * 8]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_transition_resid]
    mov [kernel_args + 3 * 8], rax
    lea rax, [d_transition_x0]
    mov [kernel_args + 4 * 8], rax
    lea rax, [d_backward_transition_scalars]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_interlayer_blend_scalar_backward]
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8], 262144
    mov rax, [cu_func_interlayer_blend_scalar_prepared]
    cmovae rdi, rax
    mov rsi, 2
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
    call cuda_ctx_synchronize
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .frontier_backward_transition_scalar_host_sample
%endif
    ACCUMULATE_TRANSITION_SCALARS_DEVICE FORWARD_RESIDENCY_ROWS - 2
    jmp .frontier_backward_transition_scalar_sample_done
.frontier_backward_transition_scalar_host_sample:
%endif
    lea rdi, [probe_out]
    mov rsi, [d_backward_transition_scalars]
    mov rdx, 8
    call cuda_memcpy_dtoh
    ; The scalar sample feeds the AdamW mean below; only its verification
    ; checksum and output are disposable in race builds.
%ifndef FUSE_RACE
    mov eax, [probe_out]
    xor eax, [probe_out + 4]
    mov qword [summary_buf + 1201 * 8], 8
    mov qword [summary_buf + 1202 * 8], 1
    mov [summary_buf + 1203 * 8], rax
    mov qword [summary_buf + 1204 * 8], 1
    WRITE_OUTPUT frontier_backward_transition_scalars_output_file, probe_out, 8
%endif
    mov rax, [probe_out]
    mov [backward_transition_scalar_host + (FORWARD_RESIDENCY_ROWS - 2) * 8], rax
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
.frontier_backward_transition_scalar_sample_done:
%endif

    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_transition_x0]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    ; Prove that a nonterminal reverse row can reconstruct every overwritten
    ; activation required by the shared complete-block backward implementation.
    SET_BACKWARD_ROW FORWARD_RESIDENCY_ROWS - 2
    call recompute_backward_row

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_transition_scalars
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_transition_x0
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln1

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_temp
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_v
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_k
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_q
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_output_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_attention
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_fc_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln2
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_weight
%ifndef FUSE_RACE
    inc qword [summary_buf + 1084 * 8]
%endif
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_activation
%ifndef FUSE_RACE
    inc qword [summary_buf + 1080 * 8]
%endif
    ; The next transition can overwrite the old incoming gradient after this
    ; block's kernels. Null-stream ordering makes the two buffers reusable.
    ADVANCE_BACKWARD_TRANSITION
    inc qword [summary_buf + 1080 * 8]

    ; Consume the transition gradient as row 22's dRes2 and execute the same
    ; complete-block implementation with diagnostics suppressed.
    cld
    lea rsi, [summary_buf]
    lea rdi, [backward_summary_backup]
    mov rcx, SUMMARY_VALUES
    rep movsq
    mov qword [suppress_output], 1
    call run_backward_block
    mov qword [suppress_output], 0
%ifndef FUSE_RACE
    lea rdi, [probe_out]
    mov rsi, [d_backward_ln1]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    WRITE_OUTPUT frontier_backward_row22_hidden_output_file, probe_out, RMS_PROBE_BYTES
%endif
    mov qword [suppress_output], 1

    cld
    lea rsi, [backward_summary_backup]
    lea rdi, [summary_buf]
    mov rcx, SUMMARY_VALUES
    rep movsq
    cld
    lea rsi, [summary_buf]
    lea rdi, [terminal_summary_backup]
    mov rcx, SUMMARY_VALUES
    rep movsq

%ifdef FUSE_PROFILE
    mov dil, 'w'                        ; forward+head done, layer backward begins
    call kloop_prof_mark
%endif
%ifdef FUSE_RACE
    ; direct binding leaves weight slots pointing into d_frontier_source from
    ; the previous pass's last layer; the terminal block reads forward-staged
    ; OWNED buffers, so restore all slots before any backward read
    cld
    lea rsi, [frontier_owned_ptrs]
    lea rdi, [frontier_ptrs]
    mov rcx, 10
    rep movsq
%endif
    mov qword [backward_reverse_current], FORWARD_RESIDENCY_ROWS - 2
.backward_all_rows_loop:
    mov rax, [backward_reverse_current]
    test rax, rax
    jz .backward_all_rows_done
    dec rax
    mov [backward_transition_predecessor], rax
    call run_backward_transition

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln1
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_temp
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_v
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_k
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_q
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_output_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_attention
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_fc_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln2
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_activation
    ADVANCE_BACKWARD_TRANSITION
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_transition_x0
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_transition_scalars

    mov r12, [backward_transition_predecessor]
    SET_BACKWARD_ROW r12
    test r12, 1
    jz .backward_predecessor_hidden_ready
    mov [backward_replay_target], r12
    call replay_backward_prefix
.backward_predecessor_hidden_ready:
    call recompute_backward_row
    call run_backward_block
    mov rax, [backward_transition_predecessor]
    mov [backward_reverse_current], rax
    jmp .backward_all_rows_loop

.backward_all_rows_done:
    ; Combine the row-0 hidden derivative with every shared x0 transition
    ; branch to form the complete gradient entering the embedding path.
    mov r13, [backward_forward_plan_offset]
    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_backward_ln1]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_backward_x0_accum]
    mov [kernel_args + 2 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_OUTPUT_VALUES * 8]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_GRID_BLOCKS * 8]
    mov rdx, 1
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ATTN_RESIDUAL_THREAD_COUNT * 8]
    mov r9, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize

    mov qword [suppress_output], 0
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cmp qword [d_token_accum], 0
    je .token_x0_host
    mov rdi, [d_token_accum]
    mov rsi, [d_backward_x0_accum]
    call accumulate_device_token_rows
    jmp .adamw_grads_accumulated
.token_x0_host:
%endif
    lea rdi, [probe_out]
    mov rsi, [d_backward_x0_accum]
    mov rdx, RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
    ; probe_out is the source for adamw_x0_grad_accum below; keep the DtoH
    ; live in race builds and suppress only the verification-only file write.
%ifndef FUSE_RACE
    WRITE_OUTPUT frontier_backward_x0_output_file, probe_out, RMS_PROBE_BYTES
%endif
    WRITE_OUTPUT frontier_backward_all_transition_scalars_output_file, backward_transition_scalar_host, BACKWARD_TRANSITION_SCALAR_BYTES
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .adamw_grads_accumulated
%endif
    mov rdi, [adamw_x0_grad_accum]
    lea rsi, [probe_out]
%ifdef TOKEN_EMBEDDINGS
    lea rdx, [gen_window_buf]
    mov rcx, D24_BOUNDED_TOKEN_ROWS
    mov r8, D24_HIDDEN_DIM
    mov r9, D24_VOCAB_SIZE
    call token_embedding_scatter
    test eax, eax
    jnz fail
%else
    mov rcx, RMS_PROBE_VALUES
    call adamw_grad_accumulate
%endif
%ifndef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
    lea rdi, [adamw_transition_scalar_accum]
    lea rsi, [backward_transition_scalar_host]
    mov rcx, BACKWARD_TRANSITION_SCALAR_VALUES
    call adamw_grad_accumulate
%endif
%ifndef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
%ifdef TOKEN_EMBEDDINGS
    call scatter_value_embedding_gradients
%else
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rsi, [backward_all_value_stream_samples_ptr]
    mov rcx, FORWARD_RESIDENCY_ROWS * RMS_PROBE_VALUES
    call adamw_grad_accumulate
%endif
%endif
.adamw_grads_accumulated:
%ifndef FUSE_RACE
    WRITE_OUTPUT frontier_backward_all_mlp_proj_samples_output_file, backward_all_mlp_proj_samples, (FORWARD_RESIDENCY_ROWS * MLP_WEIGHT_SAMPLE_BYTES)
    WRITE_OUTPUT_PTR frontier_backward_all_mlp_fc_samples_output_file, backward_all_mlp_fc_samples_ptr, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES)
    WRITE_OUTPUT frontier_backward_all_output_samples_output_file, backward_all_output_samples, (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_BYTES)
    WRITE_OUTPUT frontier_backward_all_q_samples_output_file, backward_all_q_samples, (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_BYTES)
    WRITE_OUTPUT frontier_backward_all_k_samples_output_file, backward_all_k_samples, (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_BYTES)
    WRITE_OUTPUT frontier_backward_all_v_samples_output_file, backward_all_v_samples, (FORWARD_RESIDENCY_ROWS * QKV_WEIGHT_SAMPLE_BYTES)
    WRITE_OUTPUT frontier_backward_all_gate_samples_output_file, backward_all_gate_samples, (FORWARD_RESIDENCY_ROWS * BACKWARD_GATE_SAMPLE_BYTES)
%endif
%ifndef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
    WRITE_OUTPUT_PTR frontier_backward_all_value_stream_samples_output_file, backward_all_value_stream_samples_ptr, (FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES)
%endif
    mov qword [suppress_output], 1

    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln1
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_projection_temp
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_v
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_k
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_q
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_output_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_attention
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_fc_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_ln2
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_weight
    FREE_DEVICE_PTR_UNLESS_RACE d_backward_mlp_activation
    FREE_DEVICE_PTR d_backward_res2
    FREE_DEVICE_PTR d_backward_x0_accum

    cld
    lea rsi, [terminal_summary_backup]
    lea rdi, [summary_buf]
    mov rcx, SUMMARY_VALUES
    rep movsq
    mov qword [suppress_output], 0

    ; gradient accumulation: iterate the remaining train-split microbatch
    ; rows, re-entering the frontier forward/backward per microstep; each
    ; microstep commits its own parameter-gradient image and the reducer
    ; takes the mean (multi-GPU-shaped: microstep blocks = rank blocks)
    cmp byte [gen_active], 0
    jne .microsteps_done
    movss xmm0, [train_ce_loss_sum]
    addss xmm0, [ce_loss_record + 24]
    movss [train_ce_loss_sum], xmm0
%ifdef FUSE_PROFILE
    mov dil, 'b'                        ; pass end (backward + reduce folded)
    call kloop_prof_mark
%endif
    mov rax, [train_microstep]
    inc rax
    mov [train_microstep], rax
    cmp rax, [train_microstep_count]
    jge .microsteps_done
    ; first re-entry snapshots the verified microstep-0 summary
    cmp byte [accum_summary_saved], 0
    jne .accum_summary_ok
    cld
    lea rsi, [summary_buf]
    lea rdi, [accum_summary_backup]
    mov rcx, SUMMARY_VALUES
    rep movsq
    mov byte [accum_summary_saved], 1
.accum_summary_ok:
    ; advance cyclically to the next train-split plan row (the smoke row
    ; anchor may be any train row, so the walk wraps)
    mov rbx, [microbatch_active_row]
.accum_advance_row:
    inc rbx
    cmp rbx, microbatch_plan_in_size / MICRO_BATCH_ROW_BYTES
    jl .accum_advance_check
    xor rbx, rbx
.accum_advance_check:
    mov rax, rbx
    imul rax, MICRO_BATCH_ROW_BYTES
    cmp qword [microbatch_plan_in + rax + MICRO_SPLIT_ID * 8], 0
    jne .accum_advance_row
    mov [microbatch_active_row], rbx
    ; every microstep must persist the full parameter-gradient stream; the
    ; final microstep's count is validated by the cleanup check
    cmp qword [backward_persisted_parameter_rows], FRONTIER_PARAMETER_STREAM_ROWS
    jne fail
    mov qword [backward_persisted_parameter_rows], 0
    ; the real token/target/embedding workspace was freed before the frontier
    ; pass; rebind the replay buffers into those slots like generation does
    call ensure_replay_workspace
    mov byte [accum_replay], 1
    jmp generation_reforward
.microsteps_done:
    ; RACE builds keep row-local backward scratch resident across the step's
    ; microsteps to avoid thousands of alloc/free calls, but release it before
    ; reduce/optimizer handoff so peak optimizer memory stays unchanged.
    FREE_DEVICE_PTR_IF_RACE d_backward_transition_res2
    FREE_DEVICE_PTR_IF_RACE d_backward_transition_x0
    FREE_DEVICE_PTR_IF_RACE d_backward_transition_scalars
    FREE_DEVICE_PTR_IF_RACE d_backward_value_stream
    FREE_DEVICE_PTR_IF_RACE d_backward_gate_weight
    FREE_DEVICE_PTR_IF_RACE d_backward_gate_ln1
    FREE_DEVICE_PTR_IF_RACE d_backward_gate_logits
    FREE_DEVICE_PTR_IF_RACE d_backward_projection_weight
    FREE_DEVICE_PTR_IF_RACE d_backward_projection_temp
    FREE_DEVICE_PTR_IF_RACE d_backward_ln1
    FREE_DEVICE_PTR_IF_RACE d_backward_k
    FREE_DEVICE_PTR_IF_RACE d_backward_q
    FREE_DEVICE_PTR_IF_RACE d_backward_v
    FREE_DEVICE_PTR_IF_RACE d_backward_probs
    FREE_DEVICE_PTR_IF_RACE d_backward_output_weight
    FREE_DEVICE_PTR_IF_RACE d_backward_attention
    FREE_DEVICE_PTR_IF_RACE d_backward_mlp_fc_weight
    FREE_DEVICE_PTR_IF_RACE d_backward_ln2
    FREE_DEVICE_PTR_IF_RACE d_backward_mlp_weight
    FREE_DEVICE_PTR_IF_RACE d_backward_mlp_activation
    cmp byte [accum_summary_saved], 0
    je .accum_restore_done
    cld
    lea rsi, [accum_summary_backup]
    lea rdi, [summary_buf]
    mov rcx, SUMMARY_VALUES
    rep movsq
    mov byte [accum_summary_saved], 0
.accum_restore_done:
    mov byte [accum_replay], 0
    cmp byte [gen_active], 0
    jne .accum_mean_done
    ; commit the mean train CE loss over all microsteps
    movss xmm0, [train_ce_loss_sum]
    cvtsi2ss xmm1, qword [train_microstep_count]
    divss xmm0, xmm1
    movss [ce_loss_record + 24], xmm0
    ; Numeric failure must not reach optimizers, cursor commit, or receipt.
    mov eax, [ce_loss_record + 24]
    call f32_loss_bits
    test eax, eax
    jnz fail
    mov rax, [ce_loss_magic_ref]
    mov [ce_loss_record], rax
    mov qword [ce_loss_record + 8], 1
    mov rax, [lm_head_token_rows]
    imul rax, [train_microstep_count]
    mov [ce_loss_record + 16], rax
    mov dword [ce_loss_record + 28], 0
    WRITE_OUTPUT_KEEP train_ce_mean_output_file, ce_loss_record, CE_LOSS_RECORD_BYTES
%ifdef FUSE_KLOOP_LOSS_TRACE
    ; per-step training-loss trace (print-only; gated out of every verified build)
    lea rdi, [kloop_loss_msg]
    mov rsi, kloop_loss_msg_len
    call sys_print
    movss xmm0, [ce_loss_record + 24]
    mulss xmm0, [kloop_loss_scale]
    movd eax, xmm0
    call f32_trace_bits
    test eax, eax
    jnz fail
    cvttss2si rdi, xmm0
    call print_uint
%endif
    ; AdamW-side mean gradients over all microsteps
%ifndef FUSE_KLOOP
    cmp qword [train_microstep_count], 1
    je .adamw_mean_done
%endif
    cvtsi2ss xmm1, qword [train_microstep_count]
%if (D24_DP_WORLD > 1) && D24_DP_ADAMW_ALLREDUCE
    ; DP: the AdamW mean must be over the GLOBAL microstep count (per-rank count * world),
    ; not the per-rank count -- each rank folds its subset here, then dp_host_allreduce (below)
    ; SUMS the 4 partial means across ranks -> sum of (rank_sum / (count*world)) = full mean.
    mov rax, [train_microstep_count]
    imul rax, D24_DP_WORLD
    cvtsi2ss xmm1, rax
%endif
    movss xmm0, [dec_one_f32]
    divss xmm0, xmm1
%if D24_INRUNTIME_REDUCE
    movss [reduce_scale_bits], xmm0
%endif
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
%if D24_DP_WORLD = 1
    cmp qword [d_token_accum], 0
    je .token_means_host
    mov rax, [d_token_accum]
    mov [runtime_wte_mean_device], rax
    add rax, ADAMW_X0_ACCUM_BYTES
    mov [runtime_ve_mean_device], rax
    lea rax, [d_token_accum]
    mov [kernel_args], rax
    mov [kernel_args + 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 16], rax
    mov qword [reduce_value_count], TOKEN_ACCUM_BYTES / 4
    lea rax, [reduce_value_count]
    mov [kernel_args + 24], rax
    REDUCE_LAUNCH_1D cu_func_scalar_mul
    cmp qword [kloop_step], FUSE_KLOOP_STEPS
    jl .token_x0_mean_done
    mov rdi, [adamw_x0_grad_accum]
    mov rsi, [d_token_accum]
    mov rdx, ADAMW_X0_ACCUM_BYTES
    call cuda_memcpy_dtoh
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rsi, [runtime_ve_mean_device]
    mov rdx, ADAMW_VE_ACCUM_BYTES
    call cuda_memcpy_dtoh
    jmp .token_x0_mean_done
%else
    cmp qword [d_token_accum], 0
    je .token_means_host
    mov rdi, [adamw_x0_grad_accum]
    mov rsi, [d_token_accum]
    mov rdx, ADAMW_X0_ACCUM_BYTES
    call cuda_memcpy_dtoh
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rsi, [d_token_accum]
    add rsi, ADAMW_X0_ACCUM_BYTES
    mov rdx, ADAMW_VE_ACCUM_BYTES
    call cuda_memcpy_dtoh
%endif
    movss xmm0, [reduce_scale_bits]
.token_means_host:
%endif
    movaps xmm1, xmm0
    mov rdi, [adamw_x0_grad_accum]
    mov rcx, ADAMW_X0_ACCUM_VALUES
    call adamw_grad_scale
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
.token_x0_mean_done:
%endif
%ifndef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
    lea rdi, [adamw_transition_scalar_accum]
    mov rcx, BACKWARD_TRANSITION_SCALAR_VALUES
    call adamw_grad_scale
%endif
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
    mov rax, [d_transition_scalar_accum]
    mov [reduce_grad_ptr], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 2 * 8], rax
    mov qword [reduce_value_count], BACKWARD_TRANSITION_SCALAR_VALUES
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_scalar_mul
    lea rdi, [adamw_transition_scalar_accum]
    mov rsi, [d_transition_scalar_accum]
    mov rdx, BACKWARD_TRANSITION_SCALAR_BYTES
    call cuda_memcpy_dtoh
%endif
%ifndef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
%if D24_INRUNTIME_REDUCE
    ; CUDA driver calls may clobber every XMM register. Reload the host scale
    ; after device scalar accumulation before scaling dense VE gradients.
    movss xmm1, [reduce_scale_bits]
%endif
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
%if D24_DP_WORLD = 1
    cmp qword [runtime_ve_mean_device], 0
    jne .token_ve_mean_done
%endif
%endif
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rcx, ADAMW_VE_ACCUM_VALUES
    call adamw_grad_scale
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
.token_ve_mean_done:
%endif
%endif
%ifdef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
    ; Scale the device sum in place, then transfer the final rows-scaled mean
    ; once for the existing host-file handoff.
    mov rax, [d_value_stream_accum]
    mov [reduce_grad_ptr], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 2 * 8], rax
    mov qword [reduce_value_count], FORWARD_RESIDENCY_ROWS * RMS_PROBE_VALUES
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_scalar_mul
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rsi, [d_value_stream_accum]
    mov rdx, FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES
    call cuda_memcpy_dtoh
%endif
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    ; Scale the device sum in place, then transfer the final mean once for the
    ; fused AdamW entry's existing host-file handoff.
    mov rax, [d_lm_head_grad_accum]
    mov [reduce_grad_ptr], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_scale_bits]
    mov [kernel_args + 2 * 8], rax
    mov qword [reduce_value_count], LM_HEAD_SAMPLE_VALUES
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_scalar_mul
%ifdef FUSE_KLOOP
%if D24_DP_WORLD = 1
    mov rax, [d_lm_head_grad_accum]
    mov [runtime_lm_mean_device], rax
    cmp qword [kloop_step], FUSE_KLOOP_STEPS
    jl .resident_lm_mean_done
%endif
%endif
    mov rdi, [adamw_lm_head_grad_accum_ptr]
    mov rsi, [d_lm_head_grad_accum]
    mov rdx, LM_HEAD_SAMPLE_BYTES
    call cuda_memcpy_dtoh
%ifdef FUSE_KLOOP
.resident_lm_mean_done:
%endif
%else
%if D24_INRUNTIME_REDUCE
    movss xmm1, [reduce_scale_bits]
%endif
    mov rdi, [adamw_lm_head_grad_accum_ptr]
    mov rcx, LM_HEAD_SAMPLE_VALUES
    call adamw_grad_scale
%endif
%if (D24_DP_WORLD > 1) && D24_DP_ADAMW_ALLREDUCE
    ; DP: SUM the 4 partial-mean host buffers across ranks (each already scaled by 1/(count*world)
    ; above) -> the full-batch AdamW mean. All ranks then write the same file (harmless collision).
    DP_MARK 'M'
    DP_MARK '1'
    mov rdi, [adamw_x0_grad_accum]
    mov rsi, ADAMW_X0_ACCUM_BYTES
    call dp_host_allreduce
    DP_MARK '2'
    lea rdi, [adamw_transition_scalar_accum]
    mov rsi, BACKWARD_TRANSITION_SCALAR_BYTES
    call dp_host_allreduce
    DP_MARK '3'
    mov rdi, [adamw_value_stream_accum_ptr]
    mov rsi, ADAMW_VE_ACCUM_BYTES
    call dp_host_allreduce
    DP_MARK '4'
    mov rdi, [adamw_lm_head_grad_accum_ptr]
    mov rsi, LM_HEAD_SAMPLE_BYTES
    call dp_host_allreduce
    DP_MARK 'E'
%endif
%ifdef FUSE_ADAMW
    ; The fused AdamW now reads these straight out of our host buffers (copy_fresh_grad), so the
    ; ~503MB of mean files are needed only by EXTERNAL verification -- write them on the final
    ; step only, exactly like the reduced-grad emit. (Was ~503MB of pwrite EVERY step, GPU idle.)
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jl .adamw_mean_done
%endif
    WRITE_OUTPUT_KEEP_PTR backward_x0_mean_output_file, adamw_x0_grad_accum, ADAMW_X0_ACCUM_BYTES
    WRITE_OUTPUT_KEEP transition_scalars_mean_output_file, adamw_transition_scalar_accum, BACKWARD_TRANSITION_SCALAR_BYTES
    WRITE_OUTPUT_KEEP_PTR value_stream_samples_mean_output_file, adamw_value_stream_accum_ptr, ADAMW_VE_ACCUM_BYTES
    WRITE_OUTPUT_KEEP_PTR lm_head_grad_mean_output_file, adamw_lm_head_grad_accum_ptr, LM_HEAD_SAMPLE_BYTES
.adamw_mean_done:
.accum_mean_done:
%ifdef FUSE_PROFILE
    mov dil, 'm'                        ; grad means scaled + written
    call kloop_prof_mark
%endif
%if D24_INRUNTIME_REDUCE
    ; Phase 3 S1 finalize: merge the deferred anchor (highest-ordinal) contribution
    ; LAST so per-slice accumulation order matches the reducer's ordinal order, then
    ; stream the reduced gradient to disk row by row using the exact checkpoint
    ; layout the file reducer writes (leading hole stays a hole = zeros in both).
    cmp byte [gen_active], 0
    jne .reduce_finalize_done
    cmp qword [d_reduced], 0
%ifdef FUSE_KLOOP
    je fail                           ; a fused training step must reach its optimizers
%else
    je .reduce_finalize_done
%endif
%ifdef FUSE_KLOOP
    ; K-loop: the ~2.9GB reduced-grad disk emit is only needed once (external
    ; consumers/verification read the final step's gradient); intermediate steps
    ; keep the on-device anchor merge but skip the dtoh+pwrite round trip.
    mov byte [kloop_skip_emit], 0
    mov rax, [kloop_step]
    cmp rax, FUSE_KLOOP_STEPS
    jge .kloop_emit_open
    mov byte [kloop_skip_emit], 1
    jmp .kloop_emit_opened
.kloop_emit_open:
%endif
    mov rdi, frontier_reduced_grad_emit_path
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [reduce_fd], rax
%ifdef FUSE_KLOOP
.kloop_emit_opened:
%endif
    xor r15, r15
.reduce_write_loop:
%ifdef FUSE_KLOOP_FAIL_TRACE
    mov qword [dbg_fail_site], 4
%endif
    cmp r15, FRONTIER_PARAMETER_STREAM_ROWS
    jge .reduce_write_done
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov [reduce_dst_offset], rax
    mov rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_VALUES * 8]
    mov [reduce_value_count], rax
    mov rax, [d_reduced]
    add rax, [reduce_dst_offset]
    mov [reduce_dst_ptr], rax
    ; The single contribution is already in d_reduced. Multiple microsteps
    ; still fold their deferred anchor in last, preserving reduction order.
    cmp qword [train_microstep_count], 1
    je .reduce_anchor_merged
    ; Merge the deferred contribution last in either storage mode.
    mov rax, [d_reduced_anchor]
    test rax, rax
    jz .reduce_anchor_from_host
    add rax, [reduce_dst_offset]
    mov [reduce_grad_ptr], rax
    jmp .reduce_anchor_add
.reduce_anchor_from_host:
    ; Large-model fallback stages one matrix row through reusable scratch.
    mov rdi, [d_reduce_scratch]
    mov rsi, [h_reduced_anchor]
    add rsi, [reduce_dst_offset]
    mov rdx, [reduce_value_count]
    shl rdx, 2
    call cuda_memcpy_htod
    mov rax, [d_reduced]
    add rax, [reduce_dst_offset]
    mov [reduce_dst_ptr], rax
    mov rax, [d_reduce_scratch]
    mov [reduce_grad_ptr], rax
.reduce_anchor_add:
    mov qword [reduce_divisor], 1
    lea rax, [reduce_dst_ptr]
    mov [kernel_args + 0 * 8], rax
    lea rax, [reduce_grad_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [reduce_divisor]
    mov [kernel_args + 2 * 8], rax
    lea rax, [reduce_value_count]
    mov [kernel_args + 3 * 8], rax
    REDUCE_LAUNCH_1D cu_func_accum
.reduce_anchor_merged:
%ifdef FUSE_KLOOP
    cmp byte [kloop_skip_emit], 0
    jne .kloop_row_no_emit
%endif
    mov rdi, [frontier_stream_host]
    mov rsi, [reduce_dst_ptr]
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdi, [reduce_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rcx, [reduce_dst_offset]
    call sys_pwrite
    mov r10, r15
    imul r10, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    cmp rax, [frontier_parameter_stream_in + r10 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    jne fail
%ifdef FUSE_KLOOP
.kloop_row_no_emit:
%endif
    inc r15
    jmp .reduce_write_loop
.reduce_write_done:
%ifdef FUSE_PROFILE
    mov dil, 'a'                        ; anchor merge (+ emit, final step only)
    call kloop_prof_mark
%endif
%ifdef FUSE_KLOOP
    cmp byte [kloop_skip_emit], 0
    jne .kloop_emit_closed
%endif
    mov rdi, [reduce_fd]
    call sys_close
    mov qword [reduce_fd], 0
%ifdef FUSE_KLOOP
.kloop_emit_closed:
%endif
%if D24_DP_WORLD > 1
    ; data-parallel: d_reduced currently holds THIS rank's local partial (its microstep
    ; subset, divisor 32). Sum it across all DP ranks in place -> the full-batch mean,
    ; while d_reduce_scratch is still alive (phase B stages incoming rows through it).
    DP_MARK 'F'
    call dp_allreduce
    DP_MARK 'G'
%ifdef FUSE_PROFILE
    mov dil, 'Z'                        ; DP cross-GPU all-reduce done -> mark "PZ" (unique; 'R'->'PR' collided with grad-reload)
    call kloop_prof_mark
%endif
%endif
    ; The scratch is dead the moment the merge loop above folded the host anchor into
    ; d_reduced. The anchor is now HOST memory (no device buffer to free), so unlike
    ; before there is no 2.72GB corpse held across BOTH optimizer phases while
    ; muon_fused_entry allocates its ~10.5GB resident state -- that coexistence was
    ; the seq2048 CUDA_ERROR_OUT_OF_MEMORY. Only d_reduced itself is still needed:
    ; AdamW assembles its gradient from it and Muon consumes it as fuse_grad_devptr.
%ifdef FUSE_PROFILE
    call kloop_opt_start_mark          ; stamp: next PS also emits PO = optimizer(adamw+muon) wall
%endif
    FREE_DEVICE_PTR d_reduce_scratch
    FREE_DEVICE_PTR_IF_ALLOCATED d_reduced_anchor
%ifdef FUSE_MUON
    ; Phase 3 S3 Slice 2: instead of freeing d_reduced + tearing down, keep the
    ; reduced gradient + context + module resident and hand off to the fused Muon
    ; (muon_fused_entry device-copies its matrix-row grad slices straight from
    ; d_reduced — the exact bytes just written to disk — so no round-trip). Muon
    ; runs its resident update and exits the process.
    mov rax, [d_reduced]
    mov [fuse_grad_devptr], rax
    mov rax, [cu_ctx]
    mov [fuse_ctx], rax
    mov rax, [cu_module]
    mov [fuse_module], rax
%ifdef FUSE_PROFILE
    mov dil, 'F'                        ; fwd+bwd+reduce phase ends here
    call kloop_prof_mark
%endif
%ifdef FUSE_ADAMW
    ; chain: resident AdamW first (reuses this context; assembles its own grad on
    ; device), then it jmp's to the resident Muon phase which consumes d_reduced.
    jmp adamw_fused_entry
%else
    jmp muon_fused_entry
%endif
%endif
    FREE_DEVICE_PTR d_reduced
    FREE_DEVICE_PTR_IF_ALLOCATED d_reduced_anchor
    FREE_DEVICE_PTR_IF_ALLOCATED d_reduce_scratch
.reduce_finalize_done:
%endif

    ; validation pass: replay the forward over the val-split window and commit
    ; the held-out CE loss; the verified training summary is snapshotted so
    ; the replay's counter churn stays invisible to the reference checker.
    ; only meaningful when the frontier is seeded from the microbatch
    ; embedding — the file-seeded variant would recompute the train logits
%if D24_FRONTIER_SEED_FROM_MICROBATCH
    cmp byte [gen_active], 0
    jne generation_cleanup
    cmp byte [val_active], 0
    jne generation_cleanup
    cld
    lea rsi, [summary_buf]
    lea rdi, [val_summary_backup]
    mov rcx, SUMMARY_VALUES
    rep movsq
    mov qword [val_window_index], 0
    mov dword [val_ce_sum], 0
    xor rcx, rcx
.val_row_scan:
    cmp rcx, microbatch_plan_in_size / MICRO_BATCH_ROW_BYTES
    jge generation_cleanup      ; no val split staged: skip the val pass
    mov rax, rcx
    imul rax, MICRO_BATCH_ROW_BYTES
    cmp qword [microbatch_plan_in + rax + MICRO_SPLIT_ID * 8], 1
    je .val_row_found
    inc rcx
    jmp .val_row_scan
.val_row_found:
    mov [val_row_cursor], rcx
    mov rbx, [microbatch_plan_in + rax + MICRO_GLOBAL_TOKEN_OFFSET * 8]
    call load_val_window
    call ensure_replay_workspace
    mov byte [gen_replay], 1
    mov byte [val_active], 1
    jmp generation_reforward
%endif

generation_cleanup:
%ifdef FUSE_RACE_FORWARD_GRAPH
    lea rdi, [frontier_forward_graph]
    call cuda_graph_region_destroy
%endif
%ifdef FUSE_RACE_ACTIVATION_CACHE
    ; Never free an interior activation-cache alias as an owned allocation.
    mov rax, [d_attention_probs_owned]
    mov [d_attention_probs], rax
    mov qword [d_attention_probs_owned], 0
%endif
%ifdef FUSE_RACE_HIDDEN_CACHE
    FREE_DEVICE_PTR_IF_ALLOCATED d_forward_hidden_cache
%endif
%ifdef FUSE_RACE
    ; free the owned allocations, not bound d_frontier_source slices
    cld
    lea rsi, [frontier_owned_ptrs]
    lea rdi, [frontier_ptrs]
    mov rcx, 10
    rep movsq
%endif
    mov r12, 10
.frontier_free_loop:
    test r12, r12
    jz .frontier_free_done
    dec r12
    mov rdi, [frontier_ptrs + r12 * 8]
    call cuda_mem_free
    mov qword [frontier_ptrs + r12 * 8], 0
    inc qword [summary_buf + 1005 * 8]
    jmp .frontier_free_loop
.frontier_free_done:
    mov rdi, [d_transition_x0]
    call cuda_mem_free
    mov qword [d_transition_x0], 0
    inc qword [summary_buf + 1070 * 8]
    mov rdi, [d_transition_resid]
    call cuda_mem_free
    mov qword [d_transition_resid], 0
    inc qword [summary_buf + 1070 * 8]
    mov rdi, [d_attention_probs]
    call cuda_mem_free
    mov qword [d_attention_probs], 0
    inc qword [summary_buf + 1034 * 8]
    FREE_DEVICE_PTR_UNLESS_RACE d_kv_decode_out
    FREE_DEVICE_PTR_UNLESS_RACE d_kv_v_cache
    FREE_DEVICE_PTR_UNLESS_RACE d_kv_q_token
    FREE_DEVICE_PTR_UNLESS_RACE d_kv_k_cache
    mov rdi, [d_attention_scores]
    call cuda_mem_free
    mov qword [d_attention_scores], 0
    inc qword [summary_buf + 1027 * 8]
    mov rdi, [d_rotary_sin]
    call cuda_mem_free
    mov qword [d_rotary_sin], 0
    inc qword [summary_buf + 1022 * 8]
    mov rdi, [d_rotary_cos]
    call cuda_mem_free
    mov qword [d_rotary_cos], 0
    inc qword [summary_buf + 1022 * 8]
    mov rdi, [d_frontier_norm]
    call cuda_mem_free
    mov qword [d_frontier_norm], 0
    inc qword [summary_buf + 1011 * 8]
    FREE_DEVICE_PTR d_frontier_probe_dst
    FREE_DEVICE_PTR d_frontier_probe_src
    ; generation invocations never open the gradient path
    cmp byte [gen_active], 0
    jne .backward_state_skipped
    cmp qword [backward_persisted_parameter_rows], FRONTIER_PARAMETER_STREAM_ROWS
    jne fail
%ifndef FUSE_KLOOP
    ; K-loop never opened the per-microstep gradient image, so backward_gradient_fd
    ; is 0 -- do NOT sys_close(0) (that would close stdin). Non-kloop closes normally.
    mov rdi, [backward_gradient_fd]
    call sys_close
    mov qword [backward_gradient_fd], 0
%endif
.backward_state_skipped:
    mov rdi, [frontier_stream_host]
    mov rsi, FRONTIER_STREAM_MAX_BYTES
    call sys_munmap
    mov qword [frontier_stream_host], 0
    mov rdi, [frontier_stream_fd]
    call sys_close
    inc qword [summary_buf + 1076 * 8]

    lea rdi, [summary_buf + 18 * 8]
    lea rsi, [summary_buf + 19 * 8]
    call cuda_mem_get_info

    mov rdi, [cu_module]
    call cuda_module_unload

    mov rdi, [cu_ctx]
    call cuda_ctx_destroy

    WRITE_OUTPUT summary_file, summary_buf, SUMMARY_BYTES
    call commit_dataloader_cursor
    lea rdi, [dl_shards]
    call token_shards_close
    test rax, rax
    js fail

    call cuda_report_launches
    call cuda_report_syncs
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit

fail:
    ; Evaluation owns only its result file, including on a failed invocation.
    cmp byte [evaluation_requested], 0
    jne .report
    mov qword [suppress_output], 0
    ; The summary is best effort: an unwritable output must not re-enter fail.
    WRITE_OUTPUT summary_file, summary_buf, SUMMARY_BYTES, .report
.report:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
%ifdef FUSE_KLOOP_FAIL_TRACE
    ; diagnostic: dump loop state so a fail can be localized (print-only, fail path)
    lea rdi, [dbg_ms_label]
    mov rsi, dbg_ms_label_len
    call sys_print
    mov rdi, [train_microstep]
    call print_uint
    lea rdi, [dbg_mc_label]
    mov rsi, dbg_mc_label_len
    call sys_print
    mov rdi, [train_microstep_count]
    call print_uint
    lea rdi, [dbg_row_label]
    mov rsi, dbg_row_label_len
    call sys_print
    mov rdi, [microbatch_active_row]
    call print_uint
    lea rdi, [dbg_pr_label]
    mov rsi, dbg_pr_label_len
    call sys_print
    mov rdi, [backward_persisted_parameter_rows]
    call print_uint
    lea rdi, [dbg_site_label]
    mov rsi, dbg_site_label_len
    call sys_print
    mov rdi, [dbg_fail_site]
    call print_uint
%endif
    mov rdi, 1
    call sys_exit

; Build the per-microstep gradient image path for the microstep index in rax
; into backward_grad_micro_buf (null-terminated), using a full unpadded decimal
; itoa so any microstep count is supported (matches the checker's f"{m}").
; Clobbers rax,rbx,rcx,rdx,rsi,rdi.
; write rax as unpadded decimal at [rdi], advancing rdi. clobbers rax,rbx,rcx,rdx.
itoa_dec:
    mov rbx, 10
    xor rcx, rcx
.id_div:
    xor rdx, rdx
    div rbx
    add dl, '0'
    push rdx
    inc rcx
    test rax, rax
    jnz .id_div
.id_emit:
    pop rdx
    mov [rdi], dl
    inc rdi
    dec rcx
    jnz .id_emit
    ret

; build the per-microstep gradient image path for microstep index rax and rank
; r8 into backward_grad_micro_buf (…microstep_<m>_rank_<r>_f32.bin), so a single
; process simulating world_size ranks emits rank-distinguished images matching
; the checker's f"microstep_{m}_rank_{r}". clobbers rax,rbx,rcx,rdx,rsi,rdi.
build_microstep_path:
    cld
    lea rsi, [backward_grad_micro_path]
    lea rdi, [backward_grad_micro_buf]
    mov rcx, backward_grad_micro_path_len
    rep movsb
    call itoa_dec                     ; microstep (rax)
    lea rsi, [backward_grad_micro_mid]
    mov rcx, backward_grad_micro_mid_len
    rep movsb
    mov rax, r8
    call itoa_dec                     ; rank (r8)
    lea rsi, [backward_grad_micro_suffix]
    mov rcx, backward_grad_micro_suffix_len
    rep movsb
    ret

; rdi = path, rsi = destination, rdx = exact expected byte count.
; Reads the whole file and fails on missing file, short file, or extra bytes.
load_file_exact:
    push r12
    push r13
    push r14
    mov r12, rsi
    mov r13, rdx
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r14, rax
.fill:
    test r13, r13
    jz .eof_check
    mov rdi, r14
    mov rsi, r12
    mov rdx, r13
    call sys_read
    test rax, rax
    jle fail
    add r12, rax
    sub r13, rax
    jmp .fill
.eof_check:
    mov rdi, r14
    lea rsi, [manifest_read_probe]
    mov rdx, 1
    call sys_read
    test rax, rax
    jne fail
    mov rdi, r14
    call sys_close
    pop r14
    pop r13
    pop r12
    ret

; rdi = path, rdx = minimum byte count; returns rax = read-only mapping.
load_file_mmap:
    push r12
    push r13
    mov r13, rdx
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, r12
    lea rsi, [manifest_read_probe]
    mov rdx, 1
    lea rcx, [r13 - 1]
    call sys_pread
    cmp rax, 1
    jne fail
    xor rdi, rdi
    mov rsi, r13
    mov rdx, PROT_READ
    mov rcx, MAP_PRIVATE
    mov r8, r12
    xor r9, r9
    call sys_mmap
    test rax, rax
    js fail
    pop r13
    pop r12
    ret

load_runtime_manifest:
%ifdef FUSE_KLOOP
    cmp qword [training_requested], 0
    jne training_state_defaults
%endif
    push r12
    push r13
    push r14
    mov rdi, runtime_manifest_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .done ; no manifest: run with the incbin defaults
    mov r12, rax
    lea r13, [manifest_buf]
    mov r14, MANIFEST_BYTES
.fill:
    test r14, r14
    jz .loaded
    mov rdi, r12
    mov rsi, r13
    mov rdx, r14
    call sys_read
    test rax, rax
    jle fail
    add r13, rax
    sub r14, rax
    jmp .fill
.loaded:
    mov rdi, r12
    lea rsi, [manifest_read_probe]
    mov rdx, 1
    call sys_read
    test rax, rax
    jne fail
    mov rdi, r12
    call sys_close
    mov rax, [manifest_buf]
    cmp rax, [manifest_magic_ref]
    jne fail
    cmp qword [manifest_buf + 8], MANIFEST_ENTRIES
    jne fail

    cmp byte [MANIFEST_ENTRY(0)], 0
    je .source_path
    mov rdi, MANIFEST_ENTRY(0)
    lea rsi, [frontier_parameter_stream_in]
    mov rdx, frontier_parameter_stream_in_size
    call load_file_exact
.source_path:
    cmp byte [MANIFEST_ENTRY(1)], 0
    je .wte_seed
    mov rsi, MANIFEST_ENTRY(1)
    lea rdi, [frontier_source_path_buf]
    mov rcx, MANIFEST_ENTRY_BYTES / 8
    rep movsq
    lea rax, [frontier_source_path_buf]
    mov [frontier_source_path_ptr], rax
.wte_seed:
    cmp byte [MANIFEST_ENTRY(2)], 0
    je .lm_head_seed
    mov rdi, MANIFEST_ENTRY(2)
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call load_file_mmap
    mov [wte_active_seed_ptr], rax
.lm_head_seed:
    cmp byte [MANIFEST_ENTRY(3)], 0
    je .resid_lambda
    mov rdi, MANIFEST_ENTRY(3)
    mov rdx, LM_HEAD_WEIGHT_BYTES
    call load_file_mmap
    mov [lm_head_active_seed_ptr], rax
.resid_lambda:
    cmp byte [MANIFEST_ENTRY(4)], 0
    je .x0_lambda
    mov rdi, MANIFEST_ENTRY(4)
    lea rsi, [resid_lambda_seed_in]
    mov rdx, resid_lambda_seed_in_size
    call load_file_exact
    mov byte [resid_lambda_carried], 1
.x0_lambda:
    cmp byte [MANIFEST_ENTRY(5)], 0
    je .value_stream_base
    mov rdi, MANIFEST_ENTRY(5)
    lea rsi, [x0_lambda_seed_in]
    mov rdx, x0_lambda_seed_in_size
    call load_file_exact
    mov byte [x0_lambda_carried], 1
.value_stream_base:
    cmp byte [MANIFEST_ENTRY(6)], 0
    je .ve_table
    mov rdi, MANIFEST_ENTRY(6)
    lea rsi, [layer3_value_stream_seed_in]
    mov rdx, layer3_value_stream_seed_in_size
    call load_file_exact
.ve_table:
    cmp byte [MANIFEST_ENTRY(7)], 0
    je .value_stream_layers
    cmp byte [MANIFEST_ENTRY(8)], 0
    je fail
    mov rdi, MANIFEST_ENTRY(7)
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov [ve_table_fd], rax
    mov rdi, MANIFEST_ENTRY(8)
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    xor rsi, rsi
    mov rdx, SEEK_END
    call sys_lseek
    test rax, rax
    jle fail
    xor rdx, rdx
    mov rcx, VE_LOOKUP_ROW_BYTES
    div rcx
    test rdx, rdx
    jnz fail
    cmp rax, D24_LAYER_COUNT
    jg fail
    mov [ve_lookup_rows], rax
    mov rdi, r12
    lea rsi, [ve_lookup_buf]
    mov rdx, [ve_lookup_rows]
    imul rdx, VE_LOOKUP_ROW_BYTES
    xor rcx, rcx
    call sys_pread
    mov rdx, [ve_lookup_rows]
    imul rdx, VE_LOOKUP_ROW_BYTES
    cmp rax, rdx
    jne fail
    mov rdi, r12
    call sys_close
    mov byte [ve_active], 1
.value_stream_layers:
    xor r12, r12
.layer_loop:
    cmp r12, D24_LAYER_COUNT
    jge .done
    mov rax, r12
    imul rax, MANIFEST_ENTRY_BYTES
    lea rdi, [manifest_buf + MANIFEST_HEADER_BYTES + MANIFEST_FIXED_ENTRIES * MANIFEST_ENTRY_BYTES]
    add rdi, rax
    cmp byte [rdi], 0
    je .next_layer
    mov rsi, r12
    imul rsi, layer3_value_stream_seed_in_size
    mov rax, [value_stream_carried_seed_ptr]
    add rsi, rax
    mov rdx, layer3_value_stream_seed_in_size
    push rsi
    call load_file_exact
    pop rsi
    mov [value_stream_seed_layer_table + r12 * 8], rsi
.next_layer:
    inc r12
    jmp .layer_loop
.done:
    pop r14
    pop r13
    pop r12
    ret

load_dataloader_manifest:
    push r12
    push r13
    push r14
    mov byte [dl_active], 0
    mov rdi, dataloader_manifest_file
    mov rsi, O_RDONLY
    xor rdx, rdx
.open_manifest:
    call sys_open
    cmp rax, -4
    je .open_manifest
    cmp rax, -2                         ; only ENOENT selects legacy fixtures
    je .done
    test rax, rax
    js fail
    mov r12, rax
    lea r13, [dl_manifest_buf]
    mov r14, DL_MANIFEST_BYTES
.fill:
    mov rdi, r12
    mov rsi, r13
    mov rdx, r14
    call sys_read
    cmp rax, -4
    je .fill
    test rax, rax
    jle fail
    add r13, rax
    sub r14, rax
    jnz .fill
.probe:
    mov rdi, r12
    lea rsi, [manifest_read_probe]
    mov rdx, 1
    call sys_read
    cmp rax, -4
    je .probe
    test rax, rax
    jne fail
    mov rdi, r12
    call sys_close
    test rax, rax
    js fail
    mov rax, [dl_manifest_buf]
    cmp rax, [dl_manifest_magic_ref]
    jne fail
    mov rcx, [dl_manifest_buf + 8]
    ; vocab_row is a diagnostic row INDEX, not a vocabulary count. The table
    ; shape gives the actual vocabulary: source_values / model_dim.
    cmp qword [value_stream_in + VALUE_STREAM_MODEL_DIM * 8], D24_HIDDEN_DIM
    jne fail
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_VALUES * 8]
    xor edx, edx
    div qword [value_stream_in + VALUE_STREAM_MODEL_DIM * 8]
    test rdx, rdx
    jnz fail
    cmp rcx, rax
    jne fail
    cmp rcx, LM_HEAD_BOUND_VOCAB
    ja fail
    mov [dl_vocab_size], rcx
    mov rax, [dl_manifest_buf + 16]
    test rax, rax
    jle fail
    cmp rax, DL_WINDOW_MAX
    ja fail
    mov [dl_window_size], rax
    mov [dl_window_len], rax             ; compatibility/diagnostic metadata only
    mov rax, [dl_manifest_buf + 24]
    test rax, rax
    jle fail
    mov [dl_stride], rax
    mov rax, [dl_manifest_buf + 32]
    test rax, rax
    js fail
    mov [dl_cursor], rax
    lea rdi, [dl_shards]
    lea rsi, [dl_manifest_buf + DL_MANIFEST_SHARD_PATH_OFFSET]
    mov rdx, [dl_manifest_buf + 40]
    call token_shards_open
    test rax, rax
    jnz fail
    mov rax, [dl_shards + TS_TOTAL]
    mov [dl_stream_len], rax

    ; An explicit resume restores the cursor from its atomic bundle.
%ifdef FUSE_KLOOP
    cmp qword [training_requested], 0
    jne .cursor_ready
%endif
    ; A prior successful invocation's cursor overrides the launch cursor.
    mov rdi, dataloader_cursor_file
    mov rsi, O_RDONLY
    xor rdx, rdx
.open_cursor:
    call sys_open
    cmp rax, -4
    je .open_cursor
    cmp rax, -2
    je .cursor_ready
    test rax, rax
    js fail
    mov r12, rax
    lea r13, [dl_cursor_buf]
    mov r14, DL_CURSOR_BYTES
.read_cursor:
    mov rdi, r12
    mov rsi, r13
    mov rdx, r14
    call sys_read
    cmp rax, -4
    je .read_cursor
    test rax, rax
    jle fail
    add r13, rax
    sub r14, rax
    jnz .read_cursor
.cursor_probe:
    mov rdi, r12
    lea rsi, [manifest_read_probe]
    mov rdx, 1
    call sys_read
    cmp rax, -4
    je .cursor_probe
    test rax, rax
    jnz fail
    mov rdi, r12
    call sys_close
    test rax, rax
    js fail
    mov rax, [dl_cursor_buf]
    cmp rax, [dl_cursor_magic_ref]
    jne fail
    mov rax, [dl_cursor_buf + 32]
    cmp rax, [dl_stream_len]
    jne fail                           ; reject a cursor from a different shard set
    mov rax, [dl_cursor_buf + 8]
    test rax, rax
    js fail
    mov [dl_cursor], rax
.cursor_ready:
    mov rax, [dl_cursor]
    xor rdx, rdx
    div qword [dl_stream_len]
    mov [dl_cursor], rdx
    mov byte [dl_active], 1
.done:
    pop r14
    pop r13
    pop r12
    ret

; reads each bounded-window token's row from the value-embedding table for
; every lookup-plan layer and repoints the value-stream seed table at the
; gathered rows; runs before every forward pass because generation replays
; change the window
; shared launch tail: pushes the standard cuda_launch_kernel stack args with
; kernel_args as the parameter block; grid/block regs set by the caller
%macro DEC_LAUNCH_TAIL 0
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
%endmacro

; M=1 matmul_transb: C[1,N] = A[1,K] @ B[N,K]^T with pointers/dims staged in
; dec_mm_a/b/c (device pointer values) and dec_mm_k/dec_mm_n
dec_matmul:
    cmp byte [gen_bf16], 0
    jne .bf16
    lea rax, [dec_mm_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_mm_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_mm_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_one_dd]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_mm_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dec_mm_n]
    mov [kernel_args + 5 * 8], rax
    mov esi, [dec_mm_n]
    add rsi, 3
    shr rsi, 2
    mov rdi, [cu_func_matmul_transb_row]
    mov rdx, 1
    mov rcx, 1
    mov r8, 128
    mov r9, 1
    DEC_LAUNCH_TAIL
    ret
.bf16:
    ; round the f32 activation row to bf16 scratch, then run the bf16-weight
    ; matmul; weights were rounded once at upload
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_ABF16
    mov [dec_ptr_d], rax
    lea rax, [dec_mm_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_d]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_mm_k]
    mov [kernel_args + 2 * 8], rax
    mov esi, [dec_mm_k]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    lea rax, [dec_ptr_d]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_mm_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_mm_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_one_dd]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_mm_k]
    mov [kernel_args + 4 * 8], rax
    lea rax, [dec_mm_n]
    mov [kernel_args + 5 * 8], rax
    mov esi, [dec_mm_n]
    add rsi, 15
    shr rsi, 4
    mov rdi, [cu_func_matmul_transb_bf16]
    mov rdx, 1
    mov rcx, 1
    mov r8, 16
    mov r9, 16
    DEC_LAUNCH_TAIL
    ret

; rmsnorm over one row: dec_ptr_a -> dec_ptr_b, eps pointer in rax on entry
dec_rmsnorm_row:
    mov [kernel_args + 4 * 8], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_one_dd]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_rmsnorm]
    mov rsi, 1
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    SELECT_F32_NORM_WARP_ROWS 2, 3, cu_func_rmsnorm_warp_rows
    mov r9, 1
    DEC_LAUNCH_TAIL
    ret

; Stage one token-dependent VE row on the host: r12 = layer idx. With the VE manifest
; active the token's table row is read by id; otherwise the layer's default
; stream fixture is indexed by absolute position, matching the full-width
; forward's per-row semantics
dec_stage_ve_row:
    push rbx
    push r13
    push r14
    push r15
    cmp byte [ve_active], 0
    jne .table_gather
    LOAD_VALUE_STREAM_SEED_RSI_FOR_LAYER r12
    mov rax, [dec_pos]
    imul rax, DEC_ROW_BYTES
    add rsi, rax
    mov rax, r12
    imul rax, DEC_ROW_BYTES
    lea rdi, [dec_host_inputs + 2 * DEC_ROW_BYTES]
    add rdi, rax
    mov ecx, DEC_ROW_BYTES
    cld
    rep movsb
    jmp .gathered
.table_gather:
    xor rbx, rbx
.scan:
    cmp rbx, [ve_lookup_rows]
    jge fail
    mov r13, rbx
    imul r13, VE_LOOKUP_ROW_BYTES
    cmp r12, [ve_lookup_buf + r13 + VE_LOOKUP_LAYER_IDX * 8]
    je .found
    inc rbx
    jmp .scan
.found:
    mov rax, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    cmp rax, D24_HIDDEN_DIM
    jne fail
    mov rax, [dec_token]
    cmp rax, [ve_lookup_buf + r13 + VE_LOOKUP_VOCAB_ROWS * 8]
    jae fail
    imul rax, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    add rax, [ve_lookup_buf + r13 + VE_LOOKUP_TABLE_FLOAT_OFFSET * 8]
    shl rax, 2
    mov rcx, rax
    mov rdi, [ve_table_fd]
    mov rax, r12
    imul rax, DEC_ROW_BYTES
    lea rsi, [dec_host_inputs + 2 * DEC_ROW_BYTES]
    add rsi, rax
    mov rdx, DEC_ROW_BYTES
    call sys_pread
    cmp rax, DEC_ROW_BYTES
    jne fail
.gathered:
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

; one decode forward step: token [dec_token] at position [dec_pos] through
; all layers with resident weights and per-layer KV caches; produces host
; logits in the sampler's row when [dec_want_logits] is set
dec_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; Stage both WTE rows and every VE input before launching this token's
    ; layers. A single upload orders them after the previous token without
    ; forcing another host synchronization between the GPU layers.
    mov rax, [dec_token]
    imul rax, DEC_ROW_BYTES
    add rax, [wte_active_seed_ptr]
    mov r15, rax
    lea rdi, [dec_host_inputs]
    mov rsi, r15
    mov ecx, DEC_ROW_BYTES
    cld
    rep movsb
    lea rdi, [dec_host_inputs + DEC_ROW_BYTES]
    mov rsi, r15
    mov ecx, DEC_ROW_BYTES
    rep movsb
    xor r12d, r12d
.stage_inputs:
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .next_input
    call dec_stage_ve_row
.next_input:
    inc r12
    cmp r12, D24_LAYER_COUNT
    jb .stage_inputs
    mov rdi, [d_dec_rows]
    add rdi, DEC_ROWS_INPUT_BATCH
    lea rsi, [dec_host_inputs]
    mov rdx, DEC_INPUT_BYTES
    call cuda_memcpy_htod
    mov rax, [dec_pos]
    inc rax
    mov [dec_ctx], rax
    xor r12, r12
.layer_loop:
    cmp r12, D24_LAYER_COUNT
    jge .layers_done
    mov r13, r12
    imul r13, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r14, r12
    imul r14, DEC_LAYER_WEIGHT_STRIDE
    add r14, [d_dec_weights]
    test r12, r12
    jnz .ln1_ready
    ; layer 0 normalizes the embedding; later layers get ln1 from the blend
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_CUR
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN1
    mov [dec_ptr_b], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_NORM_EPSILON_F32_BITS * 8]
    call dec_rmsnorm_row
.ln1_ready:
    ; q, k, v projections
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN1
    mov [dec_mm_a], rax
    mov dword [dec_mm_k], D24_HIDDEN_DIM
    mov dword [dec_mm_n], D24_HIDDEN_DIM
    mov [dec_mm_b], r14
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_Q
    mov [dec_mm_c], rax
    cmp byte [gen_bf16], 0
    jne .qkv_bf16
    ; F32 resident Q/K/V matrices and output rows are contiguous. The same
    ; row kernel computes all three projections in one launch with identical
    ; per-output dot products. BF16 blocks retain their original padded layout.
    mov dword [dec_mm_n], 3 * D24_HIDDEN_DIM
    call dec_matmul
    jmp .qkv_ready
.qkv_bf16:
    call dec_matmul
    lea rax, [r14 + DEC_SQ_BYTES]
    mov [dec_mm_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_K
    mov [dec_mm_c], rax
    call dec_matmul
    lea rax, [r14 + 2 * DEC_SQ_BYTES]
    mov [dec_mm_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_V
    mov [dec_mm_c], rax
    call dec_matmul
.qkv_ready:
    ; rotary + qk norm at this absolute position: offset the trig tables
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_DIM * 8]
    imul rax, [dec_pos]
    shl rax, 2
    mov rbx, [d_rotary_cos]
    add rbx, rax
    mov [dec_cos_ptr], rbx
    mov rbx, [d_rotary_sin]
    add rbx, rax
    mov [dec_sin_ptr], rbx
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_Q
    mov [dec_ptr_a], rax
    call dec_rotary_pair
    ; value-embedding gate mix
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .ve_done
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN1
    mov [dec_ptr_a], rax
    lea rax, [r14 + DEC_STAGE6_OFF]
    mov [dec_ptr_b], rax
    mov rax, r12
    imul rax, DEC_ROW_BYTES
    add rax, DEC_ROWS_VE_BATCH
    add rax, [d_dec_rows]
    mov [dec_ptr_c], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_V
    mov [dec_ptr_d], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_ptr_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_ptr_d]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_one_dd]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_CHANNELS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_VALUE_GATE_SCALE_F32_BITS * 8]
    mov [kernel_args + 8 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 9 * 8], rax
    mov rdi, [cu_func_value_residual_f32]
    mov rsi, DEC_ROW_THREAD_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
.ve_done:
    ; append this position's K/V and decode attention over the cache
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_K
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_V
    mov [dec_ptr_b], rax
    mov rax, r12
    imul rax, 2 * DEC_KV_LAYER_BYTES
    add rax, [d_dec_kv]
    mov [dec_ptr_c], rax
    add rax, DEC_KV_LAYER_BYTES
    mov [dec_ptr_d], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_ptr_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_ptr_d]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_pos]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 7 * 8], rax
    mov rdi, [cu_func_kv_cache_append]
    mov rsi, DEC_ROW_THREAD_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_Q
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_ATTN
    mov [dec_ptr_b], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_c]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_ptr_d]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_ctx]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_SCORE_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_kv_cache_decode]
    mov rsi, DEC_ROW_THREAD_BLOCKS
    mov r8, 256
    ; One CTA per complete head64, with ordered arithmetic and bounded shared
    ; score storage. Other geometries and short prefixes retain the generic path.
    cmp qword [dec_ctx], 128
    jb .decode_attention_ready
    cmp qword [dec_ctx], 2048
    ja .decode_attention_ready
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8], 64
    jne .decode_attention_ready
    mov rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    shl rax, 6
    cmp rax, D24_HIDDEN_DIM
    jne .decode_attention_ready
    mov rdi, [cu_func_kv_cache_decode_tiled64]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov r8, 64
.decode_attention_ready:
    mov rdx, 1
    mov rcx, 1
    mov r9, 1
    DEC_LAUNCH_TAIL
    ; attention projection and first residual
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_ATTN
    mov [dec_mm_a], rax
    lea rax, [r14 + 3 * DEC_SQ_BYTES]
    mov [dec_mm_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_PROJ
    mov [dec_mm_c], rax
    mov dword [dec_mm_k], D24_HIDDEN_DIM
    mov dword [dec_mm_n], D24_HIDDEN_DIM
    call dec_matmul
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_CUR
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_PROJ
    mov [dec_ptr_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES1
    mov [dec_ptr_c], rax
    call dec_residual_add
    ; mlp block
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES1
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN2
    mov [dec_ptr_b], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_MLP_NORM_EPSILON_F32_BITS * 8]
    call dec_rmsnorm_row
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN2
    mov [dec_mm_a], rax
    lea rax, [r14 + DEC_STAGE4_OFF]
    mov [dec_mm_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_FC
    mov [dec_mm_c], rax
    mov dword [dec_mm_k], D24_HIDDEN_DIM
    mov dword [dec_mm_n], 4 * D24_HIDDEN_DIM
    call dec_matmul
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_FC
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_ACT
    mov [dec_ptr_b], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_mlp_dim_dd]
    mov [kernel_args + 2 * 8], rax
    mov rdi, [cu_func_relu_squared]
    mov rsi, (4 * D24_HIDDEN_DIM + 255) / 256
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_ACT
    mov [dec_mm_a], rax
    lea rax, [r14 + DEC_STAGE5_OFF]
    mov [dec_mm_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_MLP
    mov [dec_mm_c], rax
    mov dword [dec_mm_k], 4 * D24_HIDDEN_DIM
    mov dword [dec_mm_n], D24_HIDDEN_DIM
    call dec_matmul
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES1
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_MLP
    mov [dec_ptr_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES2
    mov [dec_ptr_c], rax
    call dec_residual_add
    ; interlayer transition: blend with x0 and pre-normalize the next ln1
    cmp qword [layer_forward_plan_in + r13 + FORWARD_PLAN_HAS_SUCCESSOR * 8], 0
    je .no_transition
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES2
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_X0
    mov [dec_ptr_b], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_CUR
    mov [dec_ptr_c], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_dec_resid_lambda]
    mov [kernel_args + 2 * 8], rax
    lea rax, [d_dec_x0_lambda]
    mov [kernel_args + 3 * 8], rax
    lea rax, [dec_ptr_c]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_SCALAR_INDEX * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 6 * 8], rax
    mov rdi, [cu_func_interlayer_blend]
    mov rsi, DEC_ROW_THREAD_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_CUR
    mov [dec_ptr_a], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_LN1
    mov [dec_ptr_b], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_TRANSITION_NORM_EPSILON_F32_BITS * 8]
    call dec_rmsnorm_row
.no_transition:
    inc r12
    jmp .layer_loop
.layers_done:
    cmp byte [dec_want_logits], 0
    je .no_logits
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_RES2
    mov [dec_mm_a], rax
    mov rax, [d_lm_head_weight]
    cmp byte [gen_bf16], 0
    je .lm_weight_ready
    mov rax, [d_dec_lm_bf16]
.lm_weight_ready:
    mov [dec_mm_b], rax
    mov rax, [d_lm_head_logits]
    mov [dec_mm_c], rax
    mov dword [dec_mm_k], D24_HIDDEN_DIM
    mov dword [dec_mm_n], LM_HEAD_BOUND_VOCAB
    call dec_matmul
    call cuda_ctx_synchronize
    ; land the row where the shared sampler reads it
    mov rdi, [lm_head_logit_out_ptr]
    add rdi, (D24_BOUNDED_TOKEN_ROWS - 1) * LM_HEAD_BOUND_VOCAB * 4
    mov rsi, [d_lm_head_logits]
    mov rdx, LM_HEAD_BOUND_VOCAB * 4
    call cuda_memcpy_dtoh
    jmp .step_done
.no_logits:
    call cuda_ctx_synchronize
.step_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Rotate and normalize the Q/K rows together with the existing paired
; kernel. Both use the same absolute-position trig pointers; each head's
; arithmetic and reduction stay independent. r13 = plan row byte offset.
dec_rotary_pair:
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_cos_ptr]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_sin_ptr]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_one_dd]
    mov [kernel_args + 3 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [kernel_args + 4 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov [kernel_args + 5 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_EPSILON_F32_BITS * 8]
    mov [kernel_args + 6 * 8], rax
    lea rax, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_SCALE_F32_BITS * 8]
    mov [kernel_args + 7 * 8], rax
    mov rax, [d_dec_rows]
    add rax, DEC_ROWS_K
    mov [dec_ptr_b], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 8 * 8], rax
    mov rdi, [cu_func_rotary_qk_pair]
    mov rsi, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov rdx, 2
    mov rcx, 1
    mov r8, [layer_forward_plan_in + r13 + FORWARD_PLAN_ROTARY_HEAD_DIM * 8]
    mov r9, 1
    DEC_LAUNCH_TAIL
    ret

; res_c = res_a + res_b over one hidden row (dec_ptr_a/b/c)
dec_residual_add:
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_ptr_c]
    mov [kernel_args + 2 * 8], rax
    lea rax, [dec_dim_dd]
    mov [kernel_args + 3 * 8], rax
    mov rdi, [cu_func_residual_add]
    mov rsi, DEC_ROW_THREAD_BLOCKS
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    ret

; incremental KV-cache decode generation: upload resident weights once from
; the frontier parameter stream, prefill the prompt through the single-token
; pipeline, then generate max_new tokens at one single-row forward each
kv_decode_generate:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rdi, [d_dec_weights]
    mov rsi, D24_LAYER_COUNT * DEC_LAYER_WEIGHT_STRIDE
    call cuda_mem_alloc
    cmp qword [d_dec_weights], 0
    je fail
    lea rdi, [d_dec_kv]
    mov rsi, D24_LAYER_COUNT * 2 * DEC_KV_LAYER_BYTES
    call cuda_mem_alloc
    cmp qword [d_dec_kv], 0
    je fail
    lea rdi, [d_dec_rows]
    mov rsi, DEC_ROWS_TOTAL
    call cuda_mem_alloc
    cmp qword [d_dec_rows], 0
    je fail
    lea rdi, [d_dec_resid_lambda]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_dec_resid_lambda], 0
    je fail
    lea rdi, [d_dec_x0_lambda]
    mov rsi, D24_LAYER_SCALAR_BYTES
    call cuda_mem_alloc
    cmp qword [d_dec_x0_lambda], 0
    je fail
    mov rdi, [d_dec_resid_lambda]
    lea rsi, [resid_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_dec_x0_lambda]
    lea rsi, [x0_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
    cmp byte [gen_bf16], 0
    je .bf16_setup_done
    ; bf16 staging buffer plus a rounded copy of the lm-head weights; the
    ; resident matmul blocks keep their f32-scale offsets with the bf16
    ; payload in the first half of each block
    ; ponytail: half of each resident weight block idles in bf16 mode;
    ; pack offsets when VRAM matters
    lea rdi, [d_dec_stage]
    mov rsi, 4 * DEC_SQ_BYTES
    call cuda_mem_alloc
    cmp qword [d_dec_stage], 0
    je fail
    lea rdi, [d_dec_lm_bf16]
    mov rsi, LM_HEAD_WEIGHT_BYTES / 2
    call cuda_mem_alloc
    cmp qword [d_dec_lm_bf16], 0
    je fail
    mov rax, [d_lm_head_weight]
    mov [dec_ptr_a], rax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_dec_lm_bf16]
    mov [kernel_args + 1 * 8], rax
    mov dword [dec_mm_n], (LM_HEAD_WEIGHT_BYTES / 4) & 0xffffffff
    lea rax, [dec_mm_n]
    mov [kernel_args + 2 * 8], rax
    mov rsi, LM_HEAD_WEIGHT_BYTES / 4
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
.bf16_setup_done:
    ; resident weights: replay the frontier parameter stream into the
    ; per-layer blocks (the fd and staging buffer are frontier-scope and
    ; still live at the generation hook)
    xor r12, r12
.weight_row_loop:
    cmp r12, FRONTIER_PARAMETER_STREAM_ROWS
    jge .weights_resident
    mov r13, r12
    imul r13, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rbx, [frontier_parameter_stream_in + r13 + FRONTIER_STREAM_LAYER_IDX * 8]
    cmp rbx, D24_LAYER_COUNT
    jae fail
    mov r14, [frontier_parameter_stream_in + r13 + FRONTIER_STREAM_STAGE_ID * 8]
    mov r15, [frontier_parameter_stream_in + r13 + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    cmp r14, 4
    jae .stage_wide
    mov rax, r14
    imul rax, DEC_SQ_BYTES
    cmp r15, DEC_SQ_BYTES
    jne fail
    jmp .stage_offset_ready
.stage_wide:
    cmp r14, 4
    jne .stage_proj
    mov rax, DEC_STAGE4_OFF
    cmp r15, 4 * DEC_SQ_BYTES
    jne fail
    jmp .stage_offset_ready
.stage_proj:
    cmp r14, 5
    jne .stage_gate
    mov rax, DEC_STAGE5_OFF
    cmp r15, 4 * DEC_SQ_BYTES
    jne fail
    jmp .stage_offset_ready
.stage_gate:
    cmp r14, 6
    jne fail
    mov rax, DEC_STAGE6_OFF
    cmp r15, 4096
    ja fail
.stage_offset_ready:
    imul rbx, DEC_LAYER_WEIGHT_STRIDE
    add rbx, rax
    add rbx, [d_dec_weights]
    mov rdi, [frontier_stream_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, r15
    mov rcx, [frontier_parameter_stream_in + r13 + FRONTIER_STREAM_SOURCE_BYTE_OFFSET * 8]
    call sys_pread
    cmp rax, r15
    jne fail
    cmp byte [gen_bf16], 0
    je .upload_f32
    cmp r14, 6
    je .upload_f32              ; the gate weights feed a f32 kernel
    ; round matmul weights to bf16 in place at the block's base offset
    mov rdi, [d_dec_stage]
    mov rsi, [frontier_stream_host]
    mov rdx, r15
    call cuda_memcpy_htod
    mov rax, [d_dec_stage]
    mov [dec_ptr_a], rax
    mov [dec_ptr_b], rbx
    mov rax, r15
    shr rax, 2
    mov [dec_mm_n], eax
    lea rax, [dec_ptr_a]
    mov [kernel_args + 0 * 8], rax
    lea rax, [dec_ptr_b]
    mov [kernel_args + 1 * 8], rax
    lea rax, [dec_mm_n]
    mov [kernel_args + 2 * 8], rax
    mov rsi, r15
    shr rsi, 2
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_f32_to_bf16]
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
    DEC_LAUNCH_TAIL
    ; default-stream ordering serializes the next staging copy behind this
    ; conversion, so no per-row sync is needed
    jmp .upload_next
.upload_f32:
    mov rdi, rbx
    mov rsi, [frontier_stream_host]
    mov rdx, r15
    call cuda_memcpy_htod
.upload_next:
    inc r12
    jmp .weight_row_loop
.weights_resident:
    ; unified prefill + decode loop over absolute positions
    mov qword [dec_pos], 0
.position_loop:
    mov rax, [dec_pos]
    cmp rax, [gen_prompt_len]
    jge .use_generated
    ; prompt tokens sit right-aligned in the captured window
    mov rbx, D24_BOUNDED_TOKEN_ROWS
    sub rbx, [gen_prompt_len]
    add rbx, rax
    mov ebx, [gen_window_buf + rbx * 4]
    mov [dec_token], rbx
    jmp .token_ready
.use_generated:
    mov rbx, [gen_last_token]
    mov [dec_token], rbx
.token_ready:
    ; logits are needed from the last prompt position onward
    mov rbx, [gen_prompt_len]
    dec rbx
    cmp rax, rbx
    setge al
    mov [dec_want_logits], al
    call dec_forward_token
    mov rax, [dec_pos]
    inc qword [dec_pos]
    mov rbx, [gen_prompt_len]
    dec rbx
    cmp rax, rbx
    jl .position_loop
    ; shared sampler: records the token and this step's logits row; in
    ; decode mode it returns immediately instead of preparing a replay
    call generation_step
    test rax, rax
    jz .position_loop
    FREE_DEVICE_PTR d_dec_weights
    FREE_DEVICE_PTR d_dec_kv
    FREE_DEVICE_PTR d_dec_rows
    FREE_DEVICE_PTR d_dec_resid_lambda
    FREE_DEVICE_PTR d_dec_x0_lambda
    cmp byte [gen_bf16], 0
    je .bf16_freed
    FREE_DEVICE_PTR d_dec_stage
    FREE_DEVICE_PTR d_dec_lm_bf16
.bf16_freed:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

gather_value_embedding_rows:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r12, r12
.layer_loop:
    cmp r12, [ve_lookup_rows]
    jge .done
    mov r13, r12
    imul r13, VE_LOOKUP_ROW_BYTES
    mov r14, [ve_lookup_buf + r13 + VE_LOOKUP_LAYER_IDX * 8]
    test r14, r14
    js fail
    cmp r14, D24_LAYER_COUNT
    jge fail
    mov rax, [ve_lookup_buf + r13 + VE_LOOKUP_STREAM_VALUES * 8]
    shl rax, 2
    cmp rax, layer3_value_stream_seed_in_size
    jne fail
    mov rax, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    imul rax, D24_BOUNDED_TOKEN_ROWS
    cmp rax, [ve_lookup_buf + r13 + VE_LOOKUP_STREAM_VALUES * 8]
    jne fail
    mov r15, r14
    imul r15, layer3_value_stream_seed_in_size
    mov rax, [value_stream_carried_seed_ptr]
    add r15, rax
    xor rbx, rbx
.token_loop:
    cmp rbx, D24_BOUNDED_TOKEN_ROWS
    jge .layer_gathered
    mov eax, [gen_window_buf + rbx * 4]
    cmp rax, [ve_lookup_buf + r13 + VE_LOOKUP_VOCAB_ROWS * 8]
    jae fail
    imul rax, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    add rax, [ve_lookup_buf + r13 + VE_LOOKUP_TABLE_FLOAT_OFFSET * 8]
    shl rax, 2
    mov rcx, rax
    mov rdi, [ve_table_fd]
    mov rsi, rbx
    imul rsi, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    shl rsi, 2
    add rsi, r15
    mov rdx, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    shl rdx, 2
%ifdef FUSE_KLOOP
    call training_read_adamw
%else
    call sys_pread
%endif
    mov rdx, [ve_lookup_buf + r13 + VE_LOOKUP_ROW_DIM * 8]
    shl rdx, 2
    cmp rax, rdx
    jne fail
    inc rbx
    jmp .token_loop
.layer_gathered:
    mov [value_stream_seed_layer_table + r14 * 8], r15
%ifdef FUSE_RACE
    ; Race forwards read the resident table, not this host pointer. Refresh it
    ; for the first native training step and every checkpoint-backed replay.
    push r12
    push r13
    push r14
    push r15
    mov rdi, r14
    imul rdi, layer3_value_stream_seed_in_size
    add rdi, [d_value_stream_seed_table]
    mov rsi, r15
    mov rdx, layer3_value_stream_seed_in_size
    call cuda_memcpy_htod
    pop r15
    pop r14
    pop r13
    pop r12
%endif
    ; the layer3 value-residual reference path reads its fixture buffer
    ; directly, so keep it coherent with the gathered rows
    cmp r14, [layer3_value_residual_in + VR_LAYER_IDX * 8]
    jne .next_layer
    mov rsi, r15
    lea rdi, [layer3_value_stream_seed_in]
    mov rcx, layer3_value_stream_seed_in_size / 4
    rep movsd
.next_layer:
    inc r12
    jmp .layer_loop
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

load_generation_manifest:
%ifdef FUSE_KLOOP
    cmp qword [training_requested], 0
    je .training_generation_default
    ret
.training_generation_default:
%endif
    push r12
    mov byte [gen_active], 0
    mov byte [gen_replay], 0
    mov rdi, generation_manifest_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js .done ; no generation manifest: single-pass invocation
%ifdef D24_BATCHED_TRAINING
    ; Inference uses a separately prepared batch-one profile of these weights.
    mov rdi, rax
    call sys_close
    jmp fail
%endif
    mov r12, rax
    mov rdi, rax
    lea rsi, [gen_manifest_buf]
    mov rdx, GEN_MANIFEST_BYTES
    xor rcx, rcx
    call sys_pread
    cmp rax, GEN_MANIFEST_BYTES
    jne fail
    mov rdi, r12
    call sys_close
    mov rax, [gen_manifest_buf]
    cmp rax, [gen_manifest_magic_ref]
    jne fail
    mov rax, [gen_manifest_buf + 8]
    test rax, rax
    jle fail
    cmp rax, GEN_MAX_TOKENS
    jg fail
    mov [gen_max_new], rax
    mov rax, [gen_manifest_buf + 16]
    test rax, rax
    jle fail
    cmp rax, LM_HEAD_BOUND_VOCAB
    jg fail
    mov [gen_argmax_vocab], rax
    mov rax, [gen_manifest_buf + 24]
    test rax, rax
    jle fail
    cmp rax, GEN_TOP_K_MAX
    jg fail
    mov [gen_top_k], rax
    mov eax, [gen_manifest_buf + 32]
    mov [gen_temperature], eax
    mov rax, [gen_manifest_buf + 40]
    test rax, rax
    jnz .rng_seeded
    mov rax, 0x9e3779b97f4a7c15 ; xorshift state must be nonzero
.rng_seeded:
    mov [gen_rng_state], rax
    mov rax, [gen_manifest_buf + 48]
    mov rbx, rax
    and rax, 1
    mov [gen_sample], al
    test al, al
    jnz .selection_mode_ok
    cmp qword [gen_manifest_buf + 24], 1
    jne fail ; greedy selection uses top_k == 1
.selection_mode_ok:
    ; flags bit1 selects incremental KV-cache decode: the prompt is prefilled
    ; through the single-token pipeline and each new token costs one
    ; single-row forward instead of a full-window replay
    mov rax, rbx
    shr rax, 2
    and rax, 1
    mov [gen_bf16], al
    shr rbx, 1
    and rbx, 1
    mov [gen_decode], bl
    ; bf16 decode is a decode-mode refinement
    test al, al
    jz .bf16_mode_ok
    test bl, bl
    jz fail
.bf16_mode_ok:
    ; Both replay and incremental decode carry the actual prompt length.
    ; Legacy replay manifests used zero to mean a full existing window.
    mov rax, [gen_manifest_buf + 56]
    test rax, rax
    js fail
    jnz .prompt_length_present
    test bl, bl
    jnz fail
    mov rax, D24_BOUNDED_TOKEN_ROWS
.prompt_length_present:
    cmp rax, D24_BOUNDED_TOKEN_ROWS
    jg fail
    mov [gen_prompt_len], rax
    test bl, bl
    jz .decode_mode_ok
    add rax, [gen_max_new]
    cmp rax, D24_BOUNDED_TOKEN_ROWS
    jg fail ; growing context is capped by the window (no ring buffer yet)
.decode_mode_ok:
    mov qword [gen_count], 0
    mov rdi, generation_logits_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [gen_logits_fd], rax
    mov byte [gen_active], 1
.done:
    pop r12
    ret

; scalar exp via x87: st0 = exp(st0) on entry/exit through memory operand
; rdi = pointer to f32 input, result stored back to [rdi]
gen_exp_f32:
    ; Finite logits can still overflow the max shift or temperature division
    ; to -Inf. Its softmax weight is zero; x87 range reduction would form
    ; (-Inf)-(-Inf), producing NaN and poisoning the sampler's CDF instead.
    cmp dword [rdi], 0xff800000
    jne .finite
    mov dword [rdi], 0
    ret
.finite:
    fld dword [rdi]
    fldl2e
    fmulp                       ; x * log2(e)
    fld st0
    frndint                     ; st0 = n, st1 = x*log2e
    fsub st1, st0               ; st1 = frac
    fxch st1
    f2xm1                       ; 2^frac - 1
    fld1
    faddp                       ; 2^frac
    fscale                      ; 2^frac * 2^n
    fstp dword [rdi]
    fstp st0
    ret

; xorshift64* -> xmm0 = uniform f32 in [0, 1)
gen_uniform:
    mov rax, [gen_rng_state]
    mov rcx, rax
    shr rcx, 12
    xor rax, rcx
    mov rcx, rax
    shl rcx, 25
    xor rax, rcx
    mov rcx, rax
    shr rcx, 27
    xor rax, rcx
    mov [gen_rng_state], rax
    mov rcx, 0x2545f4914f6cdd1d
    imul rax, rcx
    shr rax, 40                 ; top 24 bits
    cvtsi2ss xmm0, eax
    mulss xmm0, [gen_uniform_scale]
    ret

; called after each LM head pass in generation mode; returns rax = 0 to
; replay the forward with the slid window, rax = 1 when generation is done
generation_step:
    ; Replay and decode share this final-row sampler. Check BEFORE argmax/top-k
    ; comparisons can silently choose a token from NaN/Inf model outputs.
    mov rdi, [lm_head_logit_out_ptr]
    add rdi, (D24_BOUNDED_TOKEN_ROWS - 1) * LM_HEAD_BOUND_VOCAB * 4
    mov rsi, LM_HEAD_BOUND_VOCAB
    call f32_logits
    test eax, eax
    jnz fail
    mov rsi, [lm_head_logit_out_ptr]
    add rsi, (D24_BOUNDED_TOKEN_ROWS - 1) * LM_HEAD_BOUND_VOCAB * 4
    ; top-k selection by repeated masked argmax over the real vocab; slot 0
    ; is the global argmax, so greedy is the k=1 special case of this loop
    xor r13, r13                ; selected slot count
.topk_slot_loop:
    cmp r13, [gen_top_k]
    jge .topk_done
    mov rax, -1
    xor rcx, rcx
.topk_scan_loop:
    cmp rcx, [gen_argmax_vocab]
    jge .topk_scan_done
    xor rdx, rdx
.topk_taken_loop:
    cmp rdx, r13
    jge .topk_not_taken
    cmp rcx, [gen_topk_idx + rdx * 8]
    je .topk_scan_next
    inc rdx
    jmp .topk_taken_loop
.topk_not_taken:
    cmp rax, -1
    je .topk_take
    movss xmm1, [rsi + rcx * 4]
    comiss xmm1, xmm0
    jbe .topk_scan_next
.topk_take:
    movss xmm0, [rsi + rcx * 4]
    mov rax, rcx
.topk_scan_next:
    inc rcx
    jmp .topk_scan_loop
.topk_scan_done:
    cmp rax, -1
    je fail
    mov [gen_topk_idx + r13 * 8], rax
    movss xmm0, [rsi + rax * 4]
    movss [gen_topk_logit + r13 * 4], xmm0
    inc r13
    jmp .topk_slot_loop
.topk_done:
    mov r12, [gen_topk_idx]     ; greedy default: the argmax slot
    cmp byte [gen_sample], 0
    je .selection_done
    ; stochastic selection: softmax over the k logits at temperature, then
    ; inverse-CDF walk with one xorshift64* uniform
    xor rcx, rcx
.weight_loop:
    cmp rcx, [gen_top_k]
    jge .weights_done
    movss xmm0, [gen_topk_logit + rcx * 4]
    subss xmm0, [gen_topk_logit] ; logits are <= slot-0 max, so exp <= 1
    divss xmm0, [gen_temperature]
    movss [gen_topk_weight + rcx * 4], xmm0
    push rcx
    lea rdi, [gen_topk_weight + rcx * 4]
    call gen_exp_f32
    pop rcx
    inc rcx
    jmp .weight_loop
.weights_done:
    xorps xmm2, xmm2            ; total weight
    xor rcx, rcx
.weight_sum_loop:
    cmp rcx, [gen_top_k]
    jge .weight_sum_done
    addss xmm2, [gen_topk_weight + rcx * 4]
    inc rcx
    jmp .weight_sum_loop
.weight_sum_done:
    call gen_uniform
    mulss xmm0, xmm2            ; threshold in [0, total)
    xorps xmm1, xmm1            ; running cumulative
    xor rcx, rcx
.cdf_walk_loop:
    cmp rcx, [gen_top_k]
    jge .cdf_walk_fallback
    addss xmm1, [gen_topk_weight + rcx * 4]
    comiss xmm1, xmm0
    ja .cdf_walk_hit
    inc rcx
    jmp .cdf_walk_loop
.cdf_walk_hit:
    mov r12, [gen_topk_idx + rcx * 8]
    jmp .selection_done
.cdf_walk_fallback:
    mov rcx, [gen_top_k]
    dec rcx
    mov r12, [gen_topk_idx + rcx * 8]
.selection_done:
    mov [gen_last_token], r12
    mov rax, [gen_count]
    mov [gen_tokens_out + rax * 8 + GEN_TOKENS_HEADER_BYTES], r12
    ; append this step's final-row logits for the Python verifier
    mov rdi, [gen_logits_fd]
    mov rsi, [lm_head_logit_out_ptr]
    add rsi, (D24_BOUNDED_TOKEN_ROWS - 1) * LM_HEAD_BOUND_VOCAB * 4
    mov rdx, LM_HEAD_BOUND_VOCAB * 4
    mov rcx, [gen_count]
    imul rcx, LM_HEAD_BOUND_VOCAB * 4
    call sys_pwrite
    cmp rax, LM_HEAD_BOUND_VOCAB * 4
    jne fail
    inc qword [gen_count]
    mov rax, [gen_count]
    cmp rax, [gen_max_new]
    jl .prepare_replay
    ; done: emit the generated token record
    mov rax, [gen_tokens_magic_ref]
    mov [gen_tokens_out], rax
    mov rax, [gen_count]
    mov [gen_tokens_out + 8], rax
    mov rdi, [gen_logits_fd]
    call sys_close
    mov rdi, generated_tokens_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov r13, rax
    mov rdi, rax
    lea rsi, [gen_tokens_out]
    mov rdx, [gen_count]
    shl rdx, 3
    add rdx, GEN_TOKENS_HEADER_BYTES
    call sys_write
    mov rcx, [gen_count]
    shl rcx, 3
    add rcx, GEN_TOKENS_HEADER_BYTES
    cmp rax, rcx
    jne fail
    mov rdi, r13
    call sys_close
    mov rax, 1
    ret
.prepare_replay:
    ; in decode mode the caller owns the token loop; no window slide or
    ; workspace rebinding is needed between tokens
    cmp byte [gen_decode], 0
    je .replay_window
    xor rax, rax
    ret
.replay_window:
    ; slide the bounded prompt window left and append the selected token,
    ; matching the right-aligned window the launcher materialized; positions
    ; past the window in the replayed host slice keep stale-but-valid tokens
    ; whose embedding rows the frontier never consumes
    xor rcx, rcx
.window_shift_loop:
    cmp rcx, D24_BOUNDED_TOKEN_ROWS - 1
    jge .window_shift_done
    mov eax, [gen_window_buf + rcx * 4 + 4]
    mov [gen_window_buf + rcx * 4], eax
    mov [microbatch_host + rcx * 4], eax
    inc rcx
    jmp .window_shift_loop
.window_shift_done:
    mov [gen_window_buf + (D24_BOUNDED_TOKEN_ROWS - 1) * 4], r12d
    mov [microbatch_host + (D24_BOUNDED_TOKEN_ROWS - 1) * 4], r12d
    call ensure_replay_workspace
    mov byte [gen_replay], 1
    xor rax, rax
    ret

; in-runtime mean cross-entropy loss over the window in lm_head_logit_out:
; loss_row = logsumexp(row) - logit[row, target]; the softmax spans the padded
; vocab exactly like the ce_grad kernel, and the targets are the window's real
; next-token ids staged in microbatch_host (slice token row + 1)
; rdi = f32 accumulator, rsi = f32 source, rcx = value count
adamw_grad_accumulate:
    test rcx, rcx
    jz .done
    ; A destination overlapping a later source element needs scalar ordering.
    cmp rdi, rsi
    jbe .vector
    lea rax, [rsi + rcx * 4]
    cmp rdi, rax
    jb .loop
.vector:
    cmp rcx, 16
    jb .tail
    movups xmm0, [rdi]
    movups xmm1, [rdi + 16]
    movups xmm2, [rdi + 32]
    movups xmm3, [rdi + 48]
    movups xmm4, [rsi]
    movups xmm5, [rsi + 16]
    movups xmm6, [rsi + 32]
    movups xmm7, [rsi + 48]
    addps xmm0, xmm4
    addps xmm1, xmm5
    addps xmm2, xmm6
    addps xmm3, xmm7
    movups [rdi], xmm0
    movups [rdi + 16], xmm1
    movups [rdi + 32], xmm2
    movups [rdi + 48], xmm3
    add rdi, 64
    add rsi, 64
    sub rcx, 16
    jmp .vector
.tail:
    test rcx, rcx
    jz .done
.loop:
    movss xmm0, [rdi]
    addss xmm0, [rsi]
    movss [rdi], xmm0
    add rdi, 4
    add rsi, 4
    dec rcx
    jnz .loop
.done:
    ret

; rdi = f32 buffer, rcx = value count, xmm1 = scale factor
adamw_grad_scale:
    test rcx, rcx
    jz .done
    movaps xmm4, xmm1
    shufps xmm4, xmm4, 0
.vector:
    cmp rcx, 16
    jb .tail
    movups xmm0, [rdi]
    movups xmm2, [rdi + 16]
    movups xmm3, [rdi + 32]
    movups xmm5, [rdi + 48]
    mulps xmm0, xmm4
    mulps xmm2, xmm4
    mulps xmm3, xmm4
    mulps xmm5, xmm4
    movups [rdi], xmm0
    movups [rdi + 16], xmm2
    movups [rdi + 32], xmm3
    movups [rdi + 48], xmm5
    add rdi, 64
    sub rcx, 16
    jmp .vector
.tail:
    test rcx, rcx
    jz .done
.loop:
    movss xmm0, [rdi]
    mulss xmm0, xmm1
    movss [rdi], xmm0
    add rdi, 4
    dec rcx
    jnz .loop
.done:
    ret

compute_ce_loss:
    push r12
    fldz                            ; total loss
    xor r12, r12                    ; row
.row_loop:
    cmp r12, D24_BOUNDED_TOKEN_ROWS
    jge .rows_done
    mov rax, r12
    imul rax, LM_HEAD_BOUND_VOCAB
    mov rsi, [lm_head_logit_out_ptr]
    lea rsi, [rsi + rax * 4]
    movss xmm0, [rsi]               ; running row max
    mov rcx, 1
.max_loop:
    cmp rcx, LM_HEAD_BOUND_VOCAB
    jge .max_done
    maxss xmm0, [rsi + rcx * 4]
    inc rcx
    jmp .max_loop
.max_done:
    movss [ce_loss_scratch], xmm0
    fldz                            ; row sum of exp(logit - max)
    xor rcx, rcx
.sum_loop:
    cmp rcx, LM_HEAD_BOUND_VOCAB
    jge .sum_done
    movss xmm1, [rsi + rcx * 4]
    subss xmm1, [ce_loss_scratch]
    movss [ce_loss_scratch + 4], xmm1
    push rcx
    push rsi
    lea rdi, [ce_loss_scratch + 4]
    call gen_exp_f32
    pop rsi
    pop rcx
    fadd dword [ce_loss_scratch + 4]
    inc rcx
    jmp .sum_loop
.sum_done:
    fldln2
    fxch
    fyl2x                           ; ln(sum)
    fadd dword [ce_loss_scratch]    ; + row max = logsumexp
    mov eax, [gen_window_buf + r12 * 4 + 4] ; real next-token target id
    fsub dword [rsi + rax * 4]      ; - target logit
    faddp st1, st0                  ; accumulate row loss
    inc r12
    jmp .row_loop
.rows_done:
    fild qword [lm_head_token_rows]
    fdivp st1, st0
    fstp dword [ce_loss_record + 24]
    mov rax, [ce_loss_magic_ref]
    mov [ce_loss_record], rax
    mov qword [ce_loss_record + 8], 1
    mov rax, [lm_head_token_rows]
    mov [ce_loss_record + 16], rax
    mov dword [ce_loss_record + 28], 0
    pop r12
    ret

%ifdef FUSE_RACE
; Device CE transfers only one loss per row. Bounded F32 vocabularies fuse
; the gradient and write losses after its complete image; the generic path
; uses dlogits as temporary loss storage before the separate gradient launch.
compute_ce_loss_device:
    lea rax, [d_lm_head_logits]
    mov [kernel_args + 0 * 8], rax
    lea rax, [d_lm_head_targets]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_lm_head_dlogits]
    mov [kernel_args + 2 * 8], rax
    lea rax, [lm_head_token_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [lm_head_vocab_rows]
    mov [kernel_args + 4 * 8], rax
%ifdef FUSE_RACE_REGISTER_CE
    mov rdi, [cu_func_ce_loss_grad]
    mov rsi, ((D24_BOUNDED_TOKEN_ROWS + 3) / 4)
    mov rdx, 1
    mov rcx, 1
    mov r8, 32
    mov r9, 4
%else
    mov rdi, [cu_func_ce_loss_rows]
    mov rsi, D24_BOUNDED_TOKEN_ROWS
    mov rdx, 1
    mov rcx, 1
    mov r8, 256
    mov r9, 1
%endif
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 40
    call cuda_ctx_synchronize
    lea rdi, [probe_out]
    mov rsi, [d_lm_head_dlogits]
%ifdef FUSE_RACE_REGISTER_CE
    add rsi, LM_HEAD_LOGIT_BYTES
%endif
    mov rdx, D24_BOUNDED_TOKEN_ROWS * 4
    call cuda_memcpy_dtoh
    fldz
    xor rcx, rcx
.sum_rows:
    cmp rcx, D24_BOUNDED_TOKEN_ROWS
    jge .rows_done
    fadd dword [probe_out + rcx * 4]
    inc rcx
    jmp .sum_rows
.rows_done:
    fild qword [lm_head_token_rows]
    fdivp st1, st0
    fstp dword [ce_loss_record + 24]
    mov rax, [ce_loss_magic_ref]
    mov [ce_loss_record], rax
    mov qword [ce_loss_record + 8], 1
    mov rax, [lm_head_token_rows]
    mov [ce_loss_record + 16], rax
    mov dword [ce_loss_record + 28], 0
    ret
%endif

; load one validation window (rbx = global token offset) from the val corpus
; into microbatch_host; clobbers rax/rcx/rdi/rsi/rdx/r12
load_val_window:
    push rbx
    mov rdi, microbatch_val_file
    mov rsi, O_RDONLY
    xor rdx, rdx
    call sys_open
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    lea rsi, [microbatch_host]
    mov rdx, MICRO_SLICE_BYTES
    mov rcx, [rsp]              ; token offset
    shl rcx, 2
    call sys_pread
    cmp rax, MICRO_SLICE_BYTES
    jne fail
    mov rdi, r12
    call sys_close
    pop rbx
    ret

; the replayed microbatch/embedding path needs live workspace buffers; the
; real allocations were freed before the frontier pass, so dedicated
; generation/validation buffers take over their d_ptrs slots
ensure_replay_workspace:
    cmp qword [d_gen_tokens], 0
    jne .buffers_ready
    lea rdi, [d_gen_tokens]
    mov rsi, MICRO_TOKEN_BYTES
    call cuda_mem_alloc
    cmp qword [d_gen_tokens], 0
    je fail
    lea rdi, [d_gen_targets]
    mov rsi, MICRO_TOKEN_BYTES
    call cuda_mem_alloc
    cmp qword [d_gen_targets], 0
    je fail
    lea rdi, [d_gen_embed]
    mov rsi, MICRO_TOKEN_COUNT_VALUE * D24_HIDDEN_DIM * 4
    call cuda_mem_alloc
    cmp qword [d_gen_embed], 0
    je fail
.buffers_ready:
    mov rax, [activation_workspace_plan_in + ACT_TOKENS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rbx, [d_gen_tokens]
    mov [d_ptrs + rax], rbx
    mov rax, [activation_workspace_plan_in + ACT_TARGETS_ROW * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rbx, [d_gen_targets]
    mov [d_ptrs + rax], rbx
    mov rax, [activation_workspace_plan_in + 4 * ACTIVATION_WORKSPACE_PLAN_ROW_BYTES + ACT_WORKSPACE_SLOT * 8]
    mov rbx, [d_gen_embed]
    mov [d_ptrs + rax], rbx
    ret

; Advance only resident state between fused optimizer steps. Disk state remains
; the previous successful invocation's commit marker until final checkpoints close.
advance_dataloader_cursor:
    cmp byte [dl_active], 0
    je .done
    mov rdi, [dl_cursor]
    mov rsi, [dl_stride]
    mov rdx, [dl_stream_len]
    call token_shards_next_cursor
    mov [dl_cursor], rax
.done:
    ret

; Commit next=(cursor_used+stride)%stream after one standalone pass or the last
; fused step. Atomic rename preserves the previous cursor on a short write/error.
commit_dataloader_cursor:
    cmp byte [dl_active], 0
    je .done
    push r12
    mov rax, [dl_cursor_magic_ref]
    mov [dl_cursor_buf], rax
    mov rdi, [dl_cursor]
    mov [dl_cursor_buf + 16], rdi
    mov rsi, [dl_stride]
    mov rdx, [dl_stream_len]
    mov [dl_cursor_buf + 32], rdx
    call token_shards_next_cursor
    mov [dl_cursor_buf + 8], rax
    mov rax, [dl_window_len]
    mov [dl_cursor_buf + 24], rax
    mov rdi, dataloader_cursor_temp_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
.open:
    call sys_open
    cmp rax, -4
    je .open
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    lea rsi, [dl_cursor_buf]
    mov rdx, DL_CURSOR_BYTES
    call token_shards_write_all
    test rax, rax
    jnz fail
    mov rdi, r12
    call sys_close
    test rax, rax
    js fail
.rename:
    mov rdi, dataloader_cursor_temp_file
    mov rsi, dataloader_cursor_file
    mov eax, 82                         ; rename: publish only the complete record
    syscall
    cmp rax, -4
    je .rename
    test rax, rax
    js fail
    pop r12
.done:
    ret

%ifdef FUSE_KLOOP
global kloop_training_complete
; Called by Muon ONLY after its final checkpoint closes. AdamW has already
; finished its own final checkpoint; a failed optimizer never reaches this call.
kloop_training_complete:
%ifdef FUSE_RACE_FORWARD_GRAPH
    lea rdi, [frontier_forward_graph]
    call cuda_graph_region_destroy
%endif
    call training_state_save
    call commit_dataloader_cursor
    lea rdi, [dl_shards]
    call token_shards_close
    test rax, rax
    js fail
    call write_checkpoint_receipt
    ret

invalidate_checkpoint_receipt:
.unlink:
    mov rdi, checkpoint_receipt_file
    mov eax, 87
    syscall
    cmp rax, -4
    je .unlink
    cmp rax, -2                        ; no previous completed run
    je .done
    test rax, rax
    js fail
.done:
    ret

write_checkpoint_receipt:
    push r12
    mov rax, [training_update_offset]
    add rax, FUSE_KLOOP_STEPS
    mov [checkpoint_receipt + 8], rax
    mov rax, [value_stream_in + VALUE_STREAM_SOURCE_VALUES * 8]
    xor edx, edx
    div qword [value_stream_in + VALUE_STREAM_MODEL_DIM * 8]
    test rdx, rdx
    jnz fail
    mov [checkpoint_vocab], rax
    mov rdi, checkpoint_receipt_temp
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
.open:
    call sys_open
    cmp rax, -4
    je .open
    test rax, rax
    js fail
    mov r12, rax
    mov rdi, rax
    lea rsi, [checkpoint_receipt]
    mov rdx, CHECKPOINT_RECEIPT_BYTES
    call token_shards_write_all
    test rax, rax
    jnz fail
    mov rdi, r12
    call training_fsync
    mov rdi, r12
    call sys_close
    test rax, rax
    js fail
.rename:
    mov rdi, checkpoint_receipt_temp
    mov rsi, checkpoint_receipt_file
    mov eax, 82
    syscall
    cmp rax, -4
    je .rename
    test rax, rax
    js fail
    call training_sync_directory
    pop r12
    ret
%endif

%ifdef FUSE_KLOOP
; ---- K-step outer loop re-entry (the Muon phase jmp's here after step+promote) ----
; d_frontier_source now holds the params updated by this step's optimizers. Reset
; the per-step training state and re-run the whole forward/backward/reduce pass so
; the next step trains on the updated params. Reached only for steps < K (the
; final step exits inside the Muon phase), so this always loops. Placed at end of
; .text (own scope) so the global label does not split any local-label region.
kloop_reenter:
    call advance_dataloader_cursor
    ; Replay retains the jointly allocated embedding buffers across passes.
    ; Rebuild the WTE mirror from AdamW's newly published host parameters.
    FREE_DEVICE_PTR_IF_ALLOCATED d_embedding_wte
    FREE_DEVICE_PTR_IF_ALLOCATED d_embedding_pos
%ifdef FUSE_PROFILE
    call kloop_step_mark               ; PS = full previous-step wall (incl. the untimed optimizer)
%endif
%ifdef BENCHMARK
    call benchmark_step_mark
%endif
    ; the optimizer just rewrote the weights, so every resident bf16 weight mirror
    ; slice is stale; bump the generation so the next pass reconverts each layer once
%ifndef FUSE_KLOOP_SKIP_MIRROR_BUMP
    inc qword [weight_mirror_gen]
%endif
    ; free this pass's reduction scratch (the next forward pass re-allocs it);
    ; the Muon phase already consumed d_reduced as its gradient source.
    FREE_DEVICE_PTR d_reduced
    FREE_DEVICE_PTR_IF_ALLOCATED d_reduced_anchor
    FREE_DEVICE_PTR_IF_ALLOCATED d_reduce_scratch
%ifdef FUSE_RACE
    ; head buffers persist across passes; the optimizer just rewrote the
    ; lm-head weights, so drop the device copy to force a fresh upload
    ; (and bf16 reconvert) on the next step's first pass
    FREE_DEVICE_PTR d_lm_head_weight
%ifdef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    FREE_DEVICE_PTR d_lm_head_grad_accum
%endif
%if D24_FORWARD_BF16
    FREE_DEVICE_PTR d_lm_head_weight_bf16
    FREE_DEVICE_PTR d_lm_head_res2_bf16
%endif
%endif
    ; the lambdas were just updated by AdamW, so the baked-in probe bit patterns
    ; no longer apply (same semantics as manifest-carried lambda seeds)
    mov byte [resid_lambda_carried], 1
    mov byte [x0_lambda_carried], 1
%ifdef FUSE_RACE
    mov rdi, [d_resid_lambda_seed]
    lea rsi, [resid_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
    mov rdi, [d_x0_lambda_seed]
    lea rsi, [x0_lambda_seed_in]
    mov rdx, D24_LAYER_SCALAR_BYTES
    call cuda_memcpy_htod
%endif
%ifdef FUSE_KLOOP_DUMP
    ; diagnostic: dump the step-2 head-end host params for comparison against the
    ; staged promote's carried seeds (wte/lm_head/lambdas)
    WRITE_OUTPUT_PTR kloop_dump_wte_file, kloop_wte_seed_ptr, LM_HEAD_WEIGHT_VALUES * 4
    WRITE_OUTPUT kloop_dump_lmh_file, lm_head_seed_in, LM_HEAD_WEIGHT_VALUES * 4
    WRITE_OUTPUT kloop_dump_resid_file, resid_lambda_seed_in, resid_lambda_seed_in_size
    WRITE_OUTPUT kloop_dump_x0l_file, x0_lambda_seed_in, x0_lambda_seed_in_size
    ; dump the resident frontier source per stream row (dtoh via the stream host
    ; staging buffer, pwrite at the checkpoint offset — same layout as source_step1)
    mov rdi, kloop_dump_dfs_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [kloop_dump_fd], rax
    mov qword [kloop_ve_row], 0
.kloop_dfs_dump_loop:
    mov rax, [kloop_ve_row]
    cmp rax, FRONTIER_PARAMETER_STREAM_ROWS
    jge .kloop_dfs_dump_done
    imul rax, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdi, [frontier_stream_host]
    mov rsi, [d_frontier_source]
    add rsi, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    mov rdx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    call cuda_memcpy_dtoh
    mov rax, [kloop_ve_row]
    imul rax, FRONTIER_PARAMETER_STREAM_ROW_BYTES
    mov rdi, [kloop_dump_fd]
    mov rsi, [frontier_stream_host]
    mov rdx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_PROBE_BYTE_COUNT * 8]
    mov rcx, [frontier_parameter_stream_in + rax + FRONTIER_STREAM_CHECKPOINT_BYTE_OFFSET * 8]
    call sys_pwrite
    inc qword [kloop_ve_row]
    jmp .kloop_dfs_dump_loop
.kloop_dfs_dump_done:
    mov rdi, [kloop_dump_fd]
    call sys_close
%endif
    ; reset the microstep + gradient accumulation state to a fresh pass. The row
    ; walk must restart at the smoke row: a fresh staged run accumulates the 32
    ; contributions starting there, and float addition is order-sensitive — a
    ; rotated walk gives tiny (~1e-3) drift across the whole reduced gradient.
    mov qword [train_microstep], 0
    mov qword [microbatch_active_row], MICRO_SMOKE_ROW
    mov qword [backward_persisted_parameter_rows], 0
    ; the per-step CE mean accumulates into train_ce_loss_sum over the step's microsteps;
    ; it is only bss-zeroed for step 0, so a fresh outer step must reset it (else the
    ; reported per-step CE is the running total -> K x inflation, e.g. 2x at step 1)
    mov dword [train_ce_loss_sum], 0
    mov byte [accum_summary_saved], 0
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cmp qword [d_token_accum], 0
    je .token_accum_reset_done
    mov rdi, [d_token_accum]
    xor esi, esi
    mov rdx, TOKEN_ACCUM_BYTES
    call cuda_mem_set_d8
.token_accum_reset_done:
%endif
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cmp qword [runtime_wte_mean_device], 0
    jne .token_host_x0_zero_done
%endif
    ZERO_ADAMW_ACCUM_PTR adamw_x0_grad_accum, ADAMW_X0_ACCUM_VALUES
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
.token_host_x0_zero_done:
%endif
    ZERO_ADAMW_ACCUM adamw_transition_scalar_accum, BACKWARD_TRANSITION_SCALAR_VALUES
%ifdef FUSE_RACE_DEVICE_TRANSITION_SCALAR_ACCUM
    cmp qword [d_transition_scalar_accum], 0
    je .kloop_transition_scalar_accum_reset_done
    mov rdi, [d_transition_scalar_accum]
    xor rsi, rsi
    mov rdx, BACKWARD_TRANSITION_SCALAR_BYTES
    call cuda_mem_set_d8
.kloop_transition_scalar_accum_reset_done:
%endif
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
    cmp qword [runtime_ve_mean_device], 0
    jne .token_host_ve_zero_done
%endif
    ZERO_ADAMW_ACCUM_PTR adamw_value_stream_accum_ptr, ADAMW_VE_ACCUM_VALUES
%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
.token_host_ve_zero_done:
%endif
%ifdef FUSE_RACE_DEVICE_VALUE_STREAM_ACCUM
    cmp qword [d_value_stream_accum], 0
    je .kloop_value_stream_accum_reset_done
    mov rdi, [d_value_stream_accum]
    xor rsi, rsi
    mov rdx, FORWARD_RESIDENCY_ROWS * RMS_PROBE_BYTES
    call cuda_mem_set_d8
.kloop_value_stream_accum_reset_done:
%endif
%ifndef FUSE_RACE_DEVICE_LM_HEAD_ACCUM
    ZERO_ADAMW_ACCUM_PTR adamw_lm_head_grad_accum_ptr, LM_HEAD_SAMPLE_VALUES
%endif
    ; rebind the replay workspace (the real token/embedding workspace was freed
    ; before the frontier pass) and re-run the forward from d_frontier_source
    call ensure_replay_workspace
    mov byte [accum_replay], 1
    jmp generation_reforward

; Gather this window's value-embed rows (kind 9) from the resident AdamW state.
; Mirrors gather_value_embedding_rows but sources adamw_kloop_d_state via dtoh
; instead of a checkpoint-file pread. Loop counters live in bss (cuda calls
; clobber registers); plan row pointers are recomputed after every call.
%define KLOOP_ADAMW_ROW_BYTES (13 * 8)
%define KLOOP_ADAMW_KIND 3
%define KLOOP_ADAMW_LAYER 4
%define KLOOP_ADAMW_PARAM_OFF 5
%define KLOOP_ADAMW_DIM0 10
%define KLOOP_ADAMW_DIM1 11
kloop_gather_value_embedding_rows:
    ; Every layer gathers the same immutable window. Upload its indices once
    ; so later gathers can queue without an intervening host transfer.
    cmp qword [d_gather_idx], 0
    jne .indices_ready
    lea rdi, [d_gather_idx]
    mov rsi, D24_BOUNDED_TOKEN_ROWS * 4
    call cuda_mem_alloc
    cmp qword [d_gather_idx], 0
    je fail
.indices_ready:
    mov rdi, [d_gather_idx]
    lea rsi, [gen_window_buf]
    mov rdx, D24_BOUNDED_TOKEN_ROWS * 4
    call cuda_memcpy_htod
    mov qword [kloop_ve_row], 0
.row:
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    cmp rax, kloop_adamw_plan_in_size
    jae .done
    lea r10, [kloop_adamw_plan_in + rax]
    cmp qword [r10 + KLOOP_ADAMW_KIND * 8], 9
    jne .next
    mov r11, [r10 + KLOOP_ADAMW_LAYER * 8]
    cmp r11, D24_LAYER_COUNT
    jae fail
    ; the bounded seed slice must be exactly token_rows x row_dim floats
    mov rax, [r10 + KLOOP_ADAMW_DIM1 * 8]
    imul rax, D24_BOUNDED_TOKEN_ROWS
    shl rax, 2
    cmp rax, layer3_value_stream_seed_in_size
    jne fail
    ; Gather the window's rows ON DEVICE, then pull the whole contiguous block back
    ; in ONE copy. This loop used to issue D24_BOUNDED_TOKEN_ROWS separate dtoh
    ; calls of dim*4 bytes each: at seq2048 that is 2,048 x 6,144B per plan row per
    ; pass, ~510,000 cuMemcpyDtoH and 3.14GB per step, at ~17.5us of latency apiece.
    ; Pure data movement, so the bytes landed in the seed buffer are identical.

    ; bounds-check the window tokens host-side (the kernel cannot jump to fail)
    mov qword [kloop_ve_tok], 0
.tok:
    mov rax, [kloop_ve_tok]
    cmp rax, D24_BOUNDED_TOKEN_ROWS
    jge .tok_checked
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    lea r10, [kloop_adamw_plan_in + rax]
    mov rbx, [kloop_ve_tok]
    mov eax, [gen_window_buf + rbx * 4]
    cmp rax, [r10 + KLOOP_ADAMW_DIM0 * 8]
    jae fail
    inc qword [kloop_ve_tok]
    jmp .tok
.tok_checked:
    ; Pick the gather destination. The fused K-loop at seq2048 runs with < 12.6MB of
    ; device headroom -- allocating a seed-sized scratch here made a later 10.5GB
    ; optimizer allocation fail. Under FUSE_RACE d_value_stream_seed_table already
    ; exists (allocated at startup, before every large buffer) and is exactly
    ; D24_LAYER_COUNT * seed_size with the same per-layer layout, so gather straight
    ; into it and allocate nothing. Builds without FUSE_RACE (kloop_verify) have no
    ; such table and plenty of headroom, so they fall back to a scratch buffer.
    xor rax, rax
%ifdef FUSE_RACE
    mov rax, [d_value_stream_seed_table]
%endif
    test rax, rax
    jz .gather_need_scratch
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    lea r10, [kloop_adamw_plan_in + rax]
%ifdef FUSE_RACE
    mov rax, [r10 + KLOOP_ADAMW_LAYER * 8]
    imul rax, layer3_value_stream_seed_in_size
    add rax, [d_value_stream_seed_table]
%endif
    mov [kloop_gather_dst], rax
    jmp .gather_dst_ready
.gather_need_scratch:
    cmp qword [d_gather_scratch], 0
    jne .gather_scratch_ready
    lea rdi, [d_gather_scratch]
    mov rsi, layer3_value_stream_seed_in_size
    call cuda_mem_alloc
    cmp qword [d_gather_scratch], 0
    je fail
.gather_scratch_ready:
    mov rax, [d_gather_scratch]
    mov [kloop_gather_dst], rax
.gather_dst_ready:
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    lea r10, [kloop_adamw_plan_in + rax]
    mov rax, [r10 + KLOOP_ADAMW_DIM1 * 8]
    mov [kloop_gather_dim], rax
    mov qword [kloop_gather_rows], D24_BOUNDED_TOKEN_ROWS
    ; Resident AdamW compacts checkpoint-file gaps. Translate through the
    ; optimizer's own packing function, exactly as its seed publication does.
    mov rax, [r10 + KLOOP_ADAMW_PARAM_OFF * 8]
    call adamw_packed_parameter_offset
    add rax, [adamw_kloop_d_state]
    mov [kloop_gather_src], rax         ; src base, passed by reference

    lea rax, [kloop_gather_dst]
    mov [kernel_args + 0 * 8], rax
    lea rax, [kloop_gather_src]
    mov [kernel_args + 1 * 8], rax
    lea rax, [d_gather_idx]
    mov [kernel_args + 2 * 8], rax
    lea rax, [kloop_gather_rows]
    mov [kernel_args + 3 * 8], rax
    lea rax, [kloop_gather_dim]
    mov [kernel_args + 4 * 8], rax

    mov rdi, [cu_func_gather_rows_f32]
    mov rsi, [kloop_gather_dim]
    add rsi, 255
    shr rsi, 8
    mov rdx, D24_BOUNDED_TOKEN_ROWS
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
    call cuda_ctx_synchronize

%ifdef FUSE_RACE
%ifndef FUSE_KLOOP_DUMP
    ; Race forwards and backward recomputation consume the resident seed
    ; table directly. Host mirrors are needed only by diagnostic dumps or the
    ; scratch fallback; checkpoint generation reloads the optimizer image.
    cmp qword [d_value_stream_seed_table], 0
    jne .next
%endif
%endif
    ; one contiguous dtoh: token_rows x dim floats == layer3_value_stream_seed_in_size
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    lea r10, [kloop_adamw_plan_in + rax]
    mov rdi, [r10 + KLOOP_ADAMW_LAYER * 8]
    imul rdi, layer3_value_stream_seed_in_size
    add rdi, [value_stream_carried_seed_ptr]
    mov rsi, [kloop_gather_dst]
    mov rdx, layer3_value_stream_seed_in_size
    call cuda_memcpy_dtoh
.row_done:
    ; repoint the layer's seed-table entry + keep the layer3 value-residual
    ; fixture buffer coherent (same as the file-based gather does)
    mov rax, [kloop_ve_row]
    imul rax, KLOOP_ADAMW_ROW_BYTES
    lea r10, [kloop_adamw_plan_in + rax]
    mov r11, [r10 + KLOOP_ADAMW_LAYER * 8]
    mov rax, r11
    imul rax, layer3_value_stream_seed_in_size
    mov rcx, [value_stream_carried_seed_ptr]
    add rax, rcx
    mov [value_stream_seed_layer_table + r11 * 8], rax
    cmp r11, [layer3_value_residual_in + VR_LAYER_IDX * 8]
    jne .next
    cld
    mov rsi, rax
    lea rdi, [layer3_value_stream_seed_in]
    mov rcx, layer3_value_stream_seed_in_size / 4
    rep movsd
.next:
    inc qword [kloop_ve_row]
    jmp .row
.done:
    ; Release the gather scratch before returning. The fused K-loop runs within a
    ; few MB of the device ceiling at seq2048 -- holding 12.6MB across the pass made
    ; a later 10.5GB optimizer allocation fail with CUDA_ERROR_OUT_OF_MEMORY. Two
    ; allocs + two frees per pass is nothing against the 510,000 copies removed.
    cmp qword [d_gather_scratch], 0
    je .gather_freed
    mov rdi, [d_gather_scratch]
    call cuda_mem_free
    mov qword [d_gather_scratch], 0
    mov rdi, [d_gather_idx]
    call cuda_mem_free
    mov qword [d_gather_idx], 0
.gather_freed:
%ifdef FUSE_KLOOP_DUMP
    ; diagnostic: on step 2's first pass dump the gathered rows + window tokens.
    ; WRITE_OUTPUT is suppressed during accum_replay, so clear/restore it.
    cmp qword [train_microstep], 0
    jne .dump_skip
    mov al, [accum_replay]
    mov [kloop_dump_replay_save], al
    mov byte [accum_replay], 0
    WRITE_OUTPUT_PTR kloop_dump_ve_file, value_stream_carried_seed_ptr, D24_LAYER_COUNT * layer3_value_stream_seed_in_size
    WRITE_OUTPUT kloop_dump_win_file, gen_window_buf, D24_BOUNDED_TOKEN_ROWS * 4
    mov al, [kloop_dump_replay_save]
    mov [accum_replay], al
.dump_skip:
%endif
    ret

%ifdef FUSE_PROFILE
; kloop_prof_mark: print "P<dil> <ns since last mark>\n" to stdout and reset the
; stamp. Coarse per-phase wall clock for the fused loop (dil = phase char).
global kloop_prof_mark
kloop_prof_mark:
    mov [kloop_prof_char], dil
    mov rdi, 1                          ; CLOCK_MONOTONIC
    lea rsi, [kloop_prof_ts]
    call sys_clock_gettime
    mov rax, [kloop_prof_ts]
    imul rax, 1000000000
    add rax, [kloop_prof_ts + 8]
    mov r8, rax
    sub rax, [kloop_prof_last]
    mov [kloop_prof_last], r8
    lea rdi, [kloop_prof_line]
    mov byte [rdi], 'P'
    inc rdi
    mov cl, [kloop_prof_char]
    mov [rdi], cl
    inc rdi
    mov byte [rdi], ' '
    inc rdi
    call itoa_dec
    mov byte [rdi], 10
    inc rdi
    lea rsi, [kloop_prof_line]
    mov rdx, rdi
    sub rdx, rsi
    mov rdi, 1
    call sys_write
    ret
; kloop_step_mark: print "PS <ns since the previous call>" = one FULL training-step wall
; (passes + reduce + all-reduce + optimizer). Called at kloop_reenter (the step boundary), so the
; delta brackets a whole step -- the one number the per-phase marks can't give (optimizer untimed).
kloop_step_mark:
    mov rdi, 1
    lea rsi, [kloop_prof_ts]
    call sys_clock_gettime
    mov rax, [kloop_prof_ts]
    imul rax, 1000000000
    add rax, [kloop_prof_ts + 8]        ; rax = now (ns)
    mov rcx, [kloop_step_last]
    mov [kloop_step_last], rax           ; store now first (no reg needs to survive the write)
    test rcx, rcx
    je .kls_done                         ; first call: no prior stamp to diff
    ; --- PO = now - opt_start (optimizer wall: adamw + muon of the PREVIOUS step) ---
    push rax                             ; save now
    push rcx                             ; save step_last
    sub rax, [kloop_opt_start]
    lea rdi, [kloop_prof_line]
    mov byte [rdi], 'P'
    inc rdi
    mov byte [rdi], 'O'
    inc rdi
    mov byte [rdi], ' '
    inc rdi
    call itoa_dec
    mov byte [rdi], 10
    inc rdi
    lea rsi, [kloop_prof_line]
    mov rdx, rdi
    sub rdx, rsi
    mov rdi, 1
    call sys_write
    ; --- PS = now - step_last (full step) ---
    pop rcx
    pop rax
    sub rax, rcx                         ; rax = full-step ns
    lea rdi, [kloop_prof_line]
    mov byte [rdi], 'P'
    inc rdi
    mov byte [rdi], 'S'
    inc rdi
    mov byte [rdi], ' '
    inc rdi
    call itoa_dec
    mov byte [rdi], 10
    inc rdi
    lea rsi, [kloop_prof_line]
    mov rdx, rdi
    sub rdx, rsi
    mov rdi, 1
    call sys_write
.kls_done:
    ret
; kloop_opt_start_mark: stamp kloop_opt_start = now (called at the optimizer handoff, so the next
; kloop_step_mark's PO = optimizer wall). Saves all regs it touches.
kloop_opt_start_mark:
    push rax
    push rcx
    push r11
    push rsi
    push rdi
    push rdx
    mov rdi, 1
    lea rsi, [kloop_prof_ts]
    call sys_clock_gettime
    mov rax, [kloop_prof_ts]
    imul rax, 1000000000
    add rax, [kloop_prof_ts + 8]
    mov [kloop_opt_start], rax
    pop rdx
    pop rdi
    pop rsi
    pop r11
    pop rcx
    pop rax
    ret
%endif
%ifdef BENCHMARK
; Completed middle-step timing: first re-entry arms the clock; each later
; re-entry emits exactly one STEP_NS for steps 2..K-1. Each interval covers
; forward, backward, gradient reduction, AdamW, Muon, window loading and the
; normal in-process handoffs. Initial allocation/JIT and final checkpoint
; writes fall outside these intervals. Force a GPU fence at the boundary.
; Unlike FUSE_PROFILE, this mode adds no gradient probes or phase logging.
benchmark_step_mark:
    push rbx
    call cuda_ctx_sync_force
    mov rdi, 1                         ; CLOCK_MONOTONIC
    lea rsi, [benchmark_step_ts]
    call sys_clock_gettime
    test rax, rax
    jnz fail
    mov rax, [benchmark_step_ts]
    imul rax, 1000000000
    add rax, [benchmark_step_ts + 8]
    mov rcx, [benchmark_step_last]
    test rcx, rcx
    jz .stamp
    sub rax, rcx
    lea rdi, [benchmark_step_line]
    mov dword [rdi], 'STEP'
    mov dword [rdi + 4], '_NS '
    add rdi, 8
    call itoa_dec
    mov byte [rdi], 10
    inc rdi
    lea rsi, [benchmark_step_line]
    mov rdx, rdi
    sub rdx, rsi
    mov rdi, 1
    call sys_write
    ; Timestamp after printing so log output is outside the next interval.
    mov rdi, 1
    lea rsi, [benchmark_step_ts]
    call sys_clock_gettime
    test rax, rax
    jnz fail
    mov rax, [benchmark_step_ts]
    imul rax, 1000000000
    add rax, [benchmark_step_ts + 8]
.stamp:
    mov [benchmark_step_last], rax
    pop rbx
    ret
%endif
%endif

; Shared CPU-only token-shard implementation, also tested independently.
TOKEN_SHARDS_IMPLEMENTATION

%include "evaluate.inc"

section .rodata
%ifdef D24_BF16_ACT
    generation_prefix_mask_name db "generation_prefix_mask_bf16", 0
%else
    generation_prefix_mask_name db "generation_prefix_mask_f32", 0
%endif
section .bss
    alignb 8
    cu_func_generation_prefix_mask resq 1
    generation_mask_rows resq 1
    generation_mask_heads resq 1
    generation_mask_prefix resq 1
section .text
; Generation padding is excluded from real queries. Padded query rows attend
; only themselves, keeping their softmax finite without affecting real tokens.
generation_mask_attention_prefix:
    cmp byte [gen_active], 0
    je .done
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, [forward_loop_index]
    imul r12, LAYER_FORWARD_PLAN_ROW_BYTES
    mov r13, [layer_forward_plan_in + r12 + FORWARD_PLAN_TOKEN_ROWS * 8]
    mov [generation_mask_rows], r13
    mov rax, [gen_prompt_len]
    add rax, [gen_count]
    cmp rax, r13
    jae .restore
    sub r13, rax
    mov [generation_mask_prefix], r13
    mov rax, [layer_forward_plan_in + r12 + FORWARD_PLAN_ROTARY_HEAD_COUNT * 8]
    mov [generation_mask_heads], rax
    cmp qword [cu_func_generation_prefix_mask], 0
    jne .function_ready
    lea rdi, [cu_func_generation_prefix_mask]
    mov rsi, [cu_module]
    lea rdx, [generation_prefix_mask_name]
    call cuda_module_get_function
.function_ready:
    lea rax, [d_attention_scores]
    mov [kernel_args], rax
    lea rax, [generation_mask_rows]
    mov [kernel_args + 8], rax
    lea rax, [generation_mask_heads]
    mov [kernel_args + 16], rax
    lea rax, [generation_mask_prefix]
    mov [kernel_args + 24], rax
    mov rsi, [generation_mask_rows]
    imul rsi, rsi
    imul rsi, [generation_mask_heads]
    add rsi, 255
    shr rsi, 8
    mov rdi, [cu_func_generation_prefix_mask]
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
    call cuda_ctx_synchronize
.restore:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.done:
    ret
FINITE_IMPLEMENTATION

%ifdef TOKEN_EMBEDDINGS
; Convert the real per-token VE gradients into dense tables. Only layers which
; own a value-embedding table contribute; the remaining dense layer slots stay0.
scatter_value_embedding_gradients:
    push r12
    xor r12d, r12d
.layer:
    cmp r12, FORWARD_RESIDENCY_ROWS
    jae .done
    imul rax, r12, LAYER_FORWARD_PLAN_ROW_BYTES
    cmp qword [layer_forward_plan_in + rax + FORWARD_PLAN_HAS_VALUE_EMBED * 8], 0
    je .next
    cmp [layer_forward_plan_in + rax + FORWARD_PLAN_LAYER_IDX * 8], r12
    jne fail
    imul rdi, r12, ADAMW_X0_ACCUM_BYTES
    add rdi, [adamw_value_stream_accum_ptr]
    imul rsi, r12, RMS_PROBE_BYTES
    add rsi, [backward_all_value_stream_samples_ptr]
    lea rdx, [gen_window_buf]
    mov rcx, D24_BOUNDED_TOKEN_ROWS
    mov r8, D24_HIDDEN_DIM
    mov r9, D24_VOCAB_SIZE
    call token_embedding_scatter
    test eax, eax
    jnz fail
.next:
    inc r12
    jmp .layer
.done:
    pop r12
    ret
%endif
TOKEN_EMBEDDING_SCATTER_IMPLEMENTATION

%ifdef FUSE_RACE_DEVICE_TOKEN_ACCUM
; One ordered linked list per vocabulary row. Reverse construction makes the
; GPU walk duplicate occurrences in increasing token order, exactly like SSE2.
prepare_device_token_accum:
    sub rsp, 8
    cmp qword [token_accum_attempted], 0
    jne .allocated
    mov qword [token_accum_attempted], 1
    lea rdi, [d_token_accum]
    mov rsi, TOKEN_ACCUM_BYTES
    call cuda_mem_alloc_optional
    cmp qword [d_token_accum], 0
    je .done
    lea rdi, [d_token_map]
    mov rsi, TOKEN_MAP_BYTES
    call cuda_mem_alloc_optional
    cmp qword [d_token_map], 0
    jne .zero
    mov rdi, [d_token_accum]
    call cuda_mem_free
    mov qword [d_token_accum], 0
    jmp .done
.zero:
    mov rdi, [d_token_accum]
    xor esi, esi
    mov rdx, TOKEN_ACCUM_BYTES
    call cuda_mem_set_d8
.allocated:
    cmp qword [d_token_accum], 0
    je .done
    cld
    lea rdi, [token_map_host]
    mov ecx, D24_VOCAB_SIZE
    mov eax, -1
    rep stosd
    mov ecx, D24_BOUNDED_TOKEN_ROWS
.row:
    dec ecx
    mov eax, [gen_window_buf + rcx * 4]
    cmp eax, D24_VOCAB_SIZE
    jae fail
    mov edx, [token_map_host + rax * 4]
    mov [token_map_host + D24_VOCAB_SIZE * 4 + rcx * 4], edx
    mov [token_map_host + rax * 4], ecx
    test ecx, ecx
    jnz .row
    mov rdi, [d_token_map]
    lea rsi, [token_map_host]
    mov rdx, TOKEN_MAP_BYTES
    call cuda_memcpy_htod
.done:
    add rsp, 8
    ret

; rdi=dense destination, rsi=per-token gradient. Persistent pointers only;
; one thread owns each destination element, so no atomic order can change sums.
accumulate_device_token_rows:
    sub rsp, 8
    mov [token_scatter_dst], rdi
    mov [token_scatter_src], rsi
    mov qword [token_scatter_dim], D24_HIDDEN_DIM
    mov qword [token_scatter_vocab], D24_VOCAB_SIZE
    lea rax, [token_scatter_dst]
    mov [kernel_args], rax
    lea rax, [token_scatter_src]
    mov [kernel_args + 8], rax
    lea rax, [d_token_map]
    mov [kernel_args + 16], rax
    lea rax, [token_scatter_dim]
    mov [kernel_args + 24], rax
    lea rax, [token_scatter_vocab]
    mov [kernel_args + 32], rax
    mov rdi, [cu_func_token_scatter]
    mov esi, (D24_HIDDEN_DIM + 127) / 128
    mov edx, D24_VOCAB_SIZE
    mov ecx, 1
    mov r8d, 128
    mov r9d, 1
    push 0
    lea rax, [kernel_args]
    push rax
    push 0
    push 0
    push 1
    call cuda_launch_kernel
    add rsp, 48
    ret
%endif

%ifdef FUSE_KLOOP
%include "training_state.inc"
%endif
