import sys

with open('ptx/kernels.ptx', 'a') as f:
    f.write("""
// 11. qkv_split
// Input QKV: [seq_len, 3, num_heads, head_dim]
// Output Q, K, V: [num_heads, seq_len, head_dim]
// Grid: num_heads x seq_len, Block: head_dim
.visible .entry qkv_split(
    .param .u64 qkv,
    .param .u64 q,
    .param .u64 k,
    .param .u64 v,
    .param .u32 seq_len,
    .param .u32 num_heads,
    .param .u32 head_dim
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [qkv];
    ld.param.u64 %rd2, [q];
    ld.param.u64 %rd3, [k];
    ld.param.u64 %rd4, [v];
    ld.param.u32 %r1, [seq_len];
    ld.param.u32 %r2, [num_heads];
    ld.param.u32 %r3, [head_dim];

    mov.u32 %r4, %ctaid.x; // num_heads
    mov.u32 %r5, %ctaid.y; // seq_len
    mov.u32 %r6, %tid.x;   // head_dim

    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra $L_qkv_ret;
    setp.ge.u32 %p2, %r5, %r1;
    @%p2 bra $L_qkv_ret;
    setp.ge.u32 %p3, %r6, %r3;
    @%p3 bra $L_qkv_ret;

    // out_idx = h * (seq_len * head_dim) + s * head_dim + d
    mul.lo.u32 %r7, %r1, %r3; // seq_len * head_dim
    mul.lo.u32 %r8, %r4, %r7; // h * ...
    mul.lo.u32 %r9, %r5, %r3; // s * head_dim
    add.u32 %r10, %r8, %r9;
    add.u32 %r10, %r10, %r6; // out_idx
    mul.wide.u32 %rd5, %r10, 4;

    // Q in_idx = s * (3 * num_heads * head_dim) + 0 * (num_heads * head_dim) + h * head_dim + d
    mul.lo.u32 %r11, %r2, %r3; // num_heads * head_dim
    mul.lo.u32 %r12, %r11, 3; // 3 * ...
    mul.lo.u32 %r13, %r5, %r12; // s * ...
    mul.lo.u32 %r14, %r4, %r3; // h * head_dim
    add.u32 %r15, %r13, %r14;
    add.u32 %r15, %r15, %r6; // q_in_idx
    mul.wide.u32 %rd6, %r15, 4;
    add.s64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];

    // K in_idx = q_in_idx + 1 * (num_heads * head_dim)
    add.u32 %r16, %r15, %r11;
    mul.wide.u32 %rd8, %r16, 4;
    add.s64 %rd9, %rd1, %rd8;
    ld.global.f32 %f2, [%rd9];

    // V in_idx = q_in_idx + 2 * (num_heads * head_dim)
    add.u32 %r17, %r16, %r11;
    mul.wide.u32 %rd10, %r17, 4;
    add.s64 %rd11, %rd1, %rd10;
    ld.global.f32 %f3, [%rd11];

    // store
    add.s64 %rd12, %rd2, %rd5;
    st.global.f32 [%rd12], %f1;
    add.s64 %rd13, %rd3, %rd5;
    st.global.f32 [%rd13], %f2;
    add.s64 %rd14, %rd4, %rd5;
    st.global.f32 [%rd14], %f3;

$L_qkv_ret:
    ret;
}

// 12. bmm_qk_trans
// Q @ K^T
// Q: [num_heads, seq_len, head_dim]
// K: [num_heads, seq_len, head_dim]
// Scores: [num_heads, seq_len, seq_len]
// Grid: num_heads x seq_len, Block: seq_len
.visible .entry bmm_qk_trans(
    .param .u64 q,
    .param .u64 k,
    .param .u64 scores,
    .param .u32 seq_len,
    .param .u32 num_heads,
    .param .u32 head_dim
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [q];
    ld.param.u64 %rd2, [k];
    ld.param.u64 %rd3, [scores];
    ld.param.u32 %r1, [seq_len];
    ld.param.u32 %r2, [num_heads];
    ld.param.u32 %r3, [head_dim];

    mov.u32 %r4, %ctaid.x; // h
    mov.u32 %r5, %ctaid.y; // seq_row
    mov.u32 %r6, %tid.x;   // seq_col

    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra $L_bmm_qk_ret;
    setp.ge.u32 %p2, %r5, %r1;
    @%p2 bra $L_bmm_qk_ret;
    setp.ge.u32 %p3, %r6, %r1;
    @%p3 bra $L_bmm_qk_ret;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r7, 0; // d = 0

$L_bmm_qk_loop:
    setp.ge.u32 %p4, %r7, %r3;
    @%p4 bra $L_bmm_qk_end;

    // q_idx = h * (seq_len * head_dim) + seq_row * head_dim + d
    mul.lo.u32 %r8, %r1, %r3;
    mul.lo.u32 %r9, %r4, %r8;
    mul.lo.u32 %r10, %r5, %r3;
    add.u32 %r11, %r9, %r10;
    add.u32 %r11, %r11, %r7;
    mul.wide.u32 %rd4, %r11, 4;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];

    // k_idx = h * (seq_len * head_dim) + seq_col * head_dim + d
    mul.lo.u32 %r12, %r6, %r3;
    add.u32 %r13, %r9, %r12;
    add.u32 %r13, %r13, %r7;
    mul.wide.u32 %rd6, %r13, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r7, %r7, 1;
    bra $L_bmm_qk_loop;

$L_bmm_qk_end:
    // score_idx = h * (seq_len * seq_len) + seq_row * seq_len + seq_col
    mul.lo.u32 %r14, %r1, %r1;
    mul.lo.u32 %r15, %r4, %r14;
    mul.lo.u32 %r16, %r5, %r1;
    add.u32 %r17, %r15, %r16;
    add.u32 %r17, %r17, %r6;
    mul.wide.u32 %rd8, %r17, 4;
    add.s64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;

$L_bmm_qk_ret:
    ret;
}

// 13. causal_mask_scale
// Grid: num_heads x seq_len, Block: seq_len
.visible .entry causal_mask_scale(
    .param .u64 scores,
    .param .u32 seq_len,
    .param .u32 num_heads,
    .param .f32 scale
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [scores];
    ld.param.u32 %r1, [seq_len];
    ld.param.u32 %r2, [num_heads];
    ld.param.f32 %f1, [scale];

    mov.u32 %r4, %ctaid.x; // h
    mov.u32 %r5, %ctaid.y; // seq_row
    mov.u32 %r6, %tid.x;   // seq_col

    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra $L_cms_ret;
    setp.ge.u32 %p2, %r5, %r1;
    @%p2 bra $L_cms_ret;
    setp.ge.u32 %p3, %r6, %r1;
    @%p3 bra $L_cms_ret;

    // score_idx = h * (seq_len * seq_len) + seq_row * seq_len + seq_col
    mul.lo.u32 %r14, %r1, %r1;
    mul.lo.u32 %r15, %r4, %r14;
    mul.lo.u32 %r16, %r5, %r1;
    add.u32 %r17, %r15, %r16;
    add.u32 %r17, %r17, %r6;
    mul.wide.u32 %rd8, %r17, 4;
    add.s64 %rd9, %rd1, %rd8;
    
    ld.global.f32 %f2, [%rd9];
    mul.f32 %f2, %f2, %f1; // * scale

    // mask: if col > row, f2 = -inf
    setp.gt.u32 %p4, %r6, %r5;
    @!%p4 bra $L_cms_store;
    mov.f32 %f2, 0fff000000; // -inf

$L_cms_store:
    st.global.f32 [%rd9], %f2;

$L_cms_ret:
    ret;
}

// 14. bmm_sv
// Scores: [num_heads, seq_len, seq_len]
// V: [num_heads, seq_len, head_dim]
// Out: [num_heads, seq_len, head_dim]
// Grid: num_heads x seq_len, Block: head_dim
.visible .entry bmm_sv(
    .param .u64 scores,
    .param .u64 v,
    .param .u64 out,
    .param .u32 seq_len,
    .param .u32 num_heads,
    .param .u32 head_dim
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [scores];
    ld.param.u64 %rd2, [v];
    ld.param.u64 %rd3, [out];
    ld.param.u32 %r1, [seq_len];
    ld.param.u32 %r2, [num_heads];
    ld.param.u32 %r3, [head_dim];

    mov.u32 %r4, %ctaid.x; // h
    mov.u32 %r5, %ctaid.y; // seq_row
    mov.u32 %r6, %tid.x;   // d

    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra $L_bmm_sv_ret;
    setp.ge.u32 %p2, %r5, %r1;
    @%p2 bra $L_bmm_sv_ret;
    setp.ge.u32 %p3, %r6, %r3;
    @%p3 bra $L_bmm_sv_ret;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r7, 0; // seq_col = 0

$L_bmm_sv_loop:
    setp.ge.u32 %p4, %r7, %r1;
    @%p4 bra $L_bmm_sv_end;

    // score_idx = h * (seq_len * seq_len) + seq_row * seq_len + seq_col
    mul.lo.u32 %r14, %r1, %r1;
    mul.lo.u32 %r15, %r4, %r14;
    mul.lo.u32 %r16, %r5, %r1;
    add.u32 %r17, %r15, %r16;
    add.u32 %r17, %r17, %r7;
    mul.wide.u32 %rd8, %r17, 4;
    add.s64 %rd9, %rd1, %rd8;
    ld.global.f32 %f2, [%rd9];

    // v_idx = h * (seq_len * head_dim) + seq_col * head_dim + d
    mul.lo.u32 %r8, %r1, %r3;
    mul.lo.u32 %r9, %r4, %r8;
    mul.lo.u32 %r10, %r7, %r3;
    add.u32 %r11, %r9, %r10;
    add.u32 %r11, %r11, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.s64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];

    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r7, %r7, 1;
    bra $L_bmm_sv_loop;

$L_bmm_sv_end:
    // out_idx = h * (seq_len * head_dim) + seq_row * head_dim + d
    mul.lo.u32 %r8, %r1, %r3;
    mul.lo.u32 %r9, %r4, %r8;
    mul.lo.u32 %r10, %r5, %r3;
    add.u32 %r11, %r9, %r10;
    add.u32 %r11, %r11, %r6;
    mul.wide.u32 %rd6, %r11, 4;
    add.s64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f1;

$L_bmm_sv_ret:
    ret;
}

// 15. transpose_out
// In: [num_heads, seq_len, head_dim]
// Out: [seq_len, hidden_dim]
// Grid: seq_len x num_heads, Block: head_dim
.visible .entry transpose_out(
    .param .u64 in,
    .param .u64 out,
    .param .u32 seq_len,
    .param .u32 num_heads,
    .param .u32 head_dim
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r1, [seq_len];
    ld.param.u32 %r2, [num_heads];
    ld.param.u32 %r3, [head_dim];

    mov.u32 %r5, %ctaid.x; // s
    mov.u32 %r4, %ctaid.y; // h
    mov.u32 %r6, %tid.x;   // d

    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra $L_trans_ret;
    setp.ge.u32 %p2, %r4, %r2;
    @%p2 bra $L_trans_ret;
    setp.ge.u32 %p3, %r6, %r3;
    @%p3 bra $L_trans_ret;

    // in_idx = h * (seq_len * head_dim) + s * head_dim + d
    mul.lo.u32 %r7, %r1, %r3;
    mul.lo.u32 %r8, %r4, %r7;
    mul.lo.u32 %r9, %r5, %r3;
    add.u32 %r10, %r8, %r9;
    add.u32 %r10, %r10, %r6;
    mul.wide.u32 %rd3, %r10, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];

    // out_idx = s * (num_heads * head_dim) + h * head_dim + d
    mul.lo.u32 %r11, %r2, %r3;
    mul.lo.u32 %r12, %r5, %r11;
    mul.lo.u32 %r13, %r4, %r3;
    add.u32 %r14, %r12, %r13;
    add.u32 %r14, %r14, %r6;
    mul.wide.u32 %rd5, %r14, 4;
    add.s64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;

$L_trans_ret:
    ret;
}
""")
