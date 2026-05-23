import sys

with open('ptx/kernels.ptx', 'a') as f:
    f.write("""

// 16. matmul_transb
// A: [M, K]
// B: [N_mat, K] (which is transposed compared to [K, N_mat])
// C_out: [M, N_mat]
// Grid: N_mat x M, Block: <some size>
.visible .entry matmul_transb(
    .param .u64 A,
    .param .u64 B,
    .param .u64 C_out,
    .param .u32 M,
    .param .u32 K,
    .param .u32 N_mat
)
{
    .reg .pred %p<16>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C_out];
    ld.param.u32 %r1, [M];
    ld.param.u32 %r2, [K];
    ld.param.u32 %r3, [N_mat];

    mov.u32 %r4, %ctaid.x; // col index (x) in C (0 to N_mat - 1)
    mov.u32 %r7, %ctaid.y; // row index (y) in C (0 to M - 1)

    setp.ge.u32 %p1, %r4, %r3;
    @%p1 bra $L_mtb_ret;
    setp.ge.u32 %p2, %r7, %r1;
    @%p2 bra $L_mtb_ret;

    mov.f32 %f1, 0f00000000; 
    mov.u32 %r10, 0; 

$L_mtb_loop:
    setp.ge.u32 %p3, %r10, %r2;
    @%p3 bra $L_mtb_end;

    // A[y][k] -> y * K + k
    mul.lo.u32 %r11, %r7, %r2;
    add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd4, %r11, 4;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];

    // B[x][k] -> x * K + k (since B is N_mat x K)
    mul.lo.u32 %r11, %r4, %r2;
    add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd4, %r11, 4;
    add.s64 %rd6, %rd2, %rd4;
    ld.global.f32 %f3, [%rd6];

    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r10, %r10, 1;
    bra $L_mtb_loop;

$L_mtb_end:
    // C_out[y][x] -> y * N_mat + x
    mul.lo.u32 %r11, %r7, %r3;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd4, %r11, 4;
    add.s64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f1;

$L_mtb_ret:
    ret;
}
""")

print("matmul_transb appended")
