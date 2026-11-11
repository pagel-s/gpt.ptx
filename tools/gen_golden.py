"""Deterministic, independent NumPy references for the basic PTX kernel gate.

This is validation code, never part of training or inference. References use
float64 arithmetic, then round to the float32 file ABI consumed by the assembly
harness; GPU implementations are checked at tolerance, not copied into this oracle.
"""

import argparse
from pathlib import Path

import numpy as np


def softmax(values):
    values = np.asarray(values, dtype=np.float64)
    numerators = np.exp(values - values.max(axis=-1, keepdims=True))
    return numerators / numerators.sum(axis=-1, keepdims=True)


def generate(output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    count = 0

    def normal(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    def save(name, values, dtype="<f4"):
        nonlocal count
        np.asarray(values, dtype=dtype).tofile(output_dir / f"{name}.bin")
        count += 1

    def real(values):
        return values.astype(np.float64)

    # Elementwise primitives and row reductions.
    values = normal(1024)
    save("vec_copy_in", values)
    save("vec_copy_out", values)
    values = normal(1024)
    save("scalar_mul_in", values)
    save("scalar_mul_out", real(values) * 2.5)

    rows, cols = 32, 64
    a, b = normal(rows, cols), normal(cols)
    save("rowwise_add_A", a)
    save("rowwise_add_B", b)
    save("rowwise_add_C", real(a) + real(b))
    values = normal(rows, cols)
    save("reduce_sum_in", values)
    save("reduce_sum_out", real(values).sum(axis=1))

    a, b = normal(16, 32), normal(32, 16)
    save("matmul_A", a)
    save("matmul_B", b)
    save("matmul_C", real(a) @ real(b))

    # Population variance and affine transform define LayerNorm independently
    # of the GPU reduction order and reciprocal-square-root implementation.
    values, weight, bias = normal(rows, cols), normal(cols), normal(cols)
    centered = real(values) - real(values).mean(axis=1, keepdims=True)
    normalized = centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + 1e-5)
    save("layernorm_in", values)
    save("layernorm_w", weight)
    save("layernorm_b", bias)
    save("layernorm_out", normalized * real(weight) + real(bias))

    values = normal(rows, cols)
    save("softmax_in", values)
    save("softmax_out", softmax(values))
    values = normal(rows, cols)
    x = real(values)
    save("gelu_in", values)
    save("gelu_out", 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3))))

    a, b = normal(rows, cols), normal(rows, cols)
    save("residual_add_A", a)
    save("residual_add_B", b)
    save("residual_add_C", real(a) + real(b))

    vocab_size, max_seq_len, seq_len, hidden_dim = 50257, 1024, 32, 64
    token_weights = normal(vocab_size, hidden_dim)
    position_weights = normal(max_seq_len, hidden_dim)
    tokens = rng.integers(0, vocab_size, seq_len, dtype=np.int32)
    save("emb_w_tok", token_weights)
    save("emb_w_pos", position_weights)
    save("emb_tokens", tokens, "<i4")
    save("emb_out", real(token_weights[tokens]) + real(position_weights[:seq_len]))

    # Ragged shapes exercise partial tiles and both Gram matrix orientations.
    a, b = normal(31, 19), normal(19, 27)
    save("tiled_matmul_A", a)
    save("tiled_matmul_B", b)
    save("tiled_matmul_out", real(a) @ real(b))
    tall, wide = normal(31, 19), normal(19, 31)
    save("muon_gram_tall_X", tall)
    save("muon_gram_tall_out", real(tall).T @ real(tall))
    save("muon_gram_wide_X", wide)
    save("muon_gram_wide_out", real(wide) @ real(wide).T)

    # Attention is split into independently testable stages. Each stage consumes
    # the rounded float32 fixture that the assembly harness actually uploads.
    heads = 4
    head_dim = hidden_dim // heads
    qkv = normal(seq_len, 3 * hidden_dim)
    packed = qkv.reshape(seq_len, 3, heads, head_dim)
    q, k, v = [np.ascontiguousarray(packed[:, i].transpose(1, 0, 2)) for i in range(3)]
    save("qkv", qkv)
    for name, values in (("Q_out", q), ("K_out", k), ("V_out", v)):
        save(name, values)
    scores = (real(q) @ real(k).transpose(0, 2, 1)).astype(np.float32)
    save("scores_out", scores)
    masked_scores = (real(scores) / np.sqrt(head_dim)).astype(np.float32)
    upper_rows, upper_cols = np.triu_indices(seq_len, 1)
    masked_scores[:, upper_rows, upper_cols] = -np.inf
    save("masked_scores_out", masked_scores)
    probabilities = softmax(masked_scores).astype(np.float32)
    save("attn_probs", probabilities)
    attended = (real(probabilities) @ real(v)).astype(np.float32)
    save("attn_out", attended)
    save("final_out", attended.transpose(1, 0, 2).reshape(seq_len, hidden_dim))
    print(f"Generated {count} NumPy golden fixtures in {output_dir} (seed={seed}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("tests/golden"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
