from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/batched_attention_backward")
BATCH = 2
SEQ_LEN = 3
HEADS = 2
HEAD_DIM = 4


def save(name, array):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(OUT_DIR / name)


def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted).astype(np.float32)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


def main():
    rng = np.random.default_rng(20260612)
    q = rng.normal(0.0, 0.35, size=(BATCH, HEADS, SEQ_LEN, HEAD_DIM)).astype(
        np.float32
    )
    k = rng.normal(0.0, 0.35, size=(BATCH, HEADS, SEQ_LEN, HEAD_DIM)).astype(
        np.float32
    )
    v = rng.normal(0.0, 0.35, size=(BATCH, HEADS, SEQ_LEN, HEAD_DIM)).astype(
        np.float32
    )
    d_out = rng.normal(0.0, 0.2, size=(BATCH, HEADS, SEQ_LEN, HEAD_DIM)).astype(
        np.float32
    )
    d_transpose_out = rng.normal(
        0.0, 0.2, size=(BATCH, SEQ_LEN, HEADS * HEAD_DIM)
    ).astype(np.float32)

    scale = np.float32(1.0 / np.sqrt(np.float32(HEAD_DIM)))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)).astype(np.float32)
    masked = (scores * scale).astype(np.float32)
    mask = np.tril(np.ones((SEQ_LEN, SEQ_LEN), dtype=bool))
    masked = np.where(mask.reshape(1, 1, SEQ_LEN, SEQ_LEN), masked, -np.inf).astype(
        np.float32
    )
    probs = softmax(masked.reshape(BATCH * HEADS * SEQ_LEN, SEQ_LEN)).reshape(
        BATCH, HEADS, SEQ_LEN, SEQ_LEN
    )

    d_probs = np.matmul(d_out, np.swapaxes(v, -1, -2)).astype(np.float32)
    d_v = np.matmul(np.swapaxes(probs, -1, -2), d_out).astype(np.float32)
    dot = np.sum(d_probs * probs, axis=-1, keepdims=True).astype(np.float32)
    d_masked = (probs * (d_probs - dot)).astype(np.float32)
    d_scores = np.where(mask.reshape(1, 1, SEQ_LEN, SEQ_LEN), d_masked * scale, 0.0)
    d_scores = d_scores.astype(np.float32)
    d_q = np.matmul(d_scores, k).astype(np.float32)
    d_k = np.matmul(np.swapaxes(d_scores, -1, -2), q).astype(np.float32)
    d_attn = d_transpose_out.reshape(BATCH, SEQ_LEN, HEADS, HEAD_DIM).transpose(
        0, 2, 1, 3
    )
    d_attn = d_attn.copy()

    d_qkv = np.zeros((BATCH, SEQ_LEN, 3, HEADS, HEAD_DIM), dtype=np.float32)
    d_qkv[:, :, 0, :, :] = d_q.transpose(0, 2, 1, 3)
    d_qkv[:, :, 1, :, :] = d_k.transpose(0, 2, 1, 3)
    d_qkv[:, :, 2, :, :] = d_v.transpose(0, 2, 1, 3)
    d_qkv = d_qkv.reshape(BATCH, SEQ_LEN, 3 * HEADS * HEAD_DIM).copy()

    save("q.bin", q)
    save("k.bin", k)
    save("v.bin", v)
    save("probs.bin", probs)
    save("d_out.bin", d_out)
    save("d_transpose_out.bin", d_transpose_out)
    save("d_probs_ref.bin", d_probs)
    save("d_v_ref.bin", d_v)
    save("d_masked_ref.bin", d_masked)
    save("d_scores_ref.bin", d_scores)
    save("d_q_ref.bin", d_q)
    save("d_k_ref.bin", d_k)
    save("d_attn_ref.bin", d_attn)
    save("d_qkv_ref.bin", d_qkv)
    save(
        "meta_i32.bin",
        np.array([BATCH, SEQ_LEN, HEADS, HEAD_DIM], dtype=np.int32),
    )
    print(
        "Batched attention backward vectors generated. "
        f"B={BATCH} T={SEQ_LEN} H={HEADS} D={HEAD_DIM}"
    )


if __name__ == "__main__":
    main()
