from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/batched_attention_forward")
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
    rng = np.random.default_rng(20260611)
    qkv = rng.normal(
        0.0,
        0.3,
        size=(BATCH, SEQ_LEN, 3 * HEADS * HEAD_DIM),
    ).astype(np.float32)

    qkv_view = qkv.reshape(BATCH, SEQ_LEN, 3, HEADS, HEAD_DIM)
    q = np.transpose(qkv_view[:, :, 0, :, :], (0, 2, 1, 3)).copy()
    k = np.transpose(qkv_view[:, :, 1, :, :], (0, 2, 1, 3)).copy()
    v = np.transpose(qkv_view[:, :, 2, :, :], (0, 2, 1, 3)).copy()

    scores = np.matmul(q, np.swapaxes(k, -1, -2)).astype(np.float32)
    scale = np.float32(1.0 / np.sqrt(np.float32(HEAD_DIM)))
    masked = (scores * scale).astype(np.float32)
    mask = np.tril(np.ones((SEQ_LEN, SEQ_LEN), dtype=bool))
    masked = np.where(mask.reshape(1, 1, SEQ_LEN, SEQ_LEN), masked, -np.inf).astype(
        np.float32
    )
    probs = softmax(masked.reshape(BATCH * HEADS * SEQ_LEN, SEQ_LEN)).reshape(
        BATCH, HEADS, SEQ_LEN, SEQ_LEN
    )
    attn = np.matmul(probs, v).astype(np.float32)
    out = np.transpose(attn, (0, 2, 1, 3)).reshape(
        BATCH, SEQ_LEN, HEADS * HEAD_DIM
    ).copy()

    save("qkv.bin", qkv)
    save("q_ref.bin", q)
    save("k_ref.bin", k)
    save("v_ref.bin", v)
    save("scores_ref.bin", scores)
    save("masked_ref.bin", masked)
    save("probs_ref.bin", probs)
    save("attn_ref.bin", attn)
    save("out_ref.bin", out)
    save(
        "meta_i32.bin",
        np.array([BATCH, SEQ_LEN, HEADS, HEAD_DIM], dtype=np.int32),
    )
    print(
        "Batched attention forward vectors generated. "
        f"B={BATCH} T={SEQ_LEN} H={HEADS} D={HEAD_DIM}"
    )


if __name__ == "__main__":
    main()
