from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/kv_cache_decode")
HEADS = 12
HEAD_DIM = 128
CONTEXT_LEN = 2
POSITION = CONTEXT_LEN - 1
SCALE = np.float32(1.0 / np.sqrt(np.float32(HEAD_DIM)))


def save(name: str, array: np.ndarray) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(OUT_DIR / name)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted).astype(np.float32)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(20260702)
    q = rng.normal(0.0, 0.25, size=(HEADS, HEAD_DIM)).astype(np.float32)
    k_in = rng.normal(0.0, 0.25, size=(HEADS, HEAD_DIM)).astype(np.float32)
    v_in = rng.normal(0.0, 0.25, size=(HEADS, HEAD_DIM)).astype(np.float32)
    k_cache_initial = np.zeros((CONTEXT_LEN, HEADS, HEAD_DIM), dtype=np.float32)
    v_cache_initial = np.zeros((CONTEXT_LEN, HEADS, HEAD_DIM), dtype=np.float32)
    k_cache_initial[:POSITION] = rng.normal(
        0.0, 0.25, size=(POSITION, HEADS, HEAD_DIM)
    ).astype(np.float32)
    v_cache_initial[:POSITION] = rng.normal(
        0.0, 0.25, size=(POSITION, HEADS, HEAD_DIM)
    ).astype(np.float32)

    k_cache_ref = k_cache_initial.copy()
    v_cache_ref = v_cache_initial.copy()
    k_cache_ref[POSITION] = k_in
    v_cache_ref[POSITION] = v_in

    scores = np.einsum("hd,thd->ht", q, k_cache_ref).astype(np.float32) * SCALE
    probs = softmax(scores)
    out = np.einsum("ht,thd->hd", probs, v_cache_ref).astype(np.float32)

    save("q.bin", q)
    save("k_in.bin", k_in)
    save("v_in.bin", v_in)
    save("k_cache_initial.bin", k_cache_initial)
    save("v_cache_initial.bin", v_cache_initial)
    save("k_cache_ref.bin", k_cache_ref)
    save("v_cache_ref.bin", v_cache_ref)
    save("out_ref.bin", out)
    save("scores_ref.bin", scores)
    save("probs_ref.bin", probs)
    save(
        "meta_i32.bin",
        np.array([HEADS, HEAD_DIM, CONTEXT_LEN, POSITION], dtype=np.int32),
    )
    print(
        "KV cache decode vectors generated. "
        f"H={HEADS} D={HEAD_DIM} context={CONTEXT_LEN} position={POSITION}"
    )


if __name__ == "__main__":
    main()
