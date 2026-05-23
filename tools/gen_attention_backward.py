import os

import numpy as np


def save(path, array):
    array.astype(array.dtype).tofile(path)


def main():
    out_dir = "tests/attention_backward"
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(424242)
    h = 2
    t = 3
    d = 4
    scale = np.float32(1.0 / np.sqrt(d))

    q = rng.normal(0.0, 1.0, size=(h, t, d)).astype(np.float32)
    k = rng.normal(0.0, 1.0, size=(h, t, d)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(h, t, d)).astype(np.float32)
    scores = q @ np.swapaxes(k, 1, 2)
    masked = scores * scale
    mask = np.tril(np.ones((t, t), dtype=bool)).reshape(1, t, t)
    masked = np.where(mask, masked, -np.inf).astype(np.float32)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted, dtype=np.float32)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    out = probs @ v

    d_out = rng.normal(0.0, 1.0, size=out.shape).astype(np.float32)
    d_probs = d_out @ np.swapaxes(v, 1, 2)
    d_v = np.swapaxes(probs, 1, 2) @ d_out
    dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
    d_masked = probs * (d_probs - dot)
    d_scores = np.where(mask, d_masked * scale, np.float32(0.0)).astype(np.float32)
    d_q = d_scores @ k
    d_k = np.swapaxes(d_scores, 1, 2) @ q

    d_transpose_out = rng.normal(0.0, 1.0, size=(t, h * d)).astype(np.float32)
    d_attn_out = d_transpose_out.reshape(t, h, d).transpose(1, 0, 2).copy()

    d_qkv = np.zeros((t, 3 * h * d), dtype=np.float32)
    d_qkv_reshaped = d_qkv.reshape(t, 3, h, d)
    d_qkv_reshaped[:, 0, :, :] = d_q.transpose(1, 0, 2)
    d_qkv_reshaped[:, 1, :, :] = d_k.transpose(1, 0, 2)
    d_qkv_reshaped[:, 2, :, :] = d_v.transpose(1, 0, 2)

    save(f"{out_dir}/q.bin", q)
    save(f"{out_dir}/k.bin", k)
    save(f"{out_dir}/v.bin", v)
    save(f"{out_dir}/probs.bin", probs.astype(np.float32))
    save(f"{out_dir}/d_out.bin", d_out)
    save(f"{out_dir}/d_probs_ref.bin", d_probs.astype(np.float32))
    save(f"{out_dir}/d_v_ref.bin", d_v.astype(np.float32))
    save(f"{out_dir}/d_masked_ref.bin", d_masked.astype(np.float32))
    save(f"{out_dir}/d_scores_ref.bin", d_scores.astype(np.float32))
    save(f"{out_dir}/d_q_ref.bin", d_q.astype(np.float32))
    save(f"{out_dir}/d_k_ref.bin", d_k.astype(np.float32))
    save(f"{out_dir}/d_transpose_out.bin", d_transpose_out)
    save(f"{out_dir}/d_attn_out_ref.bin", d_attn_out.astype(np.float32))
    save(f"{out_dir}/d_qkv_ref.bin", d_qkv.astype(np.float32))

    print("Attention backward vectors generated.")


if __name__ == "__main__":
    main()
