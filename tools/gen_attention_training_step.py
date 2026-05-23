import os

import numpy as np


def save(path, array):
    array.astype(array.dtype).tofile(path)


def softmax_rows(x):
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted, dtype=np.float32)
    return exp / exp.sum(axis=1, keepdims=True)


def attention_forward(x, qkv_w, qkv_b, proj_w, proj_b, head_w, head_b, targets):
    t, c = x.shape
    h = 2
    d = c // h
    scale = np.float32(1.0 / np.sqrt(d))

    qkv = x @ qkv_w + qkv_b.reshape(1, 3 * c)
    qkv_reshaped = qkv.reshape(t, 3, h, d)
    q = qkv_reshaped[:, 0, :, :].transpose(1, 0, 2).copy()
    k = qkv_reshaped[:, 1, :, :].transpose(1, 0, 2).copy()
    v = qkv_reshaped[:, 2, :, :].transpose(1, 0, 2).copy()

    scores = q @ np.swapaxes(k, 1, 2)
    masked = scores * scale
    mask = np.tril(np.ones((t, t), dtype=bool)).reshape(1, t, t)
    masked = np.where(mask, masked, -np.inf).astype(np.float32)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted, dtype=np.float32)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    attn_h = probs @ v
    attn = attn_h.transpose(1, 0, 2).reshape(t, c).copy()

    y = attn @ proj_w + proj_b.reshape(1, c)
    logits = y @ head_w + head_b.reshape(1, head_b.shape[0])
    flat_probs = softmax_rows(logits)
    loss = -np.log(flat_probs[np.arange(t), targets]).mean()
    return loss, (qkv, q, k, v, probs, attn_h, attn, y, logits)


def attention_grads(x, qkv_w, proj_w, head_w, targets, cache):
    qkv, q, k, v, probs, attn_h, attn, y, logits = cache
    t, c = x.shape
    h = 2
    d = c // h
    scale = np.float32(1.0 / np.sqrt(d))

    dlogits = softmax_rows(logits).astype(np.float32)
    dlogits[np.arange(t), targets] -= np.float32(1.0)
    dlogits /= np.float32(t)

    dy = dlogits @ head_w.T
    d_head_w = y.T @ dlogits
    d_head_b = dlogits.sum(axis=0)

    d_attn = dy @ proj_w.T
    d_proj_w = attn.T @ dy
    d_proj_b = dy.sum(axis=0)

    d_attn_h = d_attn.reshape(t, h, d).transpose(1, 0, 2).copy()
    d_probs = d_attn_h @ np.swapaxes(v, 1, 2)
    d_v = np.swapaxes(probs, 1, 2) @ d_attn_h
    dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
    d_masked = probs * (d_probs - dot)
    mask = np.tril(np.ones((t, t), dtype=bool)).reshape(1, t, t)
    d_scores = np.where(mask, d_masked * scale, np.float32(0.0)).astype(np.float32)
    d_q = d_scores @ k
    d_k = np.swapaxes(d_scores, 1, 2) @ q

    d_qkv = np.zeros_like(qkv)
    d_qkv_view = d_qkv.reshape(t, 3, h, d)
    d_qkv_view[:, 0, :, :] = d_q.transpose(1, 0, 2)
    d_qkv_view[:, 1, :, :] = d_k.transpose(1, 0, 2)
    d_qkv_view[:, 2, :, :] = d_v.transpose(1, 0, 2)

    d_qkv_w = x.T @ d_qkv
    d_qkv_b = d_qkv.sum(axis=0)
    return d_qkv_w, d_qkv_b, d_proj_w, d_proj_b, d_head_w, d_head_b


def adamw(param, grad, m, v):
    lr = np.float32(0.005)
    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    eps = np.float32(1e-8)
    weight_decay = np.float32(0.01)
    bias_correction1 = np.float32(0.1)
    bias_correction2 = np.float32(0.001)

    m_new = beta1 * m + (np.float32(1.0) - beta1) * grad
    v_new = beta2 * v + (np.float32(1.0) - beta2) * grad * grad
    m_hat = m_new / bias_correction1
    v_hat = v_new / bias_correction2
    update = m_hat / (np.sqrt(v_hat).astype(np.float32) + eps)
    param_new = param - lr * (update + weight_decay * param)
    return param_new.astype(np.float32), m_new.astype(np.float32), v_new.astype(np.float32)


def main():
    out_dir = "tests/attention_training"
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260524)
    t = 3
    c = 4
    vocab = 5

    x = rng.normal(0.0, 0.4, size=(t, c)).astype(np.float32)
    qkv_w = rng.normal(0.0, 0.25, size=(c, 3 * c)).astype(np.float32)
    qkv_b = rng.normal(0.0, 0.05, size=(3 * c,)).astype(np.float32)
    proj_w = rng.normal(0.0, 0.25, size=(c, c)).astype(np.float32)
    proj_b = rng.normal(0.0, 0.05, size=(c,)).astype(np.float32)
    head_w = rng.normal(0.0, 0.25, size=(c, vocab)).astype(np.float32)
    head_b = rng.normal(0.0, 0.05, size=(vocab,)).astype(np.float32)
    targets = np.array([1, 4, 0], dtype=np.int32)

    zeros = {
        "qkv_w": np.zeros_like(qkv_w),
        "qkv_b": np.zeros_like(qkv_b),
        "proj_w": np.zeros_like(proj_w),
        "proj_b": np.zeros_like(proj_b),
        "head_w": np.zeros_like(head_w),
        "head_b": np.zeros_like(head_b),
    }

    before_loss, cache = attention_forward(
        x, qkv_w, qkv_b, proj_w, proj_b, head_w, head_b, targets
    )
    grads = attention_grads(x, qkv_w, proj_w, head_w, targets, cache)
    d_qkv_w, d_qkv_b, d_proj_w, d_proj_b, d_head_w, d_head_b = grads

    qkv_w_ref, _, _ = adamw(qkv_w, d_qkv_w, zeros["qkv_w"], zeros["qkv_w"])
    qkv_b_ref, _, _ = adamw(qkv_b, d_qkv_b, zeros["qkv_b"], zeros["qkv_b"])
    proj_w_ref, _, _ = adamw(proj_w, d_proj_w, zeros["proj_w"], zeros["proj_w"])
    proj_b_ref, _, _ = adamw(proj_b, d_proj_b, zeros["proj_b"], zeros["proj_b"])
    head_w_ref, _, _ = adamw(head_w, d_head_w, zeros["head_w"], zeros["head_w"])
    head_b_ref, _, _ = adamw(head_b, d_head_b, zeros["head_b"], zeros["head_b"])

    after_loss, _ = attention_forward(
        x, qkv_w_ref, qkv_b_ref, proj_w_ref, proj_b_ref, head_w_ref, head_b_ref, targets
    )

    save(f"{out_dir}/x.bin", x)
    save(f"{out_dir}/qkv_w.bin", qkv_w)
    save(f"{out_dir}/qkv_b.bin", qkv_b)
    save(f"{out_dir}/proj_w.bin", proj_w)
    save(f"{out_dir}/proj_b.bin", proj_b)
    save(f"{out_dir}/head_w.bin", head_w)
    save(f"{out_dir}/head_b.bin", head_b)
    save(f"{out_dir}/targets.bin", targets)
    for name, arr in zeros.items():
        save(f"{out_dir}/{name}_m.bin", arr)
        save(f"{out_dir}/{name}_v.bin", arr)

    save(f"{out_dir}/qkv_w_updated_ref.bin", qkv_w_ref)
    save(f"{out_dir}/qkv_b_updated_ref.bin", qkv_b_ref)
    save(f"{out_dir}/proj_w_updated_ref.bin", proj_w_ref)
    save(f"{out_dir}/proj_b_updated_ref.bin", proj_b_ref)
    save(f"{out_dir}/head_w_updated_ref.bin", head_w_ref)
    save(f"{out_dir}/head_b_updated_ref.bin", head_b_ref)
    np.array([before_loss, after_loss], dtype=np.float32).tofile(f"{out_dir}/loss_ref.bin")

    print(f"Attention training step vectors generated. loss {before_loss:.6f} -> {after_loss:.6f}")


if __name__ == "__main__":
    main()
