import os

import numpy as np


def save(path, array):
    array.astype(array.dtype).tofile(path)


def layernorm(x, w, b, eps=np.float32(1e-5)):
    mean = x.mean(axis=1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=1, keepdims=True)
    inv_std = (np.float32(1.0) / np.sqrt(var + eps)).astype(np.float32)
    norm = centered * inv_std
    return (norm * w.reshape(1, -1) + b.reshape(1, -1)).astype(np.float32), norm, centered, inv_std


def layernorm_backward(x, w, dy, eps=np.float32(1e-5)):
    _, norm, centered, inv_std = layernorm(x, w, np.zeros_like(w), eps)
    c = np.float32(x.shape[1])
    dy_w = dy * w.reshape(1, -1)
    sum1 = dy_w.sum(axis=1, keepdims=True)
    sum2 = (dy_w * centered).sum(axis=1, keepdims=True)
    dx = inv_std * (dy_w - sum1 / c - centered * inv_std * inv_std * sum2 / c)
    dw = (dy * norm).sum(axis=0)
    db = dy.sum(axis=0)
    return dx.astype(np.float32), dw.astype(np.float32), db.astype(np.float32)


def gelu(x):
    return np.float32(0.5) * x * (
        np.float32(1.0)
        + np.tanh(
            np.float32(np.sqrt(2.0 / np.pi))
            * (x + np.float32(0.044715) * x * x * x)
        ).astype(np.float32)
    )


def gelu_backward(x, dy):
    k = np.float32(np.sqrt(2.0 / np.pi))
    c = np.float32(0.044715)
    u = k * (x + c * x * x * x)
    t = np.tanh(u).astype(np.float32)
    du = k * (np.float32(1.0) + np.float32(3.0) * c * x * x)
    deriv = (
        np.float32(0.5) * (np.float32(1.0) + t)
        + np.float32(0.5) * x * (np.float32(1.0) - t * t) * du
    )
    return (dy * deriv).astype(np.float32)


def softmax_rows(x):
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted, dtype=np.float32)
    return exp / exp.sum(axis=1, keepdims=True)


def forward(params, tokens, targets):
    t = tokens.shape[0]
    c = params["wte"].shape[1]
    h = 2
    d = c // h
    scale = np.float32(1.0 / np.sqrt(d))

    x = params["wte"][tokens] + params["wpe"][:t]
    ln1, _, _, _ = layernorm(x, params["ln1_w"], params["ln1_b"])
    qkv = ln1 @ params["qkv_w"] + params["qkv_b"].reshape(1, 3 * c)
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

    attn_proj = attn @ params["proj_w"] + params["proj_b"].reshape(1, c)
    res1 = x + attn_proj
    ln2, _, _, _ = layernorm(res1, params["ln2_w"], params["ln2_b"])
    fc = ln2 @ params["fc_w"] + params["fc_b"].reshape(1, -1)
    gelu_out = gelu(fc).astype(np.float32)
    mlp_out = gelu_out @ params["mlp_w"] + params["mlp_b"].reshape(1, c)
    res2 = res1 + mlp_out
    logits = res2 @ params["wte"].T
    probs_flat = softmax_rows(logits)
    loss = -np.log(probs_flat[np.arange(t), targets]).mean()
    return loss, {
        "x": x.astype(np.float32),
        "ln1": ln1,
        "qkv": qkv,
        "q": q,
        "k": k,
        "v": v,
        "probs": probs,
        "attn_h": attn_h,
        "attn": attn,
        "res1": res1,
        "ln2": ln2,
        "fc": fc,
        "gelu_out": gelu_out,
        "res2": res2,
        "logits": logits,
    }


def backward(params, tokens, targets, cache):
    t = tokens.shape[0]
    c = params["wte"].shape[1]
    h = 2
    d = c // h
    scale = np.float32(1.0 / np.sqrt(d))
    grads = {name: np.zeros_like(value) for name, value in params.items()}

    dlogits = softmax_rows(cache["logits"]).astype(np.float32)
    dlogits[np.arange(t), targets] -= np.float32(1.0)
    dlogits /= np.float32(t)

    dres2 = dlogits @ params["wte"]
    grads["wte"] += dlogits.T @ cache["res2"]

    dgelu_out = dres2 @ params["mlp_w"].T
    grads["mlp_w"] = cache["gelu_out"].T @ dres2
    grads["mlp_b"] = dres2.sum(axis=0)

    dfc = gelu_backward(cache["fc"], dgelu_out)
    dln2 = dfc @ params["fc_w"].T
    grads["fc_w"] = cache["ln2"].T @ dfc
    grads["fc_b"] = dfc.sum(axis=0)

    dres1_from_ln2, grads["ln2_w"], grads["ln2_b"] = layernorm_backward(
        cache["res1"], params["ln2_w"], dln2
    )
    dres1 = dres2 + dres1_from_ln2

    dattn = dres1 @ params["proj_w"].T
    grads["proj_w"] = cache["attn"].T @ dres1
    grads["proj_b"] = dres1.sum(axis=0)

    dattn_h = dattn.reshape(t, h, d).transpose(1, 0, 2).copy()
    d_probs = dattn_h @ np.swapaxes(cache["v"], 1, 2)
    d_v = np.swapaxes(cache["probs"], 1, 2) @ dattn_h
    dot = np.sum(d_probs * cache["probs"], axis=-1, keepdims=True)
    d_masked = cache["probs"] * (d_probs - dot)
    mask = np.tril(np.ones((t, t), dtype=bool)).reshape(1, t, t)
    d_scores = np.where(mask, d_masked * scale, np.float32(0.0)).astype(np.float32)
    d_q = d_scores @ cache["k"]
    d_k = np.swapaxes(d_scores, 1, 2) @ cache["q"]

    d_qkv = np.zeros_like(cache["qkv"])
    d_qkv_view = d_qkv.reshape(t, 3, h, d)
    d_qkv_view[:, 0, :, :] = d_q.transpose(1, 0, 2)
    d_qkv_view[:, 1, :, :] = d_k.transpose(1, 0, 2)
    d_qkv_view[:, 2, :, :] = d_v.transpose(1, 0, 2)

    dln1 = d_qkv @ params["qkv_w"].T
    grads["qkv_w"] = cache["ln1"].T @ d_qkv
    grads["qkv_b"] = d_qkv.sum(axis=0)

    dx_ln1, grads["ln1_w"], grads["ln1_b"] = layernorm_backward(
        cache["x"], params["ln1_w"], dln1
    )
    dx = dres1 + dx_ln1
    for pos, tok in enumerate(tokens):
        grads["wte"][tok] += dx[pos]
        grads["wpe"][pos] += dx[pos]

    return {k: v.astype(np.float32) for k, v in grads.items()}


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
    out_dir = "tests/tiny_transformer_training"
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260526)
    t = 3
    vocab = 6
    max_seq = 3
    c = 4
    mid = 5

    params = {
        "wte": rng.normal(0.0, 0.22, size=(vocab, c)).astype(np.float32),
        "wpe": rng.normal(0.0, 0.22, size=(max_seq, c)).astype(np.float32),
        "ln1_w": rng.normal(1.0, 0.03, size=(c,)).astype(np.float32),
        "ln1_b": rng.normal(0.0, 0.03, size=(c,)).astype(np.float32),
        "qkv_w": rng.normal(0.0, 0.22, size=(c, 3 * c)).astype(np.float32),
        "qkv_b": rng.normal(0.0, 0.04, size=(3 * c,)).astype(np.float32),
        "proj_w": rng.normal(0.0, 0.22, size=(c, c)).astype(np.float32),
        "proj_b": rng.normal(0.0, 0.04, size=(c,)).astype(np.float32),
        "ln2_w": rng.normal(1.0, 0.03, size=(c,)).astype(np.float32),
        "ln2_b": rng.normal(0.0, 0.03, size=(c,)).astype(np.float32),
        "fc_w": rng.normal(0.0, 0.22, size=(c, mid)).astype(np.float32),
        "fc_b": rng.normal(0.0, 0.04, size=(mid,)).astype(np.float32),
        "mlp_w": rng.normal(0.0, 0.22, size=(mid, c)).astype(np.float32),
        "mlp_b": rng.normal(0.0, 0.04, size=(c,)).astype(np.float32),
    }
    tokens = np.array([1, 3, 1], dtype=np.int32)
    targets = np.array([3, 1, 4], dtype=np.int32)

    before_loss, cache = forward(params, tokens, targets)
    grads = backward(params, tokens, targets, cache)
    updated = {}
    zeros = {}
    for name, value in params.items():
        zeros[name] = np.zeros_like(value)
        updated[name], _, _ = adamw(value, grads[name], zeros[name], zeros[name])
    after_loss, _ = forward(updated, tokens, targets)

    save(f"{out_dir}/tokens.bin", tokens)
    save(f"{out_dir}/targets.bin", targets)
    for name, value in params.items():
        save(f"{out_dir}/{name}.bin", value)
        save(f"{out_dir}/{name}_m.bin", zeros[name])
        save(f"{out_dir}/{name}_v.bin", zeros[name])
        save(f"{out_dir}/{name}_updated_ref.bin", updated[name])
    save(f"{out_dir}/wte_grad_init.bin", np.zeros_like(params["wte"]))
    save(f"{out_dir}/wpe_grad_init.bin", np.zeros_like(params["wpe"]))

    np.array([before_loss, after_loss], dtype=np.float32).tofile(f"{out_dir}/loss_ref.bin")
    print(f"Tiny transformer training vectors generated. loss {before_loss:.6f} -> {after_loss:.6f}")


if __name__ == "__main__":
    main()
