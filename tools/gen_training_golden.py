import os

import numpy as np


def save(path, array):
    array.tofile(path)


def main():
    out_dir = "tests/training"
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(12345)

    rows = 4
    vocab = 8
    n_params = 32
    lr = np.float32(0.1)

    logits = rng.normal(0.0, 1.0, size=(rows, vocab)).astype(np.float32)
    targets = np.array([0, 3, 7, 2], dtype=np.int32)

    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted, dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    grad = probs.copy()
    grad[np.arange(rows), targets] -= np.float32(1.0)
    grad /= np.float32(rows)

    params = rng.normal(0.0, 1.0, size=(n_params,)).astype(np.float32)
    param_grads = rng.normal(0.0, 0.1, size=(n_params,)).astype(np.float32)
    updated = params - lr * param_grads

    adam_n = 16
    adam_lr = np.float32(0.001)
    adam_beta1 = np.float32(0.9)
    adam_beta2 = np.float32(0.999)
    adam_eps = np.float32(1e-8)
    adam_weight_decay = np.float32(0.01)
    adam_bias_correction1 = np.float32(0.1)
    adam_bias_correction2 = np.float32(0.001)
    adam_bias_correction1_step2 = np.float32(0.19)
    adam_bias_correction2_step2 = np.float32(0.001999)
    adam_bias_correction1_step3 = np.float32(0.271)
    adam_bias_correction2_step3 = np.float32(0.002997001)
    adam_params = rng.normal(0.0, 1.0, size=(adam_n,)).astype(np.float32)
    adam_grads = rng.normal(0.0, 0.1, size=(adam_n,)).astype(np.float32)
    adam_step2_rng = np.random.default_rng(23456)
    adam_grads_step2 = adam_step2_rng.normal(0.0, 0.1, size=(adam_n,)).astype(np.float32)
    adam_step3_rng = np.random.default_rng(34567)
    adam_grads_step3 = adam_step3_rng.normal(0.0, 0.1, size=(adam_n,)).astype(np.float32)
    adam_m = rng.normal(0.0, 0.01, size=(adam_n,)).astype(np.float32)
    adam_v = np.abs(rng.normal(0.0, 0.01, size=(adam_n,))).astype(np.float32)
    adam_m_ref = adam_beta1 * adam_m + (np.float32(1.0) - adam_beta1) * adam_grads
    adam_v_ref = adam_beta2 * adam_v + (np.float32(1.0) - adam_beta2) * adam_grads * adam_grads
    adam_m_hat = adam_m_ref / adam_bias_correction1
    adam_v_hat = adam_v_ref / adam_bias_correction2
    adam_update = adam_m_hat / (np.sqrt(adam_v_hat).astype(np.float32) + adam_eps)
    adam_params_ref = adam_params - adam_lr * (adam_update + adam_weight_decay * adam_params)
    adam_m_step2_ref = adam_beta1 * adam_m_ref + (np.float32(1.0) - adam_beta1) * adam_grads_step2
    adam_v_step2_ref = adam_beta2 * adam_v_ref + (np.float32(1.0) - adam_beta2) * adam_grads_step2 * adam_grads_step2
    adam_m_hat_step2 = adam_m_step2_ref / adam_bias_correction1_step2
    adam_v_hat_step2 = adam_v_step2_ref / adam_bias_correction2_step2
    adam_update_step2 = adam_m_hat_step2 / (np.sqrt(adam_v_hat_step2).astype(np.float32) + adam_eps)
    adam_params_step2_ref = adam_params_ref - adam_lr * (adam_update_step2 + adam_weight_decay * adam_params_ref)
    adam_m_step3_ref = adam_beta1 * adam_m_step2_ref + (np.float32(1.0) - adam_beta1) * adam_grads_step3
    adam_v_step3_ref = adam_beta2 * adam_v_step2_ref + (np.float32(1.0) - adam_beta2) * adam_grads_step3 * adam_grads_step3
    adam_m_hat_step3 = adam_m_step3_ref / adam_bias_correction1_step3
    adam_v_hat_step3 = adam_v_step3_ref / adam_bias_correction2_step3
    adam_update_step3 = adam_m_hat_step3 / (np.sqrt(adam_v_hat_step3).astype(np.float32) + adam_eps)
    adam_params_step3_ref = adam_params_step2_ref - adam_lr * (adam_update_step3 + adam_weight_decay * adam_params_step2_ref)

    emb_vocab = 5
    emb_seq = 6
    emb_dim = 4
    emb_tokens = np.array([1, 3, 1, 0, 3, 1], dtype=np.int32)
    emb_dout = rng.normal(0.0, 1.0, size=(emb_seq, emb_dim)).astype(np.float32)
    emb_dw_tok_ref = np.zeros((emb_vocab, emb_dim), dtype=np.float32)
    emb_dw_pos_ref = np.zeros((emb_seq, emb_dim), dtype=np.float32)
    for pos, tok in enumerate(emb_tokens):
        emb_dw_tok_ref[tok] += emb_dout[pos]
        emb_dw_pos_ref[pos] += emb_dout[pos]
    emb_dw_tok_init = np.zeros_like(emb_dw_tok_ref)
    emb_dw_pos_init = np.zeros_like(emb_dw_pos_ref)

    m_dim = 3
    k_dim = 4
    n_dim = 5
    matmul_a = rng.normal(0.0, 1.0, size=(m_dim, k_dim)).astype(np.float32)
    matmul_b = rng.normal(0.0, 1.0, size=(k_dim, n_dim)).astype(np.float32)
    matmul_dc = rng.normal(0.0, 1.0, size=(m_dim, n_dim)).astype(np.float32)
    matmul_da = matmul_dc @ matmul_b.T
    matmul_db = matmul_a.T @ matmul_dc
    bias_grad = matmul_dc.sum(axis=0)
    transb_b = rng.normal(0.0, 1.0, size=(n_dim, k_dim)).astype(np.float32)
    transb_da = matmul_dc @ transb_b
    transb_db = matmul_dc.T @ matmul_a

    gelu_x = rng.normal(0.0, 1.0, size=(n_params,)).astype(np.float32)
    gelu_dy = rng.normal(0.0, 1.0, size=(n_params,)).astype(np.float32)
    gelu_k = np.float32(np.sqrt(2.0 / np.pi))
    gelu_c = np.float32(0.044715)
    gelu_u = gelu_k * (gelu_x + gelu_c * gelu_x * gelu_x * gelu_x)
    gelu_t = np.tanh(gelu_u).astype(np.float32)
    gelu_du = gelu_k * (np.float32(1.0) + np.float32(3.0) * gelu_c * gelu_x * gelu_x)
    gelu_deriv = np.float32(0.5) * (np.float32(1.0) + gelu_t) + np.float32(0.5) * gelu_x * (np.float32(1.0) - gelu_t * gelu_t) * gelu_du
    gelu_dx = gelu_dy * gelu_deriv

    ln_r = 3
    ln_c = 6
    ln_eps = np.float32(1e-5)
    ln_x = rng.normal(0.0, 1.0, size=(ln_r, ln_c)).astype(np.float32)
    ln_w = rng.normal(0.0, 1.0, size=(ln_c,)).astype(np.float32)
    ln_dy = rng.normal(0.0, 1.0, size=(ln_r, ln_c)).astype(np.float32)
    ln_mean = ln_x.mean(axis=1, keepdims=True)
    ln_centered = ln_x - ln_mean
    ln_var = (ln_centered * ln_centered).mean(axis=1, keepdims=True)
    ln_inv_std = (np.float32(1.0) / np.sqrt(ln_var + ln_eps)).astype(np.float32)
    ln_norm = ln_centered * ln_inv_std
    ln_dy_w = ln_dy * ln_w.reshape(1, ln_c)
    ln_sum1 = ln_dy_w.sum(axis=1, keepdims=True)
    ln_sum2 = (ln_dy_w * ln_centered).sum(axis=1, keepdims=True)
    ln_dx = ln_inv_std * (
        ln_dy_w
        - ln_sum1 / np.float32(ln_c)
        - ln_centered * ln_inv_std * ln_inv_std * ln_sum2 / np.float32(ln_c)
    )
    ln_dw = (ln_dy * ln_norm).sum(axis=0)
    ln_db = ln_dy.sum(axis=0)

    save(f"{out_dir}/ce_logits.bin", logits)
    save(f"{out_dir}/ce_targets.bin", targets)
    save(f"{out_dir}/ce_grad_ref.bin", grad.astype(np.float32))
    save(f"{out_dir}/sgd_params.bin", params)
    save(f"{out_dir}/sgd_grads.bin", param_grads)
    save(f"{out_dir}/sgd_updated_ref.bin", updated.astype(np.float32))
    save(f"{out_dir}/adamw_params.bin", adam_params)
    save(f"{out_dir}/adamw_grads.bin", adam_grads)
    save(f"{out_dir}/adamw_grads_step2.bin", adam_grads_step2)
    save(f"{out_dir}/adamw_grads_step3.bin", adam_grads_step3)
    save(f"{out_dir}/adamw_m.bin", adam_m)
    save(f"{out_dir}/adamw_v.bin", adam_v)
    save(f"{out_dir}/adamw_params_ref.bin", adam_params_ref.astype(np.float32))
    save(f"{out_dir}/adamw_m_ref.bin", adam_m_ref.astype(np.float32))
    save(f"{out_dir}/adamw_v_ref.bin", adam_v_ref.astype(np.float32))
    save(f"{out_dir}/adamw_params_step2_ref.bin", adam_params_step2_ref.astype(np.float32))
    save(f"{out_dir}/adamw_m_step2_ref.bin", adam_m_step2_ref.astype(np.float32))
    save(f"{out_dir}/adamw_v_step2_ref.bin", adam_v_step2_ref.astype(np.float32))
    save(f"{out_dir}/adamw_params_step3_ref.bin", adam_params_step3_ref.astype(np.float32))
    save(f"{out_dir}/adamw_m_step3_ref.bin", adam_m_step3_ref.astype(np.float32))
    save(f"{out_dir}/adamw_v_step3_ref.bin", adam_v_step3_ref.astype(np.float32))
    save(f"{out_dir}/emb_tokens.bin", emb_tokens)
    save(f"{out_dir}/emb_dout.bin", emb_dout)
    save(f"{out_dir}/emb_dw_tok_init.bin", emb_dw_tok_init)
    save(f"{out_dir}/emb_dw_pos_init.bin", emb_dw_pos_init)
    save(f"{out_dir}/emb_dw_tok_ref.bin", emb_dw_tok_ref)
    save(f"{out_dir}/emb_dw_pos_ref.bin", emb_dw_pos_ref)
    save(f"{out_dir}/matmul_A.bin", matmul_a)
    save(f"{out_dir}/matmul_B.bin", matmul_b)
    save(f"{out_dir}/matmul_dC.bin", matmul_dc)
    save(f"{out_dir}/matmul_dA_ref.bin", matmul_da.astype(np.float32))
    save(f"{out_dir}/matmul_dB_ref.bin", matmul_db.astype(np.float32))
    save(f"{out_dir}/matmul_transb_B.bin", transb_b)
    save(f"{out_dir}/matmul_transb_dA_ref.bin", transb_da.astype(np.float32))
    save(f"{out_dir}/matmul_transb_dB_ref.bin", transb_db.astype(np.float32))
    save(f"{out_dir}/rowwise_bias_grad_ref.bin", bias_grad.astype(np.float32))
    save(f"{out_dir}/gelu_x.bin", gelu_x)
    save(f"{out_dir}/gelu_dy.bin", gelu_dy)
    save(f"{out_dir}/gelu_dx_ref.bin", gelu_dx.astype(np.float32))
    save(f"{out_dir}/ln_x.bin", ln_x)
    save(f"{out_dir}/ln_w.bin", ln_w)
    save(f"{out_dir}/ln_dy.bin", ln_dy)
    save(f"{out_dir}/ln_dx_ref.bin", ln_dx.astype(np.float32))
    save(f"{out_dir}/ln_dw_ref.bin", ln_dw.astype(np.float32))
    save(f"{out_dir}/ln_db_ref.bin", ln_db.astype(np.float32))

    print("Training golden vectors generated.")


if __name__ == "__main__":
    main()
