import os

import numpy as np


def save(path, array):
    array.astype(array.dtype).tofile(path)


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
    return dy * deriv


def loss_and_grads(x, w1, b1, w2, b2, targets):
    z1 = x @ w1 + b1.reshape(1, -1)
    a1 = gelu(z1)
    logits = a1 @ w2 + b2.reshape(1, -1)

    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted, dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(targets.shape[0]), targets]).mean()

    dlogits = probs.copy()
    dlogits[np.arange(targets.shape[0]), targets] -= np.float32(1.0)
    dlogits /= np.float32(targets.shape[0])

    da1 = dlogits @ w2.T
    dw2 = a1.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dz1 = gelu_backward(z1, da1)
    dw1 = x.T @ dz1
    db1 = dz1.sum(axis=0)
    return loss, (dw1, db1, dw2, db2)


def main():
    out_dir = "tests/mlp_training"
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260523)
    batch = 3
    hidden = 4
    mid = 5
    vocab = 6
    lr = np.float32(0.05)

    x = rng.normal(0.0, 0.5, size=(batch, hidden)).astype(np.float32)
    w1 = rng.normal(0.0, 0.4, size=(hidden, mid)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(mid,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.4, size=(mid, vocab)).astype(np.float32)
    b2 = rng.normal(0.0, 0.1, size=(vocab,)).astype(np.float32)
    targets = np.array([1, 4, 0], dtype=np.int32)

    before_loss, (dw1, db1, dw2, db2) = loss_and_grads(x, w1, b1, w2, b2, targets)

    w1_updated = w1 - lr * dw1
    b1_updated = b1 - lr * db1
    w2_updated = w2 - lr * dw2
    b2_updated = b2 - lr * db2
    after_loss, _ = loss_and_grads(x, w1_updated, b1_updated, w2_updated, b2_updated, targets)

    save(f"{out_dir}/x.bin", x)
    save(f"{out_dir}/w1.bin", w1)
    save(f"{out_dir}/b1.bin", b1)
    save(f"{out_dir}/w2.bin", w2)
    save(f"{out_dir}/b2.bin", b2)
    save(f"{out_dir}/targets.bin", targets)
    save(f"{out_dir}/w1_updated_ref.bin", w1_updated.astype(np.float32))
    save(f"{out_dir}/b1_updated_ref.bin", b1_updated.astype(np.float32))
    save(f"{out_dir}/w2_updated_ref.bin", w2_updated.astype(np.float32))
    save(f"{out_dir}/b2_updated_ref.bin", b2_updated.astype(np.float32))
    np.array([before_loss, after_loss], dtype=np.float32).tofile(f"{out_dir}/loss_ref.bin")

    print(f"MLP training step vectors generated. loss {before_loss:.6f} -> {after_loss:.6f}")


if __name__ == "__main__":
    main()
