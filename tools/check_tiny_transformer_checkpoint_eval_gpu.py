from pathlib import Path

import numpy as np


ROOT = Path("tests/tiny_transformer_training_loop")
THRESHOLD = 5e-3


def read_f32(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def check_close(name, ref, got):
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={THRESHOLD:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    losses = read_f32("checkpoint_eval_val_loss_gpu.bin")
    ref_losses = read_f32("val_loss_ref.bin")
    check_close("checkpoint_eval_gpu_val_loss", ref_losses, losses)

    bpb = (losses / np.float32(np.log(2.0))).astype(np.float32)
    ref_bpb = read_f32("val_bpb_ref.bin")
    check_close("checkpoint_eval_gpu_val_bpb", ref_bpb, bpb)
    check_close(
        "checkpoint_eval_gpu_val_loss_mean",
        read_f32("val_loss_mean_ref.bin"),
        np.array([losses.mean()], dtype=np.float32),
    )
    check_close(
        "checkpoint_eval_gpu_val_bpb_mean",
        read_f32("val_bpb_mean_ref.bin"),
        np.array([bpb.mean()], dtype=np.float32),
    )


if __name__ == "__main__":
    main()
