from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import (
    VAL_STEPS,
    run_validation,
    unpack_checkpoint,
    val_shard,
)


ROOT = Path("tests/tiny_transformer_training_loop")
THRESHOLD = 5e-3


def read_f32(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def save(path, array):
    array.astype(array.dtype).tofile(path)


def check_close(name, ref, got):
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={THRESHOLD:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    checkpoint = read_f32("checkpoint_final_gpu.bin")
    params, _, _ = unpack_checkpoint(checkpoint)
    _, _, val_losses, val_bpb = run_validation(params, val_shard())

    if val_losses.shape != (VAL_STEPS,):
        raise SystemExit(f"checkpoint eval loss shape mismatch: {val_losses.shape}")

    save(ROOT / "checkpoint_eval_val_loss.bin", val_losses)
    save(ROOT / "checkpoint_eval_val_bpb.bin", val_bpb)
    save(ROOT / "checkpoint_eval_val_loss_mean.bin", np.array([val_losses.mean()], dtype=np.float32))
    save(ROOT / "checkpoint_eval_val_bpb_mean.bin", np.array([val_bpb.mean()], dtype=np.float32))

    check_close("checkpoint_eval_val_loss", read_f32("val_loss_ref.bin"), val_losses)
    check_close("checkpoint_eval_val_bpb", read_f32("val_bpb_ref.bin"), val_bpb)
    check_close(
        "checkpoint_eval_val_loss_mean",
        read_f32("val_loss_mean_ref.bin"),
        np.array([val_losses.mean()], dtype=np.float32),
    )
    check_close(
        "checkpoint_eval_val_bpb_mean",
        read_f32("val_bpb_mean_ref.bin"),
        np.array([val_bpb.mean()], dtype=np.float32),
    )


if __name__ == "__main__":
    main()
