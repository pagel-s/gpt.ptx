from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import STEPS, VAL_STEPS


ROOT = Path("tests/tiny_transformer_training_loop")
SUMMARY = ROOT / "nanochat_loop_summary.txt"


def main():
    losses = np.fromfile(ROOT / "loss_before_gpu.bin", dtype=np.float32)
    val_loss = np.fromfile(ROOT / "val_loss_gpu.bin", dtype=np.float32)
    elapsed_ns = np.fromfile(ROOT / "train_time_ns_gpu.bin", dtype=np.uint64)
    if losses.shape != (STEPS,):
        raise SystemExit(f"loss_before_gpu.bin shape mismatch: {losses.shape}")
    if val_loss.shape != (VAL_STEPS,):
        raise SystemExit(f"val_loss_gpu.bin shape mismatch: {val_loss.shape}")
    if elapsed_ns.shape != (1,):
        raise SystemExit(f"train_time_ns_gpu.bin shape mismatch: {elapsed_ns.shape}")
    if int(elapsed_ns[0]) <= 0:
        raise SystemExit("training elapsed time must be positive")
    if not np.all(np.isfinite(losses)):
        raise SystemExit("training losses must be finite")
    if not np.all(np.isfinite(val_loss)):
        raise SystemExit("validation loss must be finite")

    total_training_time = int(elapsed_ns[0]) / 1_000_000_000.0
    val_loss_mean = float(val_loss.mean().astype(np.float32))
    val_bpb = float((val_loss / np.float32(np.log(2.0))).mean().astype(np.float32))
    text = "\n".join(
        [
            "wandb: Run summary:",
            f"wandb: step {STEPS}",
            f"wandb: total_training_time {total_training_time:.9f}",
            f"minimalgpt: train_loss_first {float(losses[0]):.6f}",
            f"minimalgpt: train_loss_last {float(losses[-1]):.6f}",
            f"minimalgpt: train_loss_min {float(np.min(losses)):.6f}",
            f"minimalgpt: val_batches {VAL_STEPS}",
            f"minimalgpt: val_loss {val_loss_mean:.6f}",
            f"minimalgpt: val_bpb {val_bpb:.6f}",
            "minimalgpt: core_metric N/A",
            "",
        ]
    )
    SUMMARY.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
