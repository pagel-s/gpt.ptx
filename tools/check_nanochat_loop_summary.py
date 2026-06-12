from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import STEPS, VAL_STEPS


ROOT = Path("tests/tiny_transformer_training_loop")
SUMMARY = ROOT / "nanochat_loop_summary.txt"
TEXT_TOL = 5e-6
TIME_TOL = 5e-10


def parse_summary():
    lines = SUMMARY.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "wandb: Run summary:":
        raise SystemExit("summary header mismatch")

    values = {}
    for line in lines[1:]:
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3 or not parts[0].endswith(":"):
            raise SystemExit(f"malformed summary line: {line!r}")
        values[f"{parts[0][:-1]}:{parts[1]}"] = parts[2]
    return values


def require_float(values, key):
    if key not in values:
        raise SystemExit(f"missing summary field: {key}")
    value = float(values[key])
    if not np.isfinite(value):
        raise SystemExit(f"summary field is not finite: {key}")
    return value


def check_close(name, got, ref, tol=TEXT_TOL):
    max_abs = abs(float(got) - float(ref))
    status = "PASS" if max_abs <= tol else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    values = parse_summary()

    step = int(values.get("wandb:step", "-1"))
    if step != STEPS:
        raise SystemExit(f"summary step mismatch: expected {STEPS}, got {step}")
    val_batches = int(values.get("minimalgpt:val_batches", "-1"))
    if val_batches != VAL_STEPS:
        raise SystemExit(
            f"summary val_batches mismatch: expected {VAL_STEPS}, got {val_batches}"
        )
    print(f"summary_val_batches: PASS value={val_batches}")

    elapsed_ns = np.fromfile(ROOT / "train_time_ns_gpu.bin", dtype=np.uint64)
    if elapsed_ns.shape != (1,) or int(elapsed_ns[0]) <= 0:
        raise SystemExit("train_time_ns_gpu.bin must contain one positive uint64")
    check_close(
        "summary_total_training_time",
        require_float(values, "wandb:total_training_time"),
        int(elapsed_ns[0]) / 1_000_000_000.0,
        TIME_TOL,
    )

    losses = np.fromfile(ROOT / "loss_before_gpu.bin", dtype=np.float32)
    val_loss = np.fromfile(ROOT / "val_loss_gpu.bin", dtype=np.float32)
    if losses.shape != (STEPS,):
        raise SystemExit(f"loss_before_gpu.bin shape mismatch: {losses.shape}")
    if val_loss.shape != (VAL_STEPS,):
        raise SystemExit(f"val_loss_gpu.bin shape mismatch: {val_loss.shape}")

    check_close(
        "summary_train_loss_first",
        require_float(values, "minimalgpt:train_loss_first"),
        losses[0],
    )
    check_close(
        "summary_train_loss_last",
        require_float(values, "minimalgpt:train_loss_last"),
        losses[-1],
    )
    check_close(
        "summary_train_loss_min",
        require_float(values, "minimalgpt:train_loss_min"),
        np.min(losses),
    )
    check_close(
        "summary_val_loss",
        require_float(values, "minimalgpt:val_loss"),
        val_loss.mean().astype(np.float32),
    )
    check_close(
        "summary_val_bpb",
        require_float(values, "minimalgpt:val_bpb"),
        (val_loss / np.float32(np.log(2.0))).mean().astype(np.float32),
    )

    if values.get("minimalgpt:core_metric") != "N/A":
        raise SystemExit("summary core_metric must remain N/A for the tiny local loop")
    print("summary_core_metric: PASS value=N/A")


if __name__ == "__main__":
    main()
