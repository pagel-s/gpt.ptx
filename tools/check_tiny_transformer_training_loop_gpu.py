from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import (
    CHECKPOINT_INDEX_FIELDS,
    CHECKPOINT_STATES,
    PARAM_NAMES,
    OPTIMIZER_SCHEDULE_FIELDS,
    RUNTIME_SCHEDULE_FIELDS,
    STEPS,
    VAL_STEPS,
    checkpoint_index,
    optimizer_schedule,
    runtime_schedule,
)


ROOT = Path("tests/tiny_transformer_training_loop")
THRESHOLD = 5e-3
LOSS_THRESHOLD = 5e-3


def read_f32(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def ref_file(name, state):
    if state == "param":
        return f"{name}_final_ref.bin"
    return f"{name}_{state}_final_ref.bin"


def check_close(name, ref, got, threshold=THRESHOLD):
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= threshold else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={threshold:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def check_losses():
    ref = np.fromfile(ROOT / "loss_ref.bin", dtype=np.float32).reshape(STEPS, 2)[:, 0]
    got = np.fromfile(ROOT / "loss_before_gpu.bin", dtype=np.float32)
    if ref.shape != got.shape:
        raise SystemExit(f"loss_before: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= LOSS_THRESHOLD else "FAIL"
    print(
        f"loss_before: {status} max_abs={max_abs:.6e} "
        f"threshold={LOSS_THRESHOLD:.6e}"
    )
    if status != "PASS":
        raise SystemExit(1)


def check_training_time():
    elapsed_ns = np.fromfile(ROOT / "train_time_ns_gpu.bin", dtype=np.uint64)
    if elapsed_ns.shape != (1,):
        raise SystemExit(f"train_time_ns_gpu.bin shape mismatch: {elapsed_ns.shape}")
    status = "PASS" if int(elapsed_ns[0]) > 0 else "FAIL"
    print(f"train_time_ns: {status} elapsed_ns={int(elapsed_ns[0])}")
    if status != "PASS":
        raise SystemExit(1)


def check_runtime_schedule():
    ref = runtime_schedule()
    if ref.shape != (len(RUNTIME_SCHEDULE_FIELDS),):
        raise SystemExit(f"runtime_schedule reference shape mismatch: {ref.shape}")
    got = np.fromfile(ROOT / "runtime_schedule_checked_i64.bin", dtype=np.int64)
    if got.shape != ref.shape:
        raise SystemExit(f"runtime_schedule_checked_i64.bin shape mismatch: {got.shape}")
    if not np.array_equal(ref, got):
        raise SystemExit(
            "runtime_schedule_checked_i64.bin mismatch "
            f"ref={ref.tolist()} got={got.tolist()}"
        )
    values = dict(zip(RUNTIME_SCHEDULE_FIELDS, got.tolist()))
    if values["loss_bytes"] != (ROOT / "loss_before_gpu.bin").stat().st_size:
        raise SystemExit("loss_before_gpu.bin byte size does not match runtime schedule")
    if values["val_loss_bytes"] != (ROOT / "val_loss_gpu.bin").stat().st_size:
        raise SystemExit("val_loss_gpu.bin byte size does not match runtime schedule")
    if values["checkpoint_bytes"] != (ROOT / "checkpoint_final_gpu.bin").stat().st_size:
        raise SystemExit("checkpoint_final_gpu.bin byte size does not match runtime schedule")
    if values["optimizer_schedule_bytes"] != (ROOT / "optimizer_schedule_checked_f32.bin").stat().st_size:
        raise SystemExit("optimizer_schedule_checked_f32.bin byte size does not match runtime schedule")
    print("runtime_schedule_checked: PASS")


def check_optimizer_schedule():
    ref = optimizer_schedule()
    if ref.shape != (STEPS, len(OPTIMIZER_SCHEDULE_FIELDS)):
        raise SystemExit(f"optimizer_schedule reference shape mismatch: {ref.shape}")
    got = np.fromfile(ROOT / "optimizer_schedule_checked_f32.bin", dtype=np.float32).reshape(ref.shape)
    if not np.array_equal(ref, got):
        raise SystemExit(
            "optimizer_schedule_checked_f32.bin mismatch "
            f"ref={ref.reshape(-1).tolist()} got={got.reshape(-1).tolist()}"
        )
    print("optimizer_schedule_checked: PASS")


def check_checkpoint_states():
    index = checkpoint_index()
    if index.shape != (len(PARAM_NAMES) * len(CHECKPOINT_STATES), len(CHECKPOINT_INDEX_FIELDS)):
        raise SystemExit(f"checkpoint index reference shape mismatch: {index.shape}")
    got = read_f32("checkpoint_final_gpu.bin")

    for row in index:
        tensor_id, state_id, _, _, checkpoint_offset, count, _, _, _, _, _ = row
        name = PARAM_NAMES[int(tensor_id)]
        state = CHECKPOINT_STATES[int(state_id)]
        start = int(checkpoint_offset)
        end = start + int(count)
        ref = read_f32(ref_file(name, state))
        check_close(f"{name}_{state}_final", ref, got[start:end])


def check_validation():
    ref = np.fromfile(ROOT / "val_loss_ref.bin", dtype=np.float32)
    got = np.fromfile(ROOT / "val_loss_gpu.bin", dtype=np.float32)
    if ref.shape != (VAL_STEPS,):
        raise SystemExit(f"val_loss_ref.bin shape mismatch: {ref.shape}")
    if got.shape != ref.shape:
        raise SystemExit(f"val_loss: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= LOSS_THRESHOLD else "FAIL"
    print(
        f"val_loss: {status} max_abs={max_abs:.6e} "
        f"threshold={LOSS_THRESHOLD:.6e}"
    )
    if status != "PASS":
        raise SystemExit(1)

    ref_bpb = np.fromfile(ROOT / "val_bpb_ref.bin", dtype=np.float32)
    got_bpb = (got / np.float32(np.log(2.0))).astype(np.float32)
    max_abs = float(np.max(np.abs(ref_bpb - got_bpb))) if ref_bpb.size else 0.0
    status = "PASS" if max_abs <= LOSS_THRESHOLD else "FAIL"
    print(
        f"val_bpb: {status} max_abs={max_abs:.6e} "
        f"threshold={LOSS_THRESHOLD:.6e}"
    )
    if status != "PASS":
        raise SystemExit(1)

    ref_loss_mean = np.fromfile(ROOT / "val_loss_mean_ref.bin", dtype=np.float32)
    got_loss_mean = np.array([got.mean()], dtype=np.float32)
    max_abs = float(np.max(np.abs(ref_loss_mean - got_loss_mean)))
    status = "PASS" if max_abs <= LOSS_THRESHOLD else "FAIL"
    print(
        f"val_loss_mean: {status} max_abs={max_abs:.6e} "
        f"threshold={LOSS_THRESHOLD:.6e}"
    )
    if status != "PASS":
        raise SystemExit(1)

    ref_bpb_mean = np.fromfile(ROOT / "val_bpb_mean_ref.bin", dtype=np.float32)
    got_bpb_mean = np.array([got_bpb.mean()], dtype=np.float32)
    max_abs = float(np.max(np.abs(ref_bpb_mean - got_bpb_mean)))
    status = "PASS" if max_abs <= LOSS_THRESHOLD else "FAIL"
    print(
        f"val_bpb_mean: {status} max_abs={max_abs:.6e} "
        f"threshold={LOSS_THRESHOLD:.6e}"
    )
    if status != "PASS":
        raise SystemExit(1)


def main():
    check_runtime_schedule()
    check_optimizer_schedule()
    check_losses()
    check_training_time()
    check_validation()
    check_checkpoint_states()


if __name__ == "__main__":
    main()
