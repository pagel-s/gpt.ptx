from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import (
    CHECKPOINT_INDEX_FIELDS,
    CHECKPOINT_STATES,
    PARAM_NAMES,
    checkpoint_index,
    checkpoint_meta,
)


ROOT = Path("tests/tiny_transformer_training_loop")
THRESHOLD = 5e-3


def read_f32(name):
    return np.fromfile(ROOT / name, dtype=np.float32)


def read_i32(name):
    return np.fromfile(ROOT / name, dtype=np.int32)


def read_i64(name):
    return np.fromfile(ROOT / name, dtype=np.int64)


def ref_file(name, state):
    if state == "param":
        return f"{name}_final_ref.bin"
    return f"{name}_{state}_final_ref.bin"


def check_close(name, ref, got):
    if ref.shape != got.shape:
        raise SystemExit(f"{name}: shape mismatch ref={ref.shape} got={got.shape}")
    max_abs = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    status = "PASS" if max_abs <= THRESHOLD else "FAIL"
    print(f"{name}: {status} max_abs={max_abs:.6e} threshold={THRESHOLD:.6e}")
    if status != "PASS":
        raise SystemExit(1)


def main():
    meta = read_i32("checkpoint_meta_i32.bin")
    expected_meta = checkpoint_meta()
    if not np.array_equal(meta, expected_meta):
        raise SystemExit(
            f"checkpoint meta mismatch ref={expected_meta.tolist()} got={meta.tolist()}"
        )

    index = read_i64("checkpoint_index_i64.bin").reshape(-1, len(CHECKPOINT_INDEX_FIELDS))
    expected_index = checkpoint_index()
    if not np.array_equal(index, expected_index):
        raise SystemExit("checkpoint index mismatch")

    ref = read_f32("checkpoint_final_ref.bin")
    got = read_f32("checkpoint_final_gpu.bin")
    check_close("checkpoint_final", ref, got)

    for row in index:
        tensor_id, state_id, _, _, checkpoint_offset, count, _, _, _, _, _ = row
        name = PARAM_NAMES[int(tensor_id)]
        state = CHECKPOINT_STATES[int(state_id)]
        start = int(checkpoint_offset)
        end = start + int(count)
        tensor_ref = read_f32(ref_file(name, state))
        check_close(f"checkpoint_{name}_{state}", tensor_ref, got[start:end])


if __name__ == "__main__":
    main()
