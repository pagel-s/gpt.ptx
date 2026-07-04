from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ACTIVATION_WORKSPACE_PLAN_FIELDS,
    D24_MICROBATCH_PLAN_FIELDS,
)


ROOT = Path("tests/benchmark_schedule")
PLAN_NAME = "nanochat_d24_speedrun_microbatch_plan_i64.bin"
ACTIVATION_PLAN_NAME = "nanochat_d24_speedrun_activation_workspace_plan_i64.bin"


def read_i32(name):
    return np.fromfile(ROOT / name, dtype=np.int32)


def read_i64(name):
    return np.fromfile(ROOT / name, dtype=np.int64)


def check_array(name, observed_name, expected_name):
    observed = read_i32(observed_name)
    expected = read_i32(expected_name)
    if observed.shape != expected.shape:
        raise SystemExit(
            f"{name} shape mismatch: observed={observed.shape} expected={expected.shape}"
        )
    if not np.array_equal(observed, expected):
        mismatch = int(np.nonzero(observed != expected)[0][0])
        raise SystemExit(
            f"{name} mismatch at {mismatch}: "
            f"observed={int(observed[mismatch])} expected={int(expected[mismatch])}"
        )
    return observed


def main():
    plan = read_i64(PLAN_NAME).reshape(-1, len(D24_MICROBATCH_PLAN_FIELDS))
    activation_plan = read_i64(ACTIVATION_PLAN_NAME).reshape(
        -1, len(ACTIVATION_WORKSPACE_PLAN_FIELDS)
    )
    token_slot = int(activation_plan[0, 3])
    target_slot = int(activation_plan[1, 3])
    meta = read_i64("d24_microbatch_meta_i64.bin")
    gpu_meta = read_i64("d24_microbatch_gpu_meta_i64.bin")
    expected_meta_shape = (plan.shape[0], 14)
    if meta.shape != (plan.shape[0] * 14,):
        raise SystemExit(f"metadata shape mismatch: {meta.shape}")
    if gpu_meta.shape != (plan.shape[0] * 14,):
        raise SystemExit(f"GPU metadata shape mismatch: {gpu_meta.shape}")
    meta = meta.reshape(expected_meta_shape)
    gpu_meta = gpu_meta.reshape(expected_meta_shape)
    if not np.array_equal(meta[:, :12], gpu_meta[:, :12]):
        raise SystemExit(
            f"GPU metadata mismatch: observed={gpu_meta.tolist()} expected={meta.tolist()}"
        )
    if not np.all(gpu_meta[:, 10] == token_slot):
        raise SystemExit("GPU metadata token slot mismatch")
    if not np.all(gpu_meta[:, 11] == target_slot):
        raise SystemExit("GPU metadata target slot mismatch")

    token_counts = plan[:, 7].astype(np.int64)
    if np.unique(token_counts).shape != (1,):
        raise SystemExit("expected equal token counts for bounded microbatch check")
    token_count = int(token_counts[0])
    expected_shape = (plan.shape[0], token_count)

    train_corpus = read_i32("d24_microbatch_train_corpus_i32.bin")
    val_corpus = read_i32("d24_microbatch_val_corpus_i32.bin")
    for split_id, corpus in ((0, train_corpus), (1, val_corpus)):
        split_rows = plan[plan[:, 0] == split_id]
        expected_corpus_values = int(np.max(split_rows[:, 4] + split_rows[:, 7]) + 1)
        if corpus.shape != (expected_corpus_values,):
            raise SystemExit(
                f"split {split_id} corpus shape mismatch: observed={corpus.shape} "
                f"expected={(expected_corpus_values,)}"
            )

    row31 = plan[31]
    row31_corpus = train_corpus if int(row31[0]) == 0 else val_corpus
    row31_offset = int(row31[4])
    slice_ref = read_i32("d24_microbatch_slice_i32.bin")
    row31_slice = row31_corpus[row31_offset : row31_offset + int(row31[7]) + 1]
    if not np.array_equal(row31_slice, slice_ref):
        raise SystemExit("compatibility row-31 slice does not match corpus")

    tokens = check_array(
        "D24 microbatch tokens",
        "d24_microbatch_tokens_gpu_i32.bin",
        "d24_microbatch_tokens_ref_i32.bin",
    )
    targets = check_array(
        "D24 microbatch targets",
        "d24_microbatch_targets_gpu_i32.bin",
        "d24_microbatch_targets_ref_i32.bin",
    )
    if tokens.shape != (plan.shape[0] * token_count,):
        raise SystemExit(
            f"token output shape mismatch: observed={tokens.shape} "
            f"expected={(plan.shape[0] * token_count,)}"
        )
    if targets.shape != (plan.shape[0] * token_count,):
        raise SystemExit(
            f"target output shape mismatch: observed={targets.shape} "
            f"expected={(plan.shape[0] * token_count,)}"
        )
    tokens = tokens.reshape(expected_shape)
    targets = targets.reshape(expected_shape)
    token_sums = (
        tokens.astype(np.int64).sum(axis=1) & np.int64(0x7FFFFFFFFFFFFFFF)
    )
    target_sums = (
        targets.astype(np.int64).sum(axis=1) & np.int64(0x7FFFFFFFFFFFFFFF)
    )
    observed_sums = np.stack([gpu_meta[:, 12], gpu_meta[:, 13]], axis=1)
    expected_sums = np.stack([token_sums, target_sums], axis=1)
    if not np.array_equal(observed_sums, expected_sums):
        raise SystemExit(
            "GPU checksum metadata mismatch: "
            f"observed={observed_sums.tolist()} expected={expected_sums.tolist()}"
        )
    print(
        "D24 microbatch materialization checks passed; "
        f"rows={plan.shape[0]} train_rows={int(np.sum(plan[:, 0] == 0))} "
        f"val_rows={int(np.sum(plan[:, 0] == 1))} tokens_per_row={token_count} "
        f"token_slot={token_slot} target_slot={target_slot}"
    )


if __name__ == "__main__":
    main()
