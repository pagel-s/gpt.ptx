from pathlib import Path

import numpy as np

from gen_tiny_transformer_training_loop import (
    SEQ_LEN,
    STEPS,
    TRAIN_STREAM_TOKENS,
    VAL_STEPS,
    VAL_STREAM_TOKENS,
    batch_from_shard,
    dataset_shard,
    flat_shard,
    split_meta,
    val_shard,
)


OUT_DIR = Path("tests/token_splits")


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(path)


def materialize(prefix, stream, steps):
    tokens = []
    targets = []
    for step in range(steps):
        step_tokens, step_targets = batch_from_shard(stream, step)
        tokens.append(step_tokens)
        targets.append(step_targets)
        save(OUT_DIR / f"{prefix}_tokens_step{step}_ref.bin", step_tokens)
        save(OUT_DIR / f"{prefix}_targets_step{step}_ref.bin", step_targets)
    return (
        np.concatenate(tokens).astype(np.int32),
        np.concatenate(targets).astype(np.int32),
    )


def main():
    dataset = dataset_shard()
    train = flat_shard()
    validation = val_shard()
    if train.shape[0] != TRAIN_STREAM_TOKENS:
        raise SystemExit(f"train stream length mismatch: {train.shape[0]}")
    if validation.shape[0] != VAL_STREAM_TOKENS:
        raise SystemExit(f"validation stream length mismatch: {validation.shape[0]}")

    train_tokens, train_targets = materialize("train", train, STEPS)
    val_tokens, val_targets = materialize("val", validation, VAL_STEPS)

    save(OUT_DIR / "dataset_i32.bin", dataset)
    save(OUT_DIR / "split_meta_i32.bin", split_meta())
    save(OUT_DIR / "train_shard_ref.bin", train)
    save(OUT_DIR / "val_shard_ref.bin", validation)
    save(OUT_DIR / "train_tokens_ref.bin", train_tokens)
    save(OUT_DIR / "train_targets_ref.bin", train_targets)
    save(OUT_DIR / "val_tokens_ref.bin", val_tokens)
    save(OUT_DIR / "val_targets_ref.bin", val_targets)

    print(
        "Token split reader vectors generated: "
        f"train_steps={STEPS} val_steps={VAL_STEPS} seq_len={SEQ_LEN} "
        f"dataset_tokens={dataset.shape[0]}"
    )


if __name__ == "__main__":
    main()
