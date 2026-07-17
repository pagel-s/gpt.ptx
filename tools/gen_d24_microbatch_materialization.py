import os
from pathlib import Path

import numpy as np

from gen_benchmark_schedule import (
    ACTIVATION_WORKSPACE_PLAN_FIELDS,
    D24_MICROBATCH_PLAN_FIELDS,
    I64_FIELDS,
)


ROOT = Path("tests/benchmark_schedule")
BENCHMARK_PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
PLAN_NAME = f"{BENCHMARK_PREFIX}_microbatch_plan_i64.bin"
ACTIVATION_PLAN_NAME = f"{BENCHMARK_PREFIX}_activation_workspace_plan_i64.bin"
SCHEDULE_NAME = f"{BENCHMARK_PREFIX}_schedule_i64.bin"
META_VALUES = 14


def profile_vocab_size():
    path = ROOT / SCHEDULE_NAME
    if not path.exists():
        raise SystemExit(f"missing schedule i64 file: {path}")
    values = np.fromfile(path, dtype=np.int64)
    if values.size != len(I64_FIELDS):
        raise SystemExit(f"{path} shape mismatch: {values.shape}")
    return int(values[I64_FIELDS.index("vocab_size")])


def prompt_tokens(vocab_size):
    raw = os.environ.get("D24_MICROBATCH_PROMPT_TOKENS", "").strip()
    if not raw:
        return None
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        token = int(part)
        if token < 0 or token >= vocab_size:
            raise SystemExit(f"prompt token {token} outside 0..{vocab_size - 1}")
        values.append(token)
    if not values:
        raise SystemExit("D24_MICROBATCH_PROMPT_TOKENS did not contain any tokens")
    return np.asarray(values, dtype=np.int32)


def token_values(absolute_positions, vocab_size):
    return (
        (absolute_positions * np.int64(17) + np.int64(23)) % np.int64(vocab_size)
    ).astype(np.int32)


def dataset_tokens(vocab_size):
    """Real-dataset plugin. Set D24_DATASET_TOKENS to a flat int32 token file (one
    token id per int32, ids folded into 0..vocab-1) to train on real data instead of
    the synthetic (pos*17+23)%vocab corpus. Any tokenizer works -- point the env at
    its token dump (see tools/make_dataset.py). Returns the token array or None."""
    path = os.environ.get("D24_DATASET_TOKENS", "").strip()
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"D24_DATASET_TOKENS file not found: {p}")
    toks = np.fromfile(p, dtype=np.int32)
    if toks.size == 0:
        raise SystemExit(f"D24_DATASET_TOKENS file is empty: {p}")
    # fold any tokenizer's vocab into the model's bounded vocab (real ids that exceed
    # 32768 collide; a native <=vocab tokenizer avoids this but this keeps real text).
    toks = np.mod(toks.astype(np.int64), np.int64(vocab_size)).astype(np.int32)
    return toks


def fill_corpus(real_tokens, size):
    """Tile/truncate the real token stream to exactly `size` tokens."""
    if real_tokens.size >= size:
        return real_tokens[:size].copy()
    reps = (size + real_tokens.size - 1) // real_tokens.size
    return np.tile(real_tokens, reps)[:size].copy()


def main():
    plan = np.fromfile(ROOT / PLAN_NAME, dtype=np.int64).reshape(
        -1, len(D24_MICROBATCH_PLAN_FIELDS)
    )
    activation_plan = np.fromfile(ROOT / ACTIVATION_PLAN_NAME, dtype=np.int64).reshape(
        -1, len(ACTIVATION_WORKSPACE_PLAN_FIELDS)
    )
    token_slot = int(activation_plan[0, 3])
    target_slot = int(activation_plan[1, 3])

    token_counts = plan[:, 7].astype(np.int64)
    if not np.all(token_counts > 0):
        raise SystemExit("invalid non-positive token count in microbatch plan")
    if np.unique(token_counts).shape != (1,):
        raise SystemExit("microbatch materialization expects bounded equal-size rows")
    token_count = int(token_counts[0])

    vocab_size = profile_vocab_size()
    prompt = prompt_tokens(vocab_size)
    dataset = dataset_tokens(vocab_size)   # real-data plugin (None => synthetic)
    split_bases = {}
    corpora = {}
    for split_id, output_name in (
        (0, "d24_microbatch_train_corpus_i32.bin"),
        (1, "d24_microbatch_val_corpus_i32.bin"),
    ):
        split_rows = plan[plan[:, 0] == split_id]
        if split_rows.size == 0:
            raise SystemExit(f"missing split {split_id} rows")
        split_base = int(split_rows[:, 5].min())
        max_local_end = int(np.max(split_rows[:, 4] + split_rows[:, 7]))
        local_positions = np.arange(max_local_end + 1, dtype=np.int64)
        if dataset is not None:
            # real data: train uses the head of the stream, val uses a disjoint tail
            # (or a fold if the file is short) so held-out eval isn't the train text.
            if split_id == 0:
                corpora[split_id] = fill_corpus(dataset, max_local_end + 1)
            else:
                tail = dataset[dataset.size // 2 :] if dataset.size > 4 else dataset
                corpora[split_id] = fill_corpus(tail, max_local_end + 1)
        else:
            corpora[split_id] = token_values(
                np.int64(split_base) + local_positions, vocab_size
            )
        if split_id == 0 and prompt is not None:
            if prompt.size > corpora[split_id].size:
                raise SystemExit(
                    "prompt token count exceeds generated train corpus size: "
                    f"{prompt.size} > {corpora[split_id].size}"
                )
            corpora[split_id][: prompt.size] = prompt
        split_bases[split_id] = split_base

    tokens_by_row = []
    targets_by_row = []
    meta_rows = []
    for row_index, row in enumerate(plan):
        split_id = int(row[0])
        token_count = int(row[7])
        stream_offset = int(row[5])
        target_offset = int(row[6])
        if int(row[1]) != row_index:
            raise SystemExit(f"bad row ordinal at {row_index}: {int(row[1])}")
        if target_offset != stream_offset + 1:
            raise SystemExit(f"bad target offset at row {row_index}")

        local_offset = int(row[4])
        if split_id in corpora:
            corpus = corpora[split_id]
            staged_slice = corpus[local_offset : local_offset + token_count + 1]
            if staged_slice.shape != (token_count + 1,):
                raise SystemExit(f"bad staged slice shape at row {row_index}")

            if prompt is None and dataset is None:
                absolute_positions = stream_offset + np.arange(token_count + 1, dtype=np.int64)
                expected_slice = token_values(absolute_positions, vocab_size)
                if not np.array_equal(staged_slice, expected_slice):
                    raise SystemExit(f"corpus slice mismatch at row {row_index}")
        else:
            # DP-masked skip row (dp_mask_microbatch_plan sets SPLIT_ID to a sentinel
            # not in {0,1}). The runtime skips every SPLIT_ID!=0 row, so this row's data
            # is never read -- stage zeros to keep the per-row-index alignment of
            # tokens_by_row / targets_by_row (which the runtime indexes by ordinal).
            staged_slice = np.zeros(token_count + 1, dtype=corpora[0].dtype)

        tokens = staged_slice[:-1].copy()
        targets = staged_slice[1:].copy()
        tokens_by_row.append(tokens)
        targets_by_row.append(targets)
        meta_rows.append(
            [
                row_index,
                split_id,
                int(row[2]),
                int(row[3]),
                stream_offset,
                target_offset,
                token_count,
                int(row[9]),
                int(row[10]),
                int(row[11]),
                token_slot,
                target_slot,
                int(tokens.sum(dtype=np.int64) & np.int64(0x7FFFFFFFFFFFFFFF)),
                int(targets.sum(dtype=np.int64) & np.int64(0x7FFFFFFFFFFFFFFF)),
            ]
        )

    tokens = np.vstack(tokens_by_row).astype(np.int32)
    targets = np.vstack(targets_by_row).astype(np.int32)
    meta = np.asarray(meta_rows, dtype=np.int64)

    train_row_indices = np.flatnonzero(plan[:, 0] == 0)
    if train_row_indices.size == 0:
        raise SystemExit("missing train microbatch rows")
    smoke_row_index = int(train_row_indices[train_row_indices <= 31][-1])
    smoke_row = plan[smoke_row_index]
    smoke_local_offset = int(smoke_row[4])
    smoke_token_count = int(smoke_row[7])
    smoke_slice = corpora[int(smoke_row[0])][
        smoke_local_offset : smoke_local_offset + smoke_token_count + 1
    ]

    corpora[0].tofile(ROOT / "d24_microbatch_train_corpus_i32.bin")
    corpora[1].tofile(ROOT / "d24_microbatch_val_corpus_i32.bin")
    corpora[0].tofile(ROOT / "d24_microbatch_corpus_i32.bin")
    smoke_slice.tofile(ROOT / "d24_microbatch_slice_i32.bin")
    tokens.tofile(ROOT / "d24_microbatch_tokens_ref_i32.bin")
    targets.tofile(ROOT / "d24_microbatch_targets_ref_i32.bin")
    meta.tofile(ROOT / "d24_microbatch_meta_i64.bin")
    print(
        f"{BENCHMARK_PREFIX} microbatch materialization vectors generated; "
        f"rows={plan.shape[0]} train_stream_tokens={corpora[0].size} "
        f"val_stream_tokens={corpora[1].size} tokens_per_row={token_counts[0]}"
    )


if __name__ == "__main__":
    main()
