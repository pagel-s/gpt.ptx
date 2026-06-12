from pathlib import Path

import numpy as np


OUT_DIR = Path("tests/token_batches")
SEQ_LEN = 4
STEPS = 3


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(path)


def main():
    stream = np.array(
        [1, 4, 2, 5, 3, 0, 2, 1, 5, 4, 3, 1, 0],
        dtype=np.int32,
    )
    needed = STEPS * SEQ_LEN + 1
    if stream.shape[0] != needed:
        raise SystemExit(f"stream length must be {needed}, got {stream.shape[0]}")

    tokens = []
    targets = []
    for step in range(STEPS):
        offset = step * SEQ_LEN
        step_tokens = stream[offset : offset + SEQ_LEN].astype(np.int32)
        step_targets = stream[offset + 1 : offset + SEQ_LEN + 1].astype(np.int32)
        tokens.append(step_tokens)
        targets.append(step_targets)
        save(OUT_DIR / f"tokens_step{step}_ref.bin", step_tokens)
        save(OUT_DIR / f"targets_step{step}_ref.bin", step_targets)

    save(OUT_DIR / "shard_i32.bin", stream)
    save(OUT_DIR / "tokens_ref.bin", np.concatenate(tokens).astype(np.int32))
    save(OUT_DIR / "targets_ref.bin", np.concatenate(targets).astype(np.int32))
    save(OUT_DIR / "meta_i32.bin", np.array([STEPS, SEQ_LEN], dtype=np.int32))
    print(
        "Token batch reader vectors generated: "
        f"steps={STEPS} seq_len={SEQ_LEN} stream_tokens={stream.shape[0]}"
    )


if __name__ == "__main__":
    main()
