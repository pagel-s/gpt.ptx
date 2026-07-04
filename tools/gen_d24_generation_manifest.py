"""Write (or remove) the runtime generation manifest.

When D24_GENERATION_MAX_NEW_TOKENS is set, this writes
{prefix}_generation_manifest.bin so the runtime plan skeleton owns the
autoregressive loop: greedy token selection and the multi-token forward replay
happen inside one assembly/PTX process invocation. Without the env var the
manifest is removed so ordinary train/infer invocations stay single-pass.

Manifest layout: magic b"D24GENM3", then max_new_tokens, argmax_vocab, top_k,
temperature_f32_bits, rng_seed, flags, prompt_len as little-endian qwords.
flags bit0 = stochastic sampling (0 selects greedy argmax regardless of
top_k; 1 samples from the top_k logits at the given temperature using the
runtime's xorshift64* generator seeded with rng_seed). flags bit1 selects
incremental KV-cache decode: the runtime prefills prompt_len tokens through
its single-token pipeline and generates each new token with one single-row
forward instead of a full-window replay (prompt_len + max_new_tokens must
fit the bounded window).
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from gen_benchmark_schedule import I64_FIELDS, LAYER_FORWARD_PLAN_FIELDS

ROOT = Path("tests/benchmark_schedule")
MAGIC = b"D24GENM3"
GEN_TOP_K_MAX = 64


def main() -> None:
    prefix = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
    manifest = ROOT / f"{prefix}_generation_manifest.bin"
    raw = os.environ.get("D24_GENERATION_MAX_NEW_TOKENS", "").strip()
    if not raw:
        manifest.unlink(missing_ok=True)
        print(f"generation_manifest=removed prefix={prefix}")
        return

    max_new_tokens = int(raw)
    top_k = int(os.environ.get("D24_GENERATION_TOP_K", "1"))
    sample = os.environ.get("D24_GENERATION_SAMPLE", "0") == "1"
    temperature = float(os.environ.get("D24_GENERATION_TEMPERATURE", "1.0"))
    rng_seed = int(os.environ.get("D24_GENERATION_SEED", "42"))
    decode = os.environ.get("D24_GENERATION_KV_DECODE", "0") == "1"
    prompt_len = int(os.environ.get("D24_GENERATION_PROMPT_LEN", "0"))
    bf16 = os.environ.get("D24_GENERATION_BF16", "0") == "1"
    if bf16 and not decode:
        raise SystemExit("bf16 generation requires kv decode mode")
    if max_new_tokens < 1:
        raise SystemExit(f"invalid generation config: max_new_tokens={max_new_tokens}")
    if top_k < 1 or top_k > GEN_TOP_K_MAX:
        raise SystemExit(f"generation top_k must be 1..{GEN_TOP_K_MAX}; got {top_k}")
    if not sample and top_k != 1:
        top_k = 1  # greedy selection ignores the display-time top_k
    if temperature <= 0.0:
        raise SystemExit(f"generation temperature must be positive; got {temperature}")
    schedule = np.fromfile(ROOT / f"{prefix}_schedule_i64.bin", dtype=np.int64)
    argmax_vocab = int(schedule[I64_FIELDS.index("vocab_size")])
    layer_plan = np.fromfile(
        ROOT / f"{prefix}_layer_forward_plan_i64.bin", dtype=np.int64
    ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
    bounded_rows = int(layer_plan[0, LAYER_FORWARD_PLAN_FIELDS.index("token_rows")])
    if decode:
        if prompt_len < 1 or prompt_len + max_new_tokens > bounded_rows:
            raise SystemExit(
                "kv decode needs 1 <= prompt_len and prompt_len + max_new "
                f"<= {bounded_rows}; got prompt_len={prompt_len} "
                f"max_new={max_new_tokens}"
            )

    temperature_bits = struct.unpack("<I", struct.pack("<f", temperature))[0]
    manifest.write_bytes(
        MAGIC
        + struct.pack(
            "<qqqqqqq",
            max_new_tokens,
            argmax_vocab,
            top_k,
            temperature_bits,
            rng_seed,
            (1 if sample else 0) | (2 if decode else 0) | (4 if bf16 else 0),
            prompt_len,
        )
    )
    print(
        f"generation_manifest={manifest} max_new_tokens={max_new_tokens} "
        f"argmax_vocab={argmax_vocab} top_k={top_k} sample={int(sample)} "
        f"temperature={temperature} seed={rng_seed} "
        f"decode={int(decode)} prompt_len={prompt_len} bf16={int(bf16)}"
    )


if __name__ == "__main__":
    main()
