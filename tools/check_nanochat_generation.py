"""Verify an in-runtime generation record.

The assembly runtime produced {prefix}_generated_tokens_i64.bin and the
per-step final-row logits in {prefix}_generation_logits_f32.bin; this checker
recomputes the greedy argmax per step and confirms the runtime's token
selection. In KV-decode mode (manifest flags bit1) the per-step logits come
from the runtime's incremental single-row pipeline, so this checker also
recomputes the full growing-context forward in numpy from the same weight
files and verifies every recorded logits row against it. It creates no state.
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from gen_benchmark_schedule import LAYER_FORWARD_PLAN_FIELDS

ROOT = Path("tests/benchmark_schedule")


def f32_bits(bits: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", int(bits) & 0xFFFFFFFF), dtype=np.float32)[0]


def manifest_entry_path(runtime_manifest: bytes, index: int) -> str:
    raw = runtime_manifest[16 + index * 256 : 16 + (index + 1) * 256]
    return raw.split(b"\x00", 1)[0].decode()


def round_bf16(values: np.ndarray) -> np.ndarray:
    """Round f32 to bf16 (round-to-nearest-even) and widen back, matching the
    runtime's f32_to_bf16 kernel bit for bit."""
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def decode_reference_logits(prefix: str, tokens: np.ndarray, count: int, prompt_len: int, padded_vocab: int, bf16: bool = False):
    """Recompute the last-row logits for every decode step: step n sees the
    prompt plus the first n generated tokens as a left-aligned growing
    context, exactly like the runtime's KV caches."""
    runtime_manifest = (ROOT / f"{prefix}_runtime_manifest.bin").read_bytes()
    if runtime_manifest[:8] != b"D24RTMF1":
        raise SystemExit("invalid runtime manifest for decode verification")

    def entry_file(index: int, default: str) -> Path:
        path = manifest_entry_path(runtime_manifest, index)
        return Path(path) if path else ROOT / f"{prefix}_{default}"

    plan = np.fromfile(
        entry_file(0, "frontier_parameter_stream_i64.bin"), dtype=np.int64
    ).reshape(-1, 11)
    source_path = entry_file(1, "frontier_parameter_source_f32.bin")
    layer_rows = np.fromfile(
        ROOT / f"{prefix}_layer_forward_plan_i64.bin", dtype=np.int64
    ).reshape(-1, len(LAYER_FORWARD_PLAN_FIELDS))
    dim = int(layer_rows[0, LAYER_FORWARD_PLAN_FIELDS.index("row_stride")])
    heads = int(layer_rows[0, LAYER_FORWARD_PLAN_FIELDS.index("rotary_head_count")])
    head_dim = int(layer_rows[0, LAYER_FORWARD_PLAN_FIELDS.index("rotary_head_dim")])
    wte = np.fromfile(entry_file(2, "lm_head_seed_f32.bin"), dtype=np.float32).reshape(-1, dim)
    lm_head = np.fromfile(entry_file(3, "lm_head_seed_f32.bin"), dtype=np.float32).reshape(-1, dim)
    if bf16:
        lm_head = round_bf16(lm_head)
    resid_scalars = np.fromfile(entry_file(4, "resid_lambda_seed_f32.bin"), dtype=np.float32)
    x0_scalars = np.fromfile(entry_file(5, "x0_lambda_seed_f32.bin"), dtype=np.float32)
    ve_table_path = manifest_entry_path(runtime_manifest, 7)
    ve_lookup_path = manifest_entry_path(runtime_manifest, 8)
    ve_lookup = {}
    if ve_table_path and ve_lookup_path:
        rows = np.fromfile(Path(ve_lookup_path), dtype=np.int64).reshape(-1, 5)
        for row in rows:
            ve_lookup[int(row[0])] = row
    cos_full = np.fromfile(ROOT / f"{prefix}_rotary_cos_seed_f32.bin", dtype=np.float32)
    sin_full = np.fromfile(ROOT / f"{prefix}_rotary_sin_seed_f32.bin", dtype=np.float32)

    weights = {}
    with source_path.open("rb") as handle:
        for row in plan:
            layer_idx, stage = int(row[2]), int(row[3])
            values = int(row[9])
            handle.seek(int(row[8]))
            payload = handle.read(values * 4)
            if len(payload) != values * 4:
                raise SystemExit(f"short weight read: layer={layer_idx} stage={stage}")
            data = np.frombuffer(payload, dtype=np.float32).copy()
            if stage in (0, 1, 2, 3):
                data = data.reshape(dim, dim)
            elif stage == 4:
                data = data.reshape(4 * dim, dim)
            elif stage == 5:
                data = data.reshape(dim, 4 * dim)
            elif stage == 6:
                data = data.reshape(heads, -1)
            if bf16 and stage != 6:
                data = round_bf16(data)
            weights[(layer_idx, stage)] = data

    entry_count = struct.unpack("<q", runtime_manifest[8:16])[0]

    def ve_rows_for(layer_idx: int, ids: np.ndarray) -> np.ndarray:
        row = ve_lookup.get(layer_idx)
        if row is not None:
            # VE manifest active: rows are gathered by token id
            table = np.memmap(Path(ve_table_path), dtype=np.float32, mode="r")
            offset = int(row[1])
            row_dim = int(row[3])
            out = np.empty((ids.size, row_dim), dtype=np.float32)
            for i, token in enumerate(ids):
                start = offset + int(token) * row_dim
                out[i] = table[start : start + row_dim]
            return out
        # fixture mode: the layer's default stream is indexed by position
        path = ""
        if 9 + layer_idx < entry_count:
            path = manifest_entry_path(runtime_manifest, 9 + layer_idx)
        if not path:
            path = manifest_entry_path(runtime_manifest, 6)
        stream_file = (
            Path(path) if path else ROOT / f"{prefix}_layer3_value_stream_seed_f32.bin"
        )
        stream = np.fromfile(stream_file, dtype=np.float32).reshape(-1, dim)
        return stream[: ids.size].astype(np.float32)

    half = int(layer_rows[0, LAYER_FORWARD_PLAN_FIELDS.index("rotary_dim")])
    reference = np.empty((count, padded_vocab), dtype=np.float32)
    for step in range(count):
        length = prompt_len + step
        ids = tokens[:length]
        x0 = wte[ids].astype(np.float32)
        current = x0.copy()
        cos = cos_full.reshape(-1, half)[:length]
        sin = sin_full.reshape(-1, half)[:length]
        ln1 = None
        res2 = None
        for row in layer_rows:
            layer_idx = int(row[2])
            if layer_idx == 0:
                ln1 = current / np.sqrt(
                    np.mean(current * current, axis=1, keepdims=True) + f32_bits(row[30])
                )
            ln1_mm = round_bf16(ln1) if bf16 else ln1
            q = (ln1_mm @ weights[(layer_idx, 0)].T).astype(np.float32)
            k = (ln1_mm @ weights[(layer_idx, 1)].T).astype(np.float32)
            v = (ln1_mm @ weights[(layer_idx, 2)].T).astype(np.float32)

            def rotary(projected):
                shaped = projected.reshape(length, heads, head_dim)
                first = shaped[:, :, :half]
                second = shaped[:, :, half:]
                rotated = np.concatenate(
                    (
                        first * cos[:, None, :] + second * sin[:, None, :],
                        -first * sin[:, None, :] + second * cos[:, None, :],
                    ),
                    axis=2,
                )
                rotated /= np.sqrt(
                    np.mean(rotated * rotated, axis=2, keepdims=True) + f32_bits(row[56])
                )
                return (rotated * f32_bits(row[57])).astype(np.float32)

            q_rot = rotary(q)
            k_rot = rotary(k)
            scores = np.einsum("thd,shd->hts", q_rot, k_rot, dtype=np.float32)
            scores = (scores * f32_bits(row[62])).astype(np.float32)
            positions = np.arange(length)
            allowed = (positions[None, :] <= positions[:, None]) & (
                positions[:, None] - positions[None, :] <= int(row[4])
            )
            scores[:, ~allowed] = f32_bits(row[63])
            shifted = scores - np.max(scores, axis=2, keepdims=True)
            probs = np.exp(shifted).astype(np.float32)
            probs /= np.sum(probs, axis=2, keepdims=True)
            if int(row[5]):
                gate_channels = int(row[45])
                gate_logits = ln1[:, :gate_channels] @ weights[(layer_idx, 6)].T
                gate = f32_bits(row[48]) / (
                    np.float32(1.0) + np.exp(-gate_logits, dtype=np.float32)
                )
                v = (
                    v.reshape(length, heads, head_dim)
                    + gate[:, :, None] * ve_rows_for(layer_idx, ids).reshape(length, heads, head_dim)
                ).astype(np.float32)
            else:
                v = v.reshape(length, heads, head_dim)
            attention = np.einsum("hts,shd->thd", probs, v, dtype=np.float32)
            attention_mm = attention.reshape(length, dim)
            if bf16:
                attention_mm = round_bf16(attention_mm)
            projection = (attention_mm @ weights[(layer_idx, 3)].T).astype(np.float32)
            res1 = (current + projection).astype(np.float32)
            ln2 = res1 / np.sqrt(np.mean(res1 * res1, axis=1, keepdims=True) + f32_bits(row[95]))
            fc = ((round_bf16(ln2) if bf16 else ln2) @ weights[(layer_idx, 4)].T).astype(np.float32)
            activation = np.maximum(fc, np.float32(0.0))
            activation = (activation * activation).astype(np.float32)
            mlp = ((round_bf16(activation) if bf16 else activation) @ weights[(layer_idx, 5)].T).astype(np.float32)
            res2 = (res1 + mlp).astype(np.float32)
            if int(row[114]):
                scalar_idx = int(row[118])
                blend = (resid_scalars[scalar_idx] * res2 + x0_scalars[scalar_idx] * x0).astype(np.float32)
                ln1 = blend / np.sqrt(np.mean(blend * blend, axis=1, keepdims=True) + f32_bits(row[129]))
                current = blend
        final_row = round_bf16(res2[length - 1]) if bf16 else res2[length - 1]
        reference[step] = (final_row @ lm_head.T).astype(np.float32)
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--padded-vocab", type=int, required=True)
    args = parser.parse_args()
    prefix = args.benchmark_prefix

    manifest = (ROOT / f"{prefix}_generation_manifest.bin").read_bytes()
    if len(manifest) != 64 or manifest[:8] != b"D24GENM3":
        raise SystemExit("invalid generation manifest")
    (
        max_new_tokens,
        argmax_vocab,
        top_k,
        temperature_bits,
        rng_seed,
        flags,
        prompt_len,
    ) = struct.unpack("<qqqqqqq", manifest[8:64])
    sample = bool(flags & 1)
    kv_decode = bool(flags & 2)
    bf16 = bool(flags & 4)
    if max_new_tokens != args.max_new_tokens:
        raise SystemExit(
            f"generation manifest max_new_tokens mismatch: {max_new_tokens} != {args.max_new_tokens}"
        )

    record = (ROOT / f"{prefix}_generated_tokens_i64.bin").read_bytes()
    if len(record) < 16 or record[:8] != b"D24GENTK":
        raise SystemExit("invalid generated token record")
    count = struct.unpack("<q", record[8:16])[0]
    if count != max_new_tokens or len(record) != 16 + count * 8:
        raise SystemExit(f"generated token record shape mismatch: count={count} bytes={len(record)}")
    tokens = np.frombuffer(record[16:], dtype=np.int64)

    logits = np.fromfile(ROOT / f"{prefix}_generation_logits_f32.bin", dtype=np.float32)
    if logits.size != count * args.padded_vocab:
        raise SystemExit(
            f"generation logits shape mismatch: {logits.size} != {count} * {args.padded_vocab}"
        )
    logits = logits.reshape(count, args.padded_vocab)
    if kv_decode:
        # the decode logits come from the incremental single-row pipeline;
        # verify every recorded row against a full growing-context forward
        window = np.fromfile(
            ROOT / "d24_bounded_window_tokens_i32.bin", dtype=np.int32
        )
        prompt = window[window.size - prompt_len :].astype(np.int64)
        context = np.concatenate((prompt, tokens))
        reference = decode_reference_logits(
            prefix, context, count, prompt_len, args.padded_vocab, bf16
        )
        scale = max(1.0, float(np.max(np.abs(reference))))
        worst = float(np.max(np.abs(logits - reference)))
        if worst > 2e-3 * scale:
            raise SystemExit(
                f"kv-decode logits mismatch: max_abs_diff={worst} scale={scale}"
            )
        print(f"kv_decode_logits_verified steps={count} max_abs_diff={worst:.6g}")
    if sample:
        # stochastic selection: every sampled token must come from that step's
        # top-k candidate set over the real vocab
        for step in range(count):
            order = np.argsort(logits[step, :argmax_vocab], kind="stable")[::-1][:top_k]
            if int(tokens[step]) not in set(int(t) for t in order):
                raise SystemExit(
                    f"sampled token outside top-{top_k}: step={step} token={int(tokens[step])} "
                    f"candidates={order.tolist()}"
                )
    else:
        expected = np.argmax(logits[:, :argmax_vocab], axis=1)
        if not np.array_equal(tokens, expected):
            raise SystemExit(
                f"greedy selection mismatch: runtime={tokens.tolist()} expected={expected.tolist()}"
            )
    print(
        f"nanochat generation verified; profile={prefix} tokens={tokens.tolist()} "
        f"argmax_vocab={argmax_vocab} top_k={top_k} sample={int(sample)} "
        f"temperature_bits={temperature_bits} seed={rng_seed}"
    )


if __name__ == "__main__":
    main()
