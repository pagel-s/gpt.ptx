"""Independent post-run checks; never part of a training or generation process.

Recompute generation logits from checkpoint weights with NumPy. Training checks
cover receipt identity, exact checkpoint extents, finite state and nonzero moments;
they do not claim a complete independent multi-step optimizer reference.
"""
import argparse
from pathlib import Path
import struct

import numpy as np

from reference_generation import decode_reference_logits


def check(profile: str, report: Path) -> None:
    base = Path("tests/benchmark_schedule")
    meta = dict(line.split("=", 1) for line in Path(f"build/train_{profile}.meta").read_text().splitlines())
    receipt = (report / f"{profile}.receipt.bin").read_bytes()
    assert len(receipt) == 312 and receipt[:8] == b"BMCNAT01", "receipt shape/magic"
    assert struct.unpack_from("<q", receipt, 8)[0] == 3, "receipt step count"
    assert receipt[16:272] == profile.encode().ljust(256, b"\0"), "receipt profile"
    dimensions = tuple(int(meta[key]) for key in ("depth", "model_dim", "head_dim", "vocab_size"))
    token_rows = int(meta.get("actual_token_rows", meta["actual_context_rows"]))
    assert struct.unpack_from("<5q", receipt, 272) == dimensions + (token_rows,), "receipt model dimensions"
    loader = (base / f"{profile}_dataloader_manifest.bin").read_bytes()
    initial = struct.unpack_from("<q", loader, 32)[0]
    stride = struct.unpack_from("<q", loader, 24)[0]
    corpus = np.frombuffer((report / f"{profile}.corpus.bin").read_bytes(), dtype=np.uint8)
    context_rows = int(meta["actual_context_rows"])
    consumed = set()
    for step in range(3):
        cursor = (initial + step * stride) % corpus.size
        consumed.update(int(token) for token in corpus[(cursor + np.arange(int(meta["actual_tokens_per_step"]))) % corpus.size])
    unseen = sorted(set(range(int(meta["vocab_size"]))) - consumed)
    high_ids = sorted(token for token in consumed if token >= context_rows)
    assert unseen and high_ids, "corpus must distinguish token-ID scatter from positional updates"
    for kind, fields, offsets in (("adamw", 13, (5, 7, 8)), ("muon", 15, (5, 6, 7))):
        plan_name = "adamw_plan" if kind == "adamw" else "muon_matrix_plan"
        plan = np.fromfile(base / f"{profile}_{plan_name}_i64.bin", dtype="<i8").reshape(-1, fields)
        extent = 0
        moments = []
        checkpoint = report / f"{profile}.{kind}.checkpoint.bin"
        for row in plan:
            for offset in offsets:
                count = int(row[9] if kind == "adamw" or offset == 7 else row[8])
                extent = max(extent, int(row[offset]) + 4 * count)
                if offset != 5:
                    moments.append((int(row[offset]) // 4, count))
        assert checkpoint.stat().st_size == extent, f"{kind} checkpoint extent"
        state = np.fromfile(checkpoint, dtype="<f4")
        assert np.isfinite(state).all(), f"{kind} nonfinite checkpoint state"
        assert any(np.any(state[start:start + count] != 0) for start, count in moments), f"{kind} moments never updated"
        if kind == "adamw":
            checked = {0: 0, 9: 0}
            for row in plan:
                parameter_kind = int(row[3])
                if parameter_kind not in checked:
                    continue
                count = int(row[9])
                vocab_size, dim = int(meta["vocab_size"]), int(meta["model_dim"])
                assert count == vocab_size * dim, f"embedding table shape for kind {parameter_kind}"
                start = int(row[7]) // 4
                first_moment = state[start:start + count].reshape(vocab_size, dim)
                assert np.all(first_moment[unseen] == 0), f"kind {parameter_kind}: unconsumed token rows received gradients"
                assert np.any(first_moment[high_ids] != 0), f"kind {parameter_kind}: consumed token IDs >= context rows were not updated"
                checked[parameter_kind] += 1
            assert checked[0] == 1 and checked[9] > 0, "WTE and value-embedding tables must both be checked"
    prompt = np.frombuffer((report / f"{profile}.prompt.bin").read_bytes(), dtype=np.uint8).astype(np.int64)
    vocab = int(meta["padded_vocab_size"])
    reference_rows = {}
    for mode in ("decode", "replay"):
        record = (report / f"{profile}.{mode}.tokens.bin").read_bytes()
        assert record[:8] == b"D24GENTK" and struct.unpack_from("<q", record, 8)[0] == 4
        tokens = np.frombuffer(record[16:], dtype="<i8")
        assert tokens.size == 4 and np.all((0 <= tokens) & (tokens < 256))
        observed = np.fromfile(report / f"{profile}.{mode}.logits.bin", dtype="<f4").reshape(4, vocab)
        assert np.isfinite(observed).all(), f"{mode} nonfinite logits"
        context = np.concatenate((prompt, tokens))
        reference = decode_reference_logits(profile, context, 4, prompt.size, vocab)
        scale = max(1.0, float(np.max(np.abs(reference))))
        error = float(np.max(np.abs(observed - reference)))
        assert error <= 2e-3 * scale, f"{mode} independent forward mismatch: {error}, scale={scale}"
        assert np.array_equal(tokens, np.argmax(observed[:, :256], axis=1)), f"{mode} argmax mismatch"
        reference_rows[mode] = observed
        print(f"{profile} {mode}: independent growing-context logits verified, max_abs_error={error:.6g}")
    np.testing.assert_allclose(reference_rows["decode"], reference_rows["replay"], rtol=2e-3, atol=2e-3)
    print(f"{profile}: receipt, exact checkpoint extents, finite updated moments and both inference engines verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(args.profile, args.report)
