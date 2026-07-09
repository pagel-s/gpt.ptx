"""Naive vs tiled attention kernels: bit-exact, and both sane against numpy."""

import sys

import numpy as np


def load(name):
    return np.fromfile(f"tests/golden/{name}.bin", dtype=np.float32)


failures = []

for label, naive_name, tiled_name, ref_name, rtol in (
    ("scores", "attn_tiled_scores_naive", "attn_tiled_scores_tiled", "attn_tiled_scores_ref", 2e-6),
    ("value", "attn_tiled_value_naive", "attn_tiled_value_tiled", "attn_tiled_value_ref", 2e-5),
):
    naive = load(naive_name)
    tiled = load(tiled_name)
    ref = load(ref_name)

    if naive.shape != tiled.shape:
        failures.append(f"{label}: shape {naive.shape} != {tiled.shape}")
        continue

    # bit-exact: the tiled kernel must keep the naive accumulation order
    if naive.tobytes() != tiled.tobytes():
        bad = np.flatnonzero(naive.view(np.uint32) != tiled.view(np.uint32))
        failures.append(
            f"{label}: {bad.size} of {naive.size} values differ, first at index {bad[0]} "
            f"(naive={naive[bad[0]]!r} tiled={tiled[bad[0]]!r})"
        )

    # and both must match a numpy reference, so "identically wrong" is caught
    finite = np.isfinite(ref)
    if not np.array_equal(np.isfinite(naive), finite):
        failures.append(f"{label}: -inf mask mismatch vs reference")
    elif not np.allclose(naive[finite], ref[finite], rtol=rtol, atol=rtol):
        worst = np.max(np.abs(naive[finite] - ref[finite]))
        failures.append(f"{label}: naive kernel disagrees with numpy reference (max abs {worst:g})")
    else:
        print(f"{label}: naive == tiled bit-exact, both match numpy reference")

# dProbs: the tiled kernel keeps the naive value where the mask lets it through,
# and stores exactly 0 where it does not (softmax_backward multiplies by probs,
# which is +0.0 there, so nothing downstream can see it).
naive = load("attn_tiled_dprobs_naive")
tiled = load("attn_tiled_dprobs_tiled")
ref = load("attn_tiled_dprobs_ref")
mask = np.load("tests/golden/attn_tiled_mask.npy")
mask = np.broadcast_to(mask, (ref.size // mask.size,) + mask.shape).reshape(-1)

if not np.array_equal(tiled[mask], np.zeros(mask.sum(), dtype=np.float32)):
    failures.append(f"dprobs: {np.count_nonzero(tiled[mask])} masked entries are not exactly 0")
if naive[~mask].tobytes() != tiled[~mask].tobytes():
    bad = np.flatnonzero(naive[~mask].view(np.uint32) != tiled[~mask].view(np.uint32))
    failures.append(f"dprobs: {bad.size} unmasked values differ from naive (first at {bad[0]})")
if not np.allclose(naive[~mask], ref[~mask], rtol=2e-5, atol=2e-5):
    failures.append("dprobs: naive kernel disagrees with numpy reference")
if not failures:
    print("dprobs: naive == tiled bit-exact where unmasked, exactly 0 where masked")

# Backward reductions: fully bit-exact, since the skipped terms carry a probs /
# d_scores factor of exactly +0.0 and never reach the output.
for label in ("dq", "dk", "dv"):
    naive = load(f"attn_tiled_{label}_naive")
    tiled = load(f"attn_tiled_{label}_tiled")
    ref = load(f"attn_tiled_{label}_ref")
    if naive.tobytes() != tiled.tobytes():
        bad = np.flatnonzero(naive.view(np.uint32) != tiled.view(np.uint32))
        failures.append(
            f"{label}: {bad.size} of {naive.size} values differ, first at {bad[0]} "
            f"(naive={naive[bad[0]]!r} tiled={tiled[bad[0]]!r})"
        )
    elif not np.allclose(naive, ref, rtol=2e-5, atol=2e-5):
        failures.append(f"{label}: naive kernel disagrees with numpy reference")
    else:
        print(f"{label}: naive == tiled bit-exact, both match numpy reference")

if failures:
    for line in failures:
        print(f"FAIL {line}", file=sys.stderr)
    sys.exit(1)

print("attention tiled kernels verified")
