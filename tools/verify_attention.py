"""Prepare and check the tiled F32 attention kernel fixtures."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path("tests/golden")
ROWS, HEADS, HEAD_DIM, WINDOW = 37, 3, 40, 13
VALUE_COUNT = ROWS * HEADS * HEAD_DIM
SCORE_COUNT = HEADS * ROWS * ROWS


def causal_mask():
    query = np.arange(ROWS)[:, None]
    key = np.arange(ROWS)[None, :]
    return (key > query) | ((query - key) > WINDOW)


def prepare(root=ROOT):
    """Exercise partial tiles, partial contractions and short local windows."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260709)

    def emit(name, values):
        values.astype(np.float32).tofile(root / f"attn_tiled_{name}.bin")

    masked = causal_mask()
    q = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
    k = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
    v = rng.standard_normal((ROWS, HEADS, HEAD_DIM))
    probs = np.where(masked, 0.0, rng.random((HEADS, ROWS, ROWS)))
    for name, values in (("Q", q), ("K", k), ("V", v), ("P", probs)):
        emit(name, values)

    scale = np.float32(1.0 / np.sqrt(HEAD_DIM))
    qf, kf = q.astype(np.float32), k.astype(np.float32)
    scores = np.empty((HEADS, ROWS, ROWS), dtype=np.float32)
    for head in range(HEADS):
        dot = qf[:, head, :] @ kf[:, head, :].T
        scores[head] = np.where(masked, np.float32(-np.inf), dot * scale)
    emit("scores_ref", scores)

    pf, vf = probs.astype(np.float32), v.astype(np.float32)
    out = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
    dprobs = np.empty((HEADS, ROWS, ROWS), dtype=np.float32)
    for head in range(HEADS):
        out[:, head, :] = pf[head] @ vf[:, head, :]
        dprobs[head] = qf[:, head, :] @ vf[:, head, :].T
    emit("value_ref", out)
    emit("dprobs_ref", dprobs)
    np.save(root / "attn_tiled_mask.npy", masked)

    # P also represents dScores, which is zero outside the attention band.
    dq = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
    dk = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
    dv = np.empty((ROWS, HEADS, HEAD_DIM), dtype=np.float32)
    for head in range(HEADS):
        dq[:, head, :] = pf[head] @ kf[:, head, :]
        dk[:, head, :] = pf[head].T @ qf[:, head, :]
        dv[:, head, :] = pf[head].T @ vf[:, head, :]
    for name, values in (("dq_ref", dq), ("dk_ref", dk), ("dv_ref", dv)):
        emit(name, values)
    print(f"attention tiled fixture: rows={ROWS} heads={HEADS} dim={HEAD_DIM} window={WINDOW}")


def load(root, name, count, masked=None):
    path = Path(root) / f"attn_tiled_{name}.bin"
    if path.stat().st_size != count * 4:
        raise ValueError(f"{path}: expected {count} float32 values")
    values = np.fromfile(path, dtype=np.float32)
    if masked is None:
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: nonfinite values")
    elif (not np.array_equal(np.isneginf(values), masked)
          or not np.isfinite(values[~masked]).all()):
        raise ValueError(f"{path}: invalid causal/window mask or nonfinite unmasked values")
    return values


def require_exact(label, naive, tiled):
    if naive.tobytes() != tiled.tobytes():
        bad = np.flatnonzero(naive.view(np.uint32) != tiled.view(np.uint32))
        raise ValueError(f"{label}: {bad.size} values differ, first at {bad[0]} "
                         f"(naive={naive[bad[0]]!r} tiled={tiled[bad[0]]!r})")


def require_close(label, observed, reference, tolerance):
    if not np.allclose(observed, reference, rtol=tolerance, atol=tolerance):
        worst = float(np.max(np.abs(observed - reference)))
        raise ValueError(f"{label}: kernel disagrees with NumPy reference (max abs {worst:g})")


def check(root=ROOT):
    root = Path(root)
    expected_mask = causal_mask()
    stored_mask = np.load(root / "attn_tiled_mask.npy", allow_pickle=False)
    if stored_mask.dtype != np.bool_ or not np.array_equal(stored_mask, expected_mask):
        raise ValueError("fixture causal/window mask mismatch")
    mask = np.broadcast_to(expected_mask, (HEADS, ROWS, ROWS)).reshape(-1)

    for label, count, tolerance, active_mask in (
        ("scores", SCORE_COUNT, 2e-6, mask),
        ("value", VALUE_COUNT, 2e-5, None),
    ):
        naive, tiled, ref = (load(root, f"{label}_{kind}", count, active_mask)
                             for kind in ("naive", "tiled", "ref"))
        require_exact(label, naive, tiled)
        finite = np.isfinite(ref)
        require_close(label, naive[finite], ref[finite], tolerance)
        print(f"{label}: naive == tiled bit-exact, both match NumPy reference")

    naive, tiled, ref = (load(root, f"dprobs_{kind}", SCORE_COUNT)
                         for kind in ("naive", "tiled", "ref"))
    if np.any(tiled[mask] != 0):
        raise ValueError("dprobs: masked entries must be exactly zero")
    require_exact("dprobs", naive[~mask], tiled[~mask])
    require_close("dprobs", naive[~mask], ref[~mask], 2e-5)
    print("dprobs: naive == tiled bit-exact where unmasked, exactly zero where masked")

    for label in ("dq", "dk", "dv"):
        naive, tiled, ref = (load(root, f"{label}_{kind}", VALUE_COUNT)
                             for kind in ("naive", "tiled", "ref"))
        require_exact(label, naive, tiled)
        require_close(label, naive, ref, 2e-5)
        print(f"{label}: naive == tiled bit-exact, both match NumPy reference")
    print("attention tiled kernels verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    args = parser.parse_args()
    try:
        {"prepare": prepare, "check": check}[args.command]()
    except (OSError, ValueError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
