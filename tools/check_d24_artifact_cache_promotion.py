#!/usr/bin/env python3
import subprocess
import sys
import tempfile
from pathlib import Path

from promote_d24_artifact_cache import ARTIFACT_NAME, META_NAME, SUBDIR


SCRIPT = Path("tools/promote_d24_artifact_cache.py")


def cache_paths(root):
    base = Path(root) / SUBDIR
    return base / ARTIFACT_NAME, base / META_NAME


def run(args, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=check,
        capture_output=True,
        text=True,
    )


def make_source_cache(root):
    artifact, meta = cache_paths(root)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    payload = bytes((idx * 17) % 251 for idx in range(8192))
    artifact.write_bytes(payload)
    stamp_tail = "111,222,333,444"
    meta.write_text(f"{len(payload)}\n{artifact.resolve()},{stamp_tail}\n")
    return payload, stamp_tail


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    with tempfile.TemporaryDirectory(prefix="d24-cache-promotion-") as tmp:
        tmp = Path(tmp)
        source = tmp / "source"
        target = tmp / "target"
        payload, stamp_tail = make_source_cache(source)

        result = run(
            [
                "--source-cache",
                str(source),
                "--verify-source-only",
            ]
        )
        require(
            "D24 artifact source cache verified" in result.stdout,
            f"unexpected source verify output: {result.stdout}",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                str(target),
            ]
        )
        require(
            "D24 artifact cache promoted" in result.stdout,
            f"unexpected promotion output: {result.stdout}",
        )

        target_artifact, target_meta = cache_paths(target)
        require(target_artifact.read_bytes() == payload, "promoted artifact mismatch")
        require(
            target_meta.read_text().splitlines()
            == [str(len(payload)), f"{target_artifact.resolve()},{stamp_tail}"],
            "promoted metadata mismatch",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                str(source),
                "--verify-only",
            ]
        )
        require(
            "D24 artifact cache verified" in result.stdout,
            f"unexpected same-cache verify output: {result.stdout}",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                str(target),
                "--verify-only",
            ]
        )
        require(
            "D24 artifact cache verified" in result.stdout,
            f"unexpected verify output: {result.stdout}",
        )

        broken_target = tmp / "broken-target"
        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                str(broken_target),
                "--verify-only",
            ],
            check=False,
        )
        require(result.returncode != 0, "missing target verification passed")
        require(
            "D24 artifact cache is not promoted" in result.stderr + result.stdout,
            f"unexpected missing target output: {result.stderr}{result.stdout}",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                str(target),
                "--dry-run",
            ]
        )
        require(
            "D24 artifact cache already promoted" in result.stdout,
            f"unexpected reuse output: {result.stdout}",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                "definitely-not-a-real-host:/mnt/STORAGE7/sebastian/minimalgpt_artifacts",
                "--dry-run",
            ]
        )
        require(
            "D24 remote artifact cache promotion required" in result.stdout,
            f"unexpected remote dry-run output: {result.stdout}",
        )

        result = run(
            [
                "--source-cache",
                str(source),
                "--target-cache",
                "maddog:/mnt/STORAGE7/sebastian/minimalgpt_artifacts",
                "--repoint-repo-symlink",
                "--dry-run",
            ],
            check=False,
        )
        require(result.returncode != 0, "remote symlink rejection unexpectedly passed")
        require(
            "cannot repoint a local repo symlink to a remote cache"
            in result.stderr + result.stdout,
            f"unexpected remote symlink output: {result.stderr}{result.stdout}",
        )

    print("D24 artifact cache promotion checks passed")


if __name__ == "__main__":
    main()
