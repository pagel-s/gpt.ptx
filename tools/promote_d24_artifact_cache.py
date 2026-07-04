#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


ARTIFACT_NAME = "d24_frontier_backward_contribution_sources_f32.bin"
META_NAME = "d24_frontier_backward_contribution_sources_f32.meta"
SUBDIR = "benchmark_schedule"
COPY_CHUNK_BYTES = 64 * 1024 * 1024


def artifact_paths(cache_root):
    root = Path(cache_root) / SUBDIR
    return root / ARTIFACT_NAME, root / META_NAME


def parse_remote_cache(cache_root):
    if cache_root.startswith("/") or ":" not in cache_root:
        return None
    host, path = cache_root.split(":", 1)
    if not host or not path.startswith("/"):
        raise SystemExit(f"invalid remote cache root: {cache_root}")
    return host, path.rstrip("/")


def remote_artifact_paths(cache_root):
    remote = parse_remote_cache(cache_root)
    if remote is None:
        return None
    host, root = remote
    artifact = f"{root}/{SUBDIR}/{ARTIFACT_NAME}"
    meta = f"{root}/{SUBDIR}/{META_NAME}"
    return host, artifact, meta


def rsync_path(host, path):
    return f"{host}:{path}"


def read_valid_meta(artifact, meta):
    if not artifact.exists():
        raise SystemExit(f"missing source artifact: {artifact}")
    if not meta.exists():
        raise SystemExit(f"missing source metadata: {meta}")

    lines = meta.read_text().splitlines()
    if len(lines) != 2:
        raise SystemExit(f"invalid metadata shape: {meta}")
    try:
        expected_size = int(lines[0])
    except ValueError as exc:
        raise SystemExit(f"invalid metadata size: {meta}") from exc

    actual_size = artifact.stat().st_size
    if actual_size != expected_size:
        raise SystemExit(
            f"source artifact size mismatch: path={artifact} "
            f"expected={expected_size} actual={actual_size}"
        )

    stamp_parts = lines[1].split(",", 1)
    if len(stamp_parts) != 2:
        raise SystemExit(f"invalid metadata stamp: {meta}")
    stamped_path, stamp_tail = stamp_parts
    resolved_artifact = str(artifact.resolve())
    if stamped_path != resolved_artifact:
        raise SystemExit(
            f"source metadata path mismatch: path={artifact} "
            f"meta_path={stamped_path} resolved={resolved_artifact}"
        )
    return expected_size, stamp_tail


def target_is_current(artifact, meta, expected_size, target_stamp):
    if not artifact.exists() or not meta.exists():
        return False
    if artifact.stat().st_size != expected_size:
        return False
    return meta.read_text().splitlines() == [str(expected_size), target_stamp]


def require_current_target(label, is_current, path, expected_size, reason=None):
    if not is_current:
        detail = f" reason={reason}" if reason else ""
        raise SystemExit(
            f"D24 artifact cache is not promoted: "
            f"target={path} expected_bytes={expected_size}{detail}"
        )
    print(f"D24 artifact cache verified; target={path} bytes={expected_size}")


def copy_in_place(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=COPY_CHUNK_BYTES)


def run_command(command):
    subprocess.run(command, check=True)


def command_error(result):
    text = (result.stderr or result.stdout).strip()
    return text if text else f"exit_status={result.returncode}"


def remote_target_status(host, artifact, meta, expected_size, target_stamp):
    result = subprocess.run(
        ["ssh", host, "stat", "-c", "%s", artifact],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, f"ssh stat failed: {command_error(result)}"
    try:
        actual_size = int(result.stdout.strip())
    except ValueError:
        return False, f"ssh stat returned non-integer size: {result.stdout.strip()}"
    if actual_size != expected_size:
        return False, f"size mismatch: actual={actual_size}"
    result = subprocess.run(
        ["ssh", host, "cat", meta],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, f"ssh cat metadata failed: {command_error(result)}"
    if result.stdout.splitlines() != [str(expected_size), target_stamp]:
        return False, "metadata mismatch"
    return True, None


def promote_remote(
    source_artifact,
    cache_root,
    expected_size,
    stamp_tail,
    dry_run,
    verify_only,
):
    host, target_artifact, target_meta = remote_artifact_paths(cache_root)
    target_stamp = f"{target_artifact},{stamp_tail}"
    if dry_run and not verify_only:
        print(
            "D24 remote artifact cache promotion required; "
            f"source={source_artifact.resolve()} "
            f"target={rsync_path(host, target_artifact)} "
            f"bytes={expected_size}"
        )
        return
    current, reason = remote_target_status(
        host, target_artifact, target_meta, expected_size, target_stamp
    )
    if verify_only:
        require_current_target(
            "remote",
            current,
            rsync_path(host, target_artifact),
            expected_size,
            reason,
        )
        return
    if current:
        print(
            "D24 remote artifact cache already promoted; "
            f"path={rsync_path(host, target_artifact)} bytes={expected_size}"
        )
        return
    print(
        "D24 remote artifact cache promotion required; "
        f"source={source_artifact.resolve()} "
        f"target={rsync_path(host, target_artifact)} "
        f"bytes={expected_size}"
    )
    target_dir = str(Path(target_artifact).parent)
    run_command(["ssh", host, "mkdir", "-p", target_dir])
    run_command(["ssh", host, "rm", "-f", target_meta])
    run_command(
        [
            "rsync",
            "-a",
            "--inplace",
            "--whole-file",
            str(source_artifact),
            rsync_path(host, target_artifact),
        ]
    )
    result = subprocess.run(
        ["ssh", host, "stat", "-c", "%s", target_artifact],
        check=True,
        capture_output=True,
        text=True,
    )
    actual_size = int(result.stdout.strip())
    if actual_size != expected_size:
        raise SystemExit(
            f"remote artifact size mismatch after copy: "
            f"expected={expected_size} actual={actual_size}"
        )
    with tempfile.NamedTemporaryFile("w", delete=False) as handle:
        meta_tmp = Path(handle.name)
        handle.write(f"{expected_size}\n{target_stamp}\n")
    try:
        run_command(["rsync", "-a", str(meta_tmp), rsync_path(host, target_meta)])
    finally:
        meta_tmp.unlink(missing_ok=True)
    print(
        "D24 remote artifact cache promoted; "
        f"path={rsync_path(host, target_artifact)} bytes={expected_size}"
    )


def repoint_repo_symlink(target_artifact):
    repo_link = Path("tests/benchmark_schedule") / ARTIFACT_NAME
    if repo_link.is_symlink() or not repo_link.exists():
        repo_link.unlink(missing_ok=True)
        repo_link.symlink_to(target_artifact.resolve())
        return
    raise SystemExit(f"refusing to replace non-symlink repo artifact: {repo_link}")


def main():
    parser = argparse.ArgumentParser(
        description="Promote a validated D24 artifact cache to another cache root."
    )
    parser.add_argument(
        "--source-cache",
        default="/tmp/minimalgpt_artifacts",
        help="cache root containing the validated source artifact",
    )
    parser.add_argument(
        "--target-cache",
        default="/mnt/d/minimalgpt_artifacts",
        help="cache root that should receive the validated artifact",
    )
    parser.add_argument(
        "--repoint-repo-symlink",
        action="store_true",
        help="after promotion, repoint tests/benchmark_schedule artifact symlink",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate source/target metadata without copying or repointing",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="fail unless the target cache already has matching artifact metadata",
    )
    parser.add_argument(
        "--verify-source-only",
        action="store_true",
        help="validate only the local source cache metadata and artifact size",
    )
    args = parser.parse_args()

    if parse_remote_cache(args.source_cache) is not None:
        raise SystemExit("remote source caches are not supported")
    target_remote = remote_artifact_paths(args.target_cache)
    if target_remote is not None and args.repoint_repo_symlink:
        raise SystemExit("cannot repoint a local repo symlink to a remote cache")

    source_artifact, source_meta = artifact_paths(args.source_cache)
    expected_size, stamp_tail = read_valid_meta(source_artifact, source_meta)
    if args.verify_source_only:
        print(
            "D24 artifact source cache verified; "
            f"source={source_artifact.resolve()} bytes={expected_size}"
        )
        return

    if target_remote is not None:
        promote_remote(
            source_artifact,
            args.target_cache,
            expected_size,
            stamp_tail,
            args.dry_run,
            args.verify_only,
        )
        return

    target_artifact, target_meta = artifact_paths(args.target_cache)
    if source_artifact.resolve() == target_artifact.resolve() and not args.verify_only:
        raise SystemExit("source and target artifacts resolve to the same path")
    target_stamp = f"{target_artifact.resolve()},{stamp_tail}"

    current = target_is_current(target_artifact, target_meta, expected_size, target_stamp)
    if args.verify_only:
        require_current_target(
            "local",
            current,
            str(target_artifact.resolve()),
            expected_size,
        )
        return

    if current:
        print(
            "D24 artifact cache already promoted; "
            f"path={target_artifact.resolve()} bytes={expected_size}"
        )
        if args.repoint_repo_symlink and not args.dry_run:
            repoint_repo_symlink(target_artifact)
        return

    print(
        "D24 artifact cache promotion required; "
        f"source={source_artifact.resolve()} "
        f"target={target_artifact.resolve()} "
        f"bytes={expected_size}"
    )
    if args.dry_run:
        return

    target_meta.unlink(missing_ok=True)
    copy_in_place(source_artifact, target_artifact)
    actual_size = target_artifact.stat().st_size
    if actual_size != expected_size:
        target_meta.unlink(missing_ok=True)
        raise SystemExit(
            f"target artifact size mismatch after copy: "
            f"expected={expected_size} actual={actual_size}"
        )
    target_meta.write_text(f"{expected_size}\n{target_stamp}\n")
    if args.repoint_repo_symlink:
        repoint_repo_symlink(target_artifact)
    print(
        "D24 artifact cache promoted; "
        f"path={target_artifact.resolve()} bytes={expected_size}"
    )


if __name__ == "__main__":
    main()
