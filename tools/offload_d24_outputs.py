import argparse
import os
import re
from pathlib import Path


ROOT = Path("tests/benchmark_schedule")
CONTRIBUTION_SOURCE = "d24_frontier_backward_contribution_sources_f32.bin"
OUTPUT_LABEL = re.compile(
    r'^\s*\w*(?:output|summary|gradient|logits|dres2)\w*_file\s+db\s+"'
    r'(tests/benchmark_schedule/d24_[^"]+\.bin)"',
    re.MULTILINE,
)


def cache_root(args):
    root = args.cache or os.environ.get("D24_OUTPUT_CACHE") or os.environ.get("D24_ARTIFACT_CACHE")
    if not root:
        return None
    return Path(root)


def discover_asm_outputs(paths):
    names = set()
    for asm_path in paths:
        text = Path(asm_path).read_text()
        for match in OUTPUT_LABEL.finditer(text):
            names.add(Path(match.group(1)).name)
    return names


def cache_target(cache, name):
    if name == CONTRIBUTION_SOURCE:
        return cache / "benchmark_schedule" / name
    return cache / "benchmark_schedule" / "generated_outputs" / name


def prepare_output(cache, name, clean):
    source = ROOT / name
    if cache is None:
        if clean and (source.exists() or source.is_symlink()):
            source.unlink()
            return True
        return False
    target = cache_target(cache, name)
    if name == CONTRIBUTION_SOURCE and source.exists() and not source.is_symlink():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        if source.resolve(strict=False) == target.resolve(strict=False):
            if clean and target.exists() and name != CONTRIBUTION_SOURCE:
                target.unlink()
            return False
        source.unlink()
    elif source.exists():
        source.unlink()
    source.symlink_to(target)
    return True


def missing_targets(cache, names):
    if cache is None:
        return [name for name in sorted(names) if not (ROOT / name).exists()]
    return [
        str(cache_target(cache, name))
        for name in sorted(names)
        if not cache_target(cache, name).exists()
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Redirect generated D24 output artifacts into the D24 cache."
    )
    parser.add_argument("--cache", help="Cache root; defaults to D24_OUTPUT_CACHE or D24_ARTIFACT_CACHE.")
    parser.add_argument("--asm", action="append", default=[], help="Assembly file to scan for generated D24 outputs.")
    parser.add_argument("--name", action="append", default=[], help="D24 output basename to redirect.")
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Also redirect existing d24_*.bin files in tests/benchmark_schedule.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove stale outputs before execution; with a cache, replace repo paths with cache-backed symlinks.",
    )
    parser.add_argument(
        "--require-targets",
        action="store_true",
        help="Fail if the requested output targets do not already exist.",
    )
    args = parser.parse_args()

    names = set(args.name)
    names.update(discover_asm_outputs(args.asm))
    if args.existing:
        names.update(path.name for path in ROOT.glob("d24_*.bin"))

    cache = cache_root(args)
    changed = sum(1 for name in sorted(names) if prepare_output(cache, name, args.clean))
    missing = missing_targets(cache, names) if args.require_targets else []
    if missing:
        print("Missing cached D24 output artifacts:")
        for path in missing[:20]:
            print(f"  {path}")
        if len(missing) > 20:
            print(f"  ... {len(missing) - 20} more")
        print(
            "Populate them by running the D24 CUDA gate with D24_OUTPUT_CACHE set, "
            "or rsync a validated generated_outputs cache to this host."
        )
        raise SystemExit(1)
    if changed and cache is not None:
        print(
            "D24 generated outputs redirected; "
            f"cache={cache / 'benchmark_schedule' / 'generated_outputs'} "
            f"files={changed}"
        )
    elif changed:
        print(
            "D24 generated outputs cleaned; "
            f"files={changed}"
        )


if __name__ == "__main__":
    main()
