"""Audit whether physical sequence folders leak sources or base windows across splits.

Expected input layout: <root>/<train|val|test>/LQ/<sequence-folder>.
The audit recognizes augmentation suffixes such as __hflip, __vflip, __rot180,
and __aug_*. Use --strict to return a non-zero status if any overlap exists.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


AUGMENT_RE = re.compile(r"__(?:orig|hflip|vflip|rot90|rot180|rot270|aug_.+)$")


def base_sequence_id(name: str) -> str:
    return AUGMENT_RE.sub("", name)


def source_id(name: str) -> str:
    base = base_sequence_id(name)
    return base.split("__seq", maxsplit=1)[0]


def collect(root: Path, split: str) -> tuple[set[str], set[str], int]:
    sequence_root = root / split / "LQ"
    if not sequence_root.is_dir():
        raise FileNotFoundError(f"Missing split directory: {sequence_root}")
    names = [path.name for path in sequence_root.iterdir() if path.is_dir()]
    return {source_id(name) for name in names}, {base_sequence_id(name) for name in names}, len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    records = {split: collect(args.root, split) for split in ("train", "val", "test")}
    for split, (sources, bases, instances) in records.items():
        print(f"{split}: {instances} folders, {len(bases)} base windows, {len(sources)} sources")

    violations = 0
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        shared_sources = records[left][0] & records[right][0]
        shared_bases = records[left][1] & records[right][1]
        print(f"{left}/{right}: shared sources={len(shared_sources)}, shared base windows={len(shared_bases)}")
        if shared_sources or shared_bases:
            violations += 1
            print("  source examples:", sorted(shared_sources)[:5])
            print("  base-window examples:", sorted(shared_bases)[:5])

    if args.strict and violations:
        raise SystemExit("Split audit failed: cross-split source/window overlap detected.")


if __name__ == "__main__":
    main()
