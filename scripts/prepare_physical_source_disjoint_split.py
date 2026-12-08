"""Create source-video-disjoint five-frame splits for paired physical data.

Input layout:
  <input>/HQ/<source-and-frame-name>.png
  <input>/LQ/<source-and-frame-name>.png

Frames sharing one parsed source prefix are assigned to one split *before*
five-frame sliding windows are formed. Output matches CheckerboardSequenceDataset:
  <output>/<split>/HQ/<sequence-id>/<five frames>
  <output>/<split>/LQ/<sequence-id>/<five frames>
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# Compatible with names such as "1_2023-02-22-15-21-49_00000023.png".
FRAME_RE = re.compile(r"^(?P<source>.+?)(?P<index>\d+)(?P<suffix>\.[^.]+)$")


def parse_frame_name(name: str) -> tuple[str, int, str]:
    match = FRAME_RE.match(name)
    if not match:
        raise ValueError(f"Cannot parse source/frame index from {name!r}.")
    return match.group("source"), int(match.group("index")), match.group("suffix").lower()


def collect_paired_frames(root: Path) -> dict[str, list[str]]:
    hq_root, lq_root = root / "HQ", root / "LQ"
    if not hq_root.is_dir() or not lq_root.is_dir():
        raise FileNotFoundError("Input must contain paired HQ/ and LQ/ directories.")

    hq = {path.name for path in hq_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    lq = {path.name for path in lq_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    if hq != lq:
        raise RuntimeError(
            f"HQ/LQ filename mismatch: {len(hq - lq)} HQ-only and {len(lq - hq)} LQ-only files."
        )

    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for name in hq:
        source, index, _suffix = parse_frame_name(name)
        grouped[source].append((index, name))
    return {
        source: [name for _index, name in sorted(items)]
        for source, items in sorted(grouped.items())
    }


def split_sources(sources: list[str], ratio: tuple[float, float, float], seed: int) -> dict[str, set[str]]:
    if sum(ratio) <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    labels = ("train", "val", "test")
    positive = [index for index, value in enumerate(ratio) if value > 0]
    if len(sources) < len(positive):
        raise ValueError("Not enough source videos to populate every requested split.")
    ordered = sorted(sources)
    random.Random(seed).shuffle(ordered)

    # Give every requested split one source first; allocate the remainder in
    # proportion to the requested ratio using a largest-remainder rule.
    counts = [0, 0, 0]
    for index in positive:
        counts[index] = 1
    remainder = len(ordered) - len(positive)
    total_ratio = sum(ratio[index] for index in positive)
    quotas = [remainder * ratio[index] / total_ratio if index in positive else 0.0 for index in range(3)]
    for index in range(3):
        counts[index] += int(quotas[index])
    leftovers = remainder - sum(int(value) for value in quotas)
    for index in sorted(positive, key=lambda item: (quotas[item] % 1, ratio[item]), reverse=True)[:leftovers]:
        counts[index] += 1

    memberships: dict[str, set[str]] = {}
    offset = 0
    for label, count in zip(labels, counts):
        memberships[label] = set(ordered[offset : offset + count])
        offset += count
    return memberships


def sliding_windows(names: list[str], length: int, stride: int) -> list[list[str]]:
    if length != 5:
        raise ValueError("DRC-Net release protocol requires --sequence-length 5.")
    if stride <= 0:
        raise ValueError("--stride must be positive.")
    return [names[start : start + length] for start in range(0, len(names) - length + 1, stride)]


def ensure_empty_output(output: Path, dry_run: bool) -> None:
    if output.exists() and any(output.iterdir()) and not dry_run:
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")


def copy_window(input_root: Path, output: Path, split: str, sequence_id: str, frame_names: list[str], dry_run: bool) -> None:
    for kind in ("HQ", "LQ"):
        destination = output / split / kind / sequence_id
        if not dry_run:
            destination.mkdir(parents=True, exist_ok=True)
        for name in frame_names:
            if not dry_run:
                shutil.copy2(input_root / kind / name, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw paired HQ/LQ frame root.")
    parser.add_argument("--output", type=Path, required=True, help="New, empty split root.")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV documenting source and split membership.")
    parser.add_argument("--ratio", nargs=3, type=float, default=(8, 1, 1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_root = args.input.resolve()
    output = args.output.resolve()
    grouped = collect_paired_frames(input_root)
    memberships = split_sources(list(grouped), tuple(args.ratio), args.seed)
    ensure_empty_output(output, args.dry_run)

    source_to_split = {source: split for split, sources in memberships.items() for source in sources}
    if len(source_to_split) != len(grouped):
        raise AssertionError("A source was assigned to more than one split.")

    rows: list[dict[str, str]] = []
    counters = {split: 0 for split in memberships}
    for source, names in grouped.items():
        split = source_to_split[source]
        for ordinal, window in enumerate(sliding_windows(names, args.sequence_length, args.stride), start=1):
            sequence_id = f"{source}seq{ordinal:05d}"
            copy_window(input_root, output, split, sequence_id, window, args.dry_run)
            counters[split] += 1
            rows.append(
                {
                    "source_id": source,
                    "sequence_id": sequence_id,
                    "split": split,
                    "frame_1": window[0],
                    "frame_2": window[1],
                    "frame_3": window[2],
                    "frame_4": window[3],
                    "frame_5": window[4],
                }
            )

    print(f"sources: {len(grouped)}; seed: {args.seed}; ratio: {tuple(args.ratio)}")
    print("source membership:", {split: len(sources) for split, sources in memberships.items()})
    print("five-frame windows:", counters)
    if args.dry_run:
        return

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
