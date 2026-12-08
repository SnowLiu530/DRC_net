"""Create trajectory-disjoint TartanAviation train/val/test manifests.

The input CSV contains one already-defined five-frame sample per row and must
include `sequence_id` and `trajectory_id`. Other columns (e.g., frame_1--5
and target-centre annotations) are preserved unchanged. This script assigns
the split at trajectory level, so overlapping windows from one trajectory can
never appear in different partitions.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def split_trajectories(
    trajectory_ids: list[str], ratio: tuple[float, float, float], seed: int
) -> dict[str, set[str]]:
    labels = ("train", "val", "test")
    if sum(ratio) <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    active = [index for index, value in enumerate(ratio) if value > 0]
    if len(trajectory_ids) < len(active):
        raise ValueError("Not enough trajectories to populate every requested split.")

    ordered = sorted(trajectory_ids)
    random.Random(seed).shuffle(ordered)
    counts = [0, 0, 0]
    for index in active:
        counts[index] = 1
    remaining = len(ordered) - len(active)
    total_ratio = sum(ratio[index] for index in active)
    quotas = [remaining * ratio[index] / total_ratio if index in active else 0.0 for index in range(3)]
    for index in range(3):
        counts[index] += int(quotas[index])
    leftovers = remaining - sum(int(quota) for quota in quotas)
    for index in sorted(active, key=lambda item: (quotas[item] % 1, ratio[item]), reverse=True)[:leftovers]:
        counts[index] += 1

    output: dict[str, set[str]] = {}
    offset = 0
    for label, count in zip(labels, counts):
        output[label] = set(ordered[offset : offset + count])
        offset += count
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--ratio", nargs=3, type=float, default=(8, 1, 1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with args.input_manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Input manifest has no rows.")
    columns = list(rows[0])
    required = {"sequence_id", "trajectory_id"}
    missing = required - set(columns)
    if missing:
        raise ValueError(f"Input manifest is missing columns: {sorted(missing)}")

    memberships = split_trajectories(sorted({row["trajectory_id"] for row in rows}), tuple(args.ratio), args.seed)
    lookup = {trajectory: split for split, trajectories in memberships.items() for trajectory in trajectories}
    if len(lookup) != len({row["trajectory_id"] for row in rows}):
        raise AssertionError("A trajectory was assigned to more than one split.")
    for row in rows:
        row["split"] = lookup[row["trajectory_id"]]

    sample_counts = Counter(row["split"] for row in rows)
    trajectory_counts = {split: len(memberships[split]) for split in ("train", "val", "test")}
    print(f"seed: {args.seed}; ratio: {tuple(args.ratio)}")
    print("trajectory counts:", trajectory_counts)
    print("five-frame sample counts:", dict(sample_counts))
    if args.dry_run:
        return

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_columns = columns if "split" in columns else [*columns, "split"]
    with args.output_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
