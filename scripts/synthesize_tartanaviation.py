"""Create five-frame Airy-plus-motion LQ sequences from a TartanAviation manifest.

The input CSV must contain: sequence_id, trajectory_id, split,
frame_1,...,frame_5,cx_1,cy_1,...,cx_5,cy_5. Frame paths may be absolute
or relative to --data-root. Coordinates are target-centre locations in the
corresponding HQ frame. The script writes LQ PNGs and a manifest recording
the sampled diffraction and motion parameters for every frame.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def unit_sum_airy(first_zero_radius: float, device: torch.device) -> torch.Tensor:
    """Return an odd square, unit-sum Airy kernel with the requested first zero."""
    radius = max(1, int(np.ceil(2.5 * first_zero_radius)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(xx.square() + yy.square())
    u = 3.83170597 * r / first_zero_radius
    airy = torch.ones_like(u)
    nonzero = u != 0
    airy[nonzero] = (2.0 * torch.special.bessel_j1(u[nonzero]) / u[nonzero]).square()
    return airy / airy.sum()


def unit_sum_motion(length: int, angle: float, device: torch.device) -> torch.Tensor:
    """Rasterize a unit-sum line kernel with nearest-pixel sampling."""
    support = max(1, int(np.ceil(length)))
    coords = torch.arange(-support, support + 1, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    along = xx * np.cos(angle) + yy * np.sin(angle)
    across = -xx * np.sin(angle) + yy * np.cos(angle)
    kernel = ((along.abs() <= length / 2.0) & (across.abs() <= 0.5)).float()
    if kernel.sum() == 0:
        kernel[support, support] = 1.0
    return kernel / kernel.sum()


def reflect_convolve(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply one spatial kernel to an RGB [3,H,W] tensor using boundary padding."""
    pad = kernel.shape[-1] // 2
    # Replication remains defined when a diffraction kernel is wider than the crop.
    x = F.pad(image.unsqueeze(0), (pad, pad, pad, pad), mode="replicate")
    weight = kernel.view(1, 1, *kernel.shape).repeat(3, 1, 1, 1)
    return F.conv2d(x, weight, groups=3).squeeze(0)


def load_rgb(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def save_rgb(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def resolve_path(value: str, data_root: Path | None) -> Path:
    path = Path(value)
    return path if path.is_absolute() or data_root is None else data_root / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    device = torch.device(args.device)
    generator = np.random.default_rng(args.seed)
    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sequence_id", "trajectory_id", "split"}
    required |= {f"frame_{t}" for t in range(1, 6)}
    required |= {field for t in range(1, 6) for field in (f"cx_{t}", f"cy_{t}")}
    missing = required - set(rows[0] if rows else ())
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    output_rows: list[dict[str, str]] = []
    for row in rows:
        frames = [load_rgb(resolve_path(row[f"frame_{t}"], args.data_root)).to(device) for t in range(1, 6)]
        height = frames[0].shape[-2]
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError(f"Inconsistent frame shapes in {row['sequence_id']}")

        target_height = 0.5 * height
        eta = float(generator.uniform(0.35, 0.65))
        airy_diameter = target_height / eta
        first_zero = airy_diameter / 2.0
        airy = unit_sum_airy(first_zero, device)
        record = {
            "sequence_id": row["sequence_id"],
            "trajectory_id": row["trajectory_id"],
            "split": row["split"],
            "eta_A": f"{eta:.8f}",
            "D_Airy_px": f"{airy_diameter:.8f}",
            "first_zero_radius_px": f"{first_zero:.8f}",
        }

        centre_x, centre_y = float(row["cx_3"]), float(row["cy_3"])
        for t, frame in enumerate(frames, start=1):
            dx, dy = float(row[f"cx_{t}"]) - centre_x, float(row[f"cy_{t}"]) - centre_y
            beta = float(generator.uniform(0.3, 0.7))
            length = max(1, int(np.rint(beta * np.hypot(dx, dy))))
            angle = float(np.arctan2(dy, dx)) if length > 1 else 0.0
            degraded = reflect_convolve(reflect_convolve(frame, airy), unit_sum_motion(length, angle, device))
            relative = Path(row["split"]) / row["sequence_id"] / f"frame_{t}.png"
            save_rgb(degraded, args.output_dir / relative)
            record[f"lq_frame_{t}"] = relative.as_posix()
            record[f"motion_angle_{t}_rad"] = f"{angle:.8f}"
            record[f"motion_length_{t}_px"] = str(length)
            record[f"beta_{t}"] = f"{beta:.8f}"
        output_rows.append(record)

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
