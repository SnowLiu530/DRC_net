"""Controlled held-out HQ simulation for PSF-oracle and framewise-blur tests.

The paper-era Stage-1 checkpoint is evaluated without retraining.  Five
observations are generated from each held-out HQ center image with known
translations and known anisotropic Gaussian blur.  This makes the shared oracle
PSF exactly available while retaining the model's original PCSE motion estimate
at inference time.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .forward_model import MotionParams
from .loader import load_stage1
from ..test_stage1 import edge_f1_score, image_paths, paired_sequence_dirs, psnr, read_image, ssim


TRUE_SHIFTS = ((-2.0, -1.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 1.0))


def metric_dict(reconstruction: torch.Tensor, target: torch.Tensor, args: argparse.Namespace) -> dict[str, float]:
    return {
        "psnr": psnr(reconstruction, target),
        "ssim": ssim(reconstruction, target),
        "edge_f1": edge_f1_score(reconstruction, target, threshold=args.edge_threshold, dilate=args.edge_dilate),
    }


def psf_params(sp: float, st: float, theta: float, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "sigma_parallel": torch.tensor([sp], device=device),
        "sigma_perp": torch.tensor([st], device=device),
        "theta": torch.tensor([theta], device=device),
    }


def generate_observations(model, target: torch.Tensor, variation: float, device: torch.device) -> torch.Tensor:
    """Generate a five-frame sequence with known framewise anisotropic blur.

    `variation=0` yields one shared PSF.  Larger values symmetrically change
    the main-axis scale over the five frames while preserving the center frame.
    """
    multipliers = torch.linspace(1.0 - variation, 1.0 + variation, 5, device=device)
    frames: list[torch.Tensor] = []
    for index, (dx, dy) in enumerate(TRUE_SHIFTS):
        motion = MotionParams(
            shifts=torch.tensor([[[dx, dy]]], device=device),
            reliability=torch.ones((1, 1), device=device),
        )
        # The perpendicular scale and angle remain fixed; only the motion-like
        # principal-axis blur differs between observations.
        known = psf_params(1.6 * float(multipliers[index]), 1.0, 0.0, device)
        frame = model.forward_model(target, motion, frames=None, psf_params=known)[:, 0]
        frames.append(frame)
    return torch.stack(frames, dim=1)


@contextmanager
def oracle_psf(model, params: dict[str, torch.Tensor] | None):
    """Temporarily substitute the learned shared-PSF prediction at inference."""
    if params is None:
        yield
        return
    original = model.forward_model.predict_psf
    model.forward_model.predict_psf = lambda _frames: params
    try:
        yield
    finally:
        model.forward_model.predict_psf = original


def run_model(model, observations: torch.Tensor, target: torch.Tensor, dynamic: bool, oracle: dict[str, torch.Tensor] | None, args: argparse.Namespace) -> dict[str, float]:
    old_dynamic = model.config.use_dynamic_residual
    model.config.use_dynamic_residual = dynamic
    try:
        with oracle_psf(model, oracle), torch.enable_grad():
            result = model(observations)
        reconstruction = result["reconstruction"]
        if reconstruction.dim() == 3:
            reconstruction = reconstruction.unsqueeze(0)
        return metric_dict(reconstruction, target, args)
    finally:
        model.config.use_dynamic_residual = old_dynamic


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage-1 DRC-Net with controlled known PSFs.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--nafnet-root", type=Path, required=True)
    parser.add_argument("--nafnet-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variation-levels", default="0.0,0.25,0.50")
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--edge-threshold", type=float, default=0.1)
    parser.add_argument("--edge-dilate", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, payload = load_stage1(args.checkpoint, args.nafnet_checkpoint, args.nafnet_root, device)
    print(f"strict Stage-1 checkpoint load: step={payload['step']}")
    levels = [float(value.strip()) for value in args.variation_levels.split(",") if value.strip()]
    sequences = paired_sequence_dirs(args.data_root)
    if args.max_sequences:
        sequences = sequences[: args.max_sequences]
    if not sequences:
        raise FileNotFoundError(f"No paired sequences under {args.data_root}")

    detail_rows: list[dict[str, object]] = []
    for number, (_, hq_dir, name) in enumerate(sequences, 1):
        paths = image_paths(hq_dir)
        if not paths:
            continue
        target = read_image(paths[min(2, len(paths) - 1)]).unsqueeze(0).to(device)
        for variation in levels:
            observations = generate_observations(model, target, variation, device)
            if variation == 0.0:
                cases = [
                    ("PP-only", False, None),
                    ("Estimated-PSF", True, None),
                    ("Known-Shared-PSF", True, psf_params(1.6, 1.0, 0.0, device)),
                ]
            else:
                cases = [("PP-only", False, None), ("Full", True, None)]
            for variant, dynamic, oracle in cases:
                values = run_model(model, observations, target, dynamic, oracle, args)
                detail_rows.append({"sequence": name, "variation": variation, "variant": variant, **values})
        print(f"[{number}/{len(sequences)}] {name} done", flush=True)

    summary_rows: list[dict[str, object]] = []
    for variation in levels:
        for variant in sorted({str(row["variant"]) for row in detail_rows if float(row["variation"]) == variation}):
            subset = [row for row in detail_rows if float(row["variation"]) == variation and row["variant"] == variant]
            summary_rows.append({
                "variation": variation,
                "variant": variant,
                "num_sequences": len(subset),
                "psnr": float(np.mean([float(row["psnr"]) for row in subset])),
                "ssim": float(np.mean([float(row["ssim"]) for row in subset])),
                "edge_f1": float(np.mean([float(row["edge_f1"]) for row in subset])),
            })
    write_csv(args.output_dir / "controlled_psf_details.csv", detail_rows)
    write_csv(args.output_dir / "controlled_psf_summary.csv", summary_rows)
    for row in summary_rows:
        print("{variation:.2f} {variant}: PSNR {psnr:.4f}, SSIM {ssim:.4f}, Edge-F1 {edge_f1:.4f}".format(**row))


if __name__ == "__main__":
    main()
