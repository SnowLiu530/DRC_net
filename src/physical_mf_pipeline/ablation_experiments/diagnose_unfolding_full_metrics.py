from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from physical_mf_pipeline.stage1.loader import load_stage1
from physical_mf_pipeline.stage1.forward_model import MotionParams
from physical_mf_pipeline.nafnet_adapter import DEFAULT_NAFNET_ROOT
from physical_mf_pipeline.test_stage1 import (
    edge_f1_score,
    image_paths,
    match_common_size,
    paired_sequence_dirs,
    psnr,
    read_image,
    ssim,
)


def charbonnier_error(predictions: torch.Tensor, frames: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt((predictions - frames).square() + eps**2).mean(dim=(-3, -2, -1))


def tensor_list(values: torch.Tensor) -> list[float]:
    return [float(x) for x in values.detach().cpu().flatten()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose PSNR, SSIM, Edge-F1, reprojection error, and five-frame reliability for each unfolding level.")
    parser.add_argument("--data-root", default="/mnt/share/liuxn/srv/cherkboard/split_by_source_video/test", type=Path)
    parser.add_argument("--stage1-checkpoint", default="/mnt/share/liuxn/srv/outputs/physical_mf_train_split_by_source_video_drcnet_physguidance/physical_mf_best.pth", type=Path)
    parser.add_argument("--nafnet-root", default=DEFAULT_NAFNET_ROOT, type=Path)
    parser.add_argument("--nafnet-checkpoint", default="/mnt/share/liuxn/srv/NAFNet/experiments/NAFNet_AT_best.pth", type=Path)
    parser.add_argument("--output-dir", default="/mnt/share/liuxn/srv/outputs/physical_mf_unfolding_diagnostics", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iters", default=4, type=int)
    parser.add_argument("--step", default=0.05, type=float)
    parser.add_argument("--gamma", default=10.0, type=float)
    parser.add_argument("--reference-index", default=2, type=int)
    parser.add_argument("--motion-weight-floor", default=0.2, type=float)
    parser.add_argument("--qmin", default=0.2, type=float)
    parser.add_argument("--charbonnier-eps", default=1e-3, type=float)
    parser.add_argument("--feature-width", default=24, type=int)
    parser.add_argument("--residual-scale", default=0.05, type=float)
    parser.add_argument("--psf-reg-weight", default=1e-3, type=float)
    parser.add_argument("--edge-threshold", default=0.1, type=float)
    parser.add_argument("--edge-dilate", default=1, type=int)
    parser.add_argument("--adaptive-psf", action="store_true")
    parser.add_argument("--max-sequences", default=0, type=int)
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, checkpoint_payload = load_stage1(
        args.stage1_checkpoint,
        args.nafnet_checkpoint,
        args.nafnet_root,
        device,
    )
    print(f"strict Stage-1 checkpoint load: step={checkpoint_payload['step']}")

    seq_dirs = paired_sequence_dirs(args.data_root)
    if args.max_sequences > 0:
        seq_dirs = seq_dirs[: args.max_sequences]
    if not seq_dirs:
        raise FileNotFoundError(f"No paired LQ/HQ sequence folders found under {args.data_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_rows: list[dict[str, object]] = []
    level_values: dict[int, dict[str, list[float]]] = {}

    for seq_idx, (lq_dir, hq_dir, seq_name) in enumerate(seq_dirs, 1):
        lq_paths = image_paths(lq_dir)
        hq_paths = image_paths(hq_dir)
        if not lq_paths or not hq_paths:
            continue
        frames_list = [read_image(path) for path in lq_paths]
        gt_tensor = read_image(hq_paths[min(args.reference_index, len(hq_paths) - 1)])
        frames_list, gt_tensor = match_common_size(frames_list, gt_tensor)
        frames = torch.stack(frames_list, dim=0).to(device)
        gt = gt_tensor.unsqueeze(0).to(device)

        with torch.enable_grad():
            result = model(frames)

        history = result["reconstruction_history"]
        if history.dim() == 5:
            history = history[:, 0]
        alpha_history = result.get("alpha_history")
        if alpha_history is not None and alpha_history.dim() == 3:
            alpha_history = alpha_history[:, 0]
        residual_history = result.get("residual_history")
        if residual_history is not None and residual_history.dim() == 3:
            residual_history = residual_history[:, 0]

        motion = MotionParams(shifts=result["motion_shifts"].unsqueeze(0), reliability=result.get("motion_weights", None))
        psf_params = result.get("psf_params")
        if psf_params is not None:
            psf_params = {k: v.unsqueeze(0) if torch.is_tensor(v) and v.dim() == 0 else v for k, v in psf_params.items()}

        for level in range(history.shape[0]):
            recon = history[level].unsqueeze(0)
            predictions = model.forward_model(recon, motion, frames=frames.unsqueeze(0), psf_params=psf_params)
            reproj_per_frame = charbonnier_error(predictions, frames.unsqueeze(0), model.config.charbonnier_eps)[0]
            if level == 0 or alpha_history is None:
                alpha = model.reliability_weights(reproj_per_frame.unsqueeze(0), result.get("motion_weights", None).unsqueeze(0))[0]
            else:
                alpha = alpha_history[level - 1]
            weighted_reproj = float((alpha * reproj_per_frame).sum().detach().cpu())
            mean_reproj = float(reproj_per_frame.mean().detach().cpu())
            cur_psnr = psnr(recon, gt)
            cur_ssim = ssim(recon, gt)
            cur_edge_f1 = edge_f1_score(recon, gt, threshold=args.edge_threshold, dilate=args.edge_dilate)

            level_values.setdefault(level, {"psnr": [], "ssim": [], "edge_f1": [], "reproj": [], "weighted_reproj": []})
            level_values[level]["psnr"].append(cur_psnr)
            level_values[level]["ssim"].append(cur_ssim)
            level_values[level]["edge_f1"].append(cur_edge_f1)
            level_values[level]["reproj"].append(mean_reproj)
            level_values[level]["weighted_reproj"].append(weighted_reproj)

            row = {
                "sequence": seq_name,
                "level": level,
                "level_name": "X0_init" if level == 0 else f"X{level}",
                "psnr": cur_psnr,
                "ssim": cur_ssim,
                "edge_f1": cur_edge_f1,
                "reprojection_error_mean": mean_reproj,
                "reprojection_error_weighted": weighted_reproj,
            }
            for i, value in enumerate(tensor_list(alpha), 1):
                row[f"alpha_{i}"] = value
            for i, value in enumerate(tensor_list(reproj_per_frame), 1):
                row[f"reproj_frame_{i}"] = value
            detail_rows.append(row)
        print(f"[{seq_idx}/{len(seq_dirs)}] {seq_name} done")

    detail_csv = args.output_dir / "unfolding_level_details.csv"
    fieldnames = [
        "sequence",
        "level",
        "level_name",
        "psnr",
        "ssim",
        "edge_f1",
        "reprojection_error_mean",
        "reprojection_error_weighted",
        "alpha_1",
        "alpha_2",
        "alpha_3",
        "alpha_4",
        "alpha_5",
        "reproj_frame_1",
        "reproj_frame_2",
        "reproj_frame_3",
        "reproj_frame_4",
        "reproj_frame_5",
    ]
    with detail_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_rows = []
    for level in sorted(level_values):
        values = level_values[level]
        summary_rows.append({
            "level": level,
            "level_name": "X0_init" if level == 0 else f"X{level}",
            "num_sequences": len(values["psnr"]),
            "psnr": float(np.mean(values["psnr"])),
            "ssim": float(np.mean(values["ssim"])),
            "edge_f1": float(np.mean(values["edge_f1"])),
            "reprojection_error_mean": float(np.mean(values["reproj"])),
            "reprojection_error_weighted": float(np.mean(values["weighted_reproj"])),
        })
    summary_csv = args.output_dir / "unfolding_level_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["level", "level_name", "num_sequences", "psnr", "ssim", "edge_f1", "reprojection_error_mean", "reprojection_error_weighted"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print("saved details:", detail_csv)
    print("saved summary:", summary_csv)
    for row in summary_rows:
        print(
            f"{row['level_name']}: PSNR {row['psnr']:.4f}, SSIM {row['ssim']:.4f}, Edge-F1 {row['edge_f1']:.4f}, "
            f"reproj {row['reprojection_error_mean']:.6f}, "
            f"weighted {row['reprojection_error_weighted']:.6f}"
        )


if __name__ == "__main__":
    main()
