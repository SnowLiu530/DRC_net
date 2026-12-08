from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from physical_mf_pipeline import IterativeReconstructor, ReconstructionConfig
from physical_mf_pipeline.nafnet_adapter import (
    DEFAULT_CHECKPOINT as DEFAULT_NAFNET_CHECKPOINT,
    DEFAULT_NAFNET_ROOT,
    load_checkerboard_nafnet_initializer,
)
from physical_mf_pipeline.test_stage1 import (
    build_lpips_model,
    checkpoint_uses_adaptive_psf,
    edge_f1_score,
    image_paths,
    lpips_score,
    match_common_size,
    paired_sequence_dirs,
    psnr,
    read_image,
    ssim,
)


@dataclass(frozen=True)
class AblationSetting:
    key: str
    name: str
    phase_prior: bool
    dynamic_residual: bool
    feature_weighting: bool
    physical_weighting: bool
    bypass_reconstruction: bool = False
    status: str = "run"


ABLATIONS = [
    AblationSetting("A", "InitNet", False, False, False, False, bypass_reconstruction=True),
    AblationSetting("B", "EqualMultiFrame", False, False, True, True),
    AblationSetting("C", "FixedPhaseQuality", True, False, True, True),
    AblationSetting("D", "FeatureOnly", True, True, True, False),
    AblationSetting("E", "PhysicalOnly", True, True, False, True),
    AblationSetting("F", "RAFTAlignment", False, True, True, True, status="skipped_raft_not_implemented"),
    AblationSetting("G", "FullDRCNet", True, True, True, True),
]



def load_compatible_state_dict(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> tuple[list[str], list[str], list[str]]:
    current = model.state_dict()
    compatible = {}
    skipped = []
    for key, value in state.items():
        if key in current and current[key].shape == value.shape:
            compatible[key] = value
        elif key in current:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return list(missing), list(unexpected), skipped
def _load_checkpoint_state(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], bool]:
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    return state, checkpoint_uses_adaptive_psf(state)


def build_model(args: argparse.Namespace, device: torch.device, setting: AblationSetting) -> IterativeReconstructor:
    state, adaptive_from_ckpt = _load_checkpoint_state(args.stage1_checkpoint, device)
    adaptive_psf = args.adaptive_psf or adaptive_from_ckpt
    init_net = load_checkerboard_nafnet_initializer(
        checkpoint=args.nafnet_checkpoint,
        nafnet_root=args.nafnet_root,
        device=device,
        freeze=True,
    )
    config = ReconstructionConfig(
        reference_index=args.reference_index,
        num_iters=args.iters,
        step_size=args.step,
        gamma=args.gamma,
        qmin=args.qmin,
        charbonnier_eps=args.charbonnier_eps,
        use_motion_weights=True,
        motion_weight_floor=args.motion_weight_floor,
        learnable_steps=True,
        adaptive_psf=adaptive_psf,
        psf_reg_weight=args.psf_reg_weight,
        feature_width=args.feature_width,
        residual_scale=args.residual_scale,
        use_phase_prior=setting.phase_prior,
        use_dynamic_residual=setting.dynamic_residual,
        use_feature_domain=setting.feature_weighting,
        use_physical_domain=setting.physical_weighting,
        bypass_reconstruction=setting.bypass_reconstruction,
    )
    model = IterativeReconstructor(init_net=init_net, config=config).to(device)
    missing, unexpected, skipped = load_compatible_state_dict(model, state)
    if missing:
        print(f"[warn][{setting.key}] missing keys: {missing}")
    if unexpected:
        print(f"[warn][{setting.key}] unexpected keys: {unexpected}")
    model.eval()
    return model


def evaluate_setting(
    args: argparse.Namespace,
    device: torch.device,
    setting: AblationSetting,
    seq_dirs: list[tuple[Path, Path, str]],
    lpips_model,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if setting.status != "run":
        summary = {
            "setting": setting.key,
            "name": setting.name,
            "phase_prior": int(setting.phase_prior),
            "dynamic_residual": int(setting.dynamic_residual),
            "feature_weighting": int(setting.feature_weighting),
            "physical_weighting": int(setting.physical_weighting),
            "status": setting.status,
            "num_sequences": 0,
            "psnr": "",
            "ssim": "",
            "lpips": "",
            "edge_f1": "",
        }
        return [], summary

    model = build_model(args, device, setting)
    rows: list[dict[str, object]] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    lpips_values: list[float] = []
    edge_f1_values: list[float] = []

    for idx, (lq_dir, hq_dir, seq_name) in enumerate(seq_dirs, 1):
        lq_paths = image_paths(lq_dir)
        hq_paths = image_paths(hq_dir)
        if not lq_paths or not hq_paths:
            continue
        frame_list = [read_image(p) for p in lq_paths]
        gt_tensor = read_image(hq_paths[min(args.reference_index, len(hq_paths) - 1)])
        frame_list, gt_tensor = match_common_size(frame_list, gt_tensor)
        frames = torch.stack(frame_list, dim=0).to(device)
        gt = gt_tensor.unsqueeze(0).to(device)

        with torch.enable_grad():
            result = model(frames)
        recon = result["reconstruction"]
        if recon.dim() == 3:
            recon = recon.unsqueeze(0)

        cur_psnr = psnr(recon, gt)
        cur_ssim = ssim(recon, gt)
        cur_lpips = lpips_score(recon, gt, lpips_model)
        cur_edge_f1 = edge_f1_score(recon, gt, threshold=args.edge_threshold, dilate=args.edge_dilate)
        psnr_values.append(cur_psnr)
        ssim_values.append(cur_ssim)
        lpips_values.append(cur_lpips)
        edge_f1_values.append(cur_edge_f1)
        rows.append({
            "setting": setting.key,
            "name": setting.name,
            "sequence": seq_name,
            "psnr": cur_psnr,
            "ssim": cur_ssim,
            "lpips": cur_lpips,
            "edge_f1": cur_edge_f1,
        })
        print(
            f"[{setting.key} {idx}/{len(seq_dirs)}] {seq_name} "
            f"PSNR {cur_psnr:.4f} SSIM {cur_ssim:.6f} "
            f"LPIPS {cur_lpips:.6f} Edge-F1 {cur_edge_f1:.6f}"
        )

    summary = {
        "setting": setting.key,
        "name": setting.name,
        "phase_prior": int(setting.phase_prior),
        "dynamic_residual": int(setting.dynamic_residual),
        "feature_weighting": int(setting.feature_weighting),
        "physical_weighting": int(setting.physical_weighting),
        "status": "done",
        "num_sequences": len(psnr_values),
        "psnr": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "ssim": float(np.mean(ssim_values)) if ssim_values else float("nan"),
        "lpips": float(np.nanmean(lpips_values)) if lpips_values else float("nan"),
        "edge_f1": float(np.mean(edge_f1_values)) if edge_f1_values else float("nan"),
    }
    return rows, summary


def parse_settings(value: str) -> set[str]:
    if value.lower() in {"all", "a-g", "abcdefg"}:
        return {item.key for item in ABLATIONS}
    return {part.strip().upper() for part in value.split(",") if part.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage-1 DRC-Net ablation experiments.")
    parser.add_argument("--data-root", default="data/test", type=Path)
    parser.add_argument("--stage1-checkpoint", default="checkpoints/drcnet.pth", type=Path)
    parser.add_argument("--nafnet-root", default=DEFAULT_NAFNET_ROOT, type=Path)
    parser.add_argument("--nafnet-checkpoint", default=DEFAULT_NAFNET_CHECKPOINT, type=Path)
    parser.add_argument("--output-dir", default="outputs/ablation", type=Path)
    parser.add_argument("--settings", default="all", help="Comma separated settings, e.g. A,B,C,G. Default: all.")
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
    parser.add_argument("--adaptive-psf", action="store_true", help="Force adaptive PSF model construction.")
    parser.add_argument("--psf-reg-weight", default=1e-3, type=float)
    parser.add_argument("--max-sequences", default=0, type=int, help="0 means evaluate all sequences.")
    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS calculation.")
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--edge-threshold", default=0.1, type=float)
    parser.add_argument("--edge-dilate", default=1, type=int)
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    seq_dirs = paired_sequence_dirs(args.data_root)
    if args.max_sequences > 0:
        seq_dirs = seq_dirs[: args.max_sequences]
    if not seq_dirs:
        raise FileNotFoundError(f"No paired LQ/HQ sequence folders found under {args.data_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = parse_settings(args.settings)
    lpips_model = None if args.no_lpips else build_lpips_model(device, args.lpips_net)

    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for setting in ABLATIONS:
        if setting.key not in selected:
            continue
        rows, summary = evaluate_setting(args, device, setting, seq_dirs, lpips_model)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"[summary {setting.key}] status={summary['status']} "
            f"PSNR={summary['psnr']} SSIM={summary['ssim']} "
            f"LPIPS={summary['lpips']} Edge-F1={summary['edge_f1']}"
        )

    metrics_csv = args.output_dir / "ablation_metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["setting", "name", "sequence", "psnr", "ssim", "lpips", "edge_f1"])
        writer.writeheader()
        writer.writerows(all_rows)

    summary_csv = args.output_dir / "ablation_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "setting",
                "name",
                "phase_prior",
                "dynamic_residual",
                "feature_weighting",
                "physical_weighting",
                "status",
                "num_sequences",
                "psnr",
                "ssim",
                "lpips",
                "edge_f1",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("saved metrics:", metrics_csv)
    print("saved summary:", summary_csv)


if __name__ == "__main__":
    main()
