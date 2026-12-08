from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from physical_mf_pipeline.ablation_experiments.test_stage1_ablation import AblationSetting, build_model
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


SETTINGS = [
    AblationSetting("B", "EqualMultiFrame", False, False, True, True),
    AblationSetting("C", "FixedPhaseQuality", True, False, True, True),
    AblationSetting("G", "FullDRCNet", True, True, True, True),
]

METHOD_LABELS = {"B": "B Equal", "C": "C Phase", "G": "G Full"}
COLORS = {"B": "#7D8794", "C": "#4C72B0", "G": "#C44E52"}
CONDITION_COLORS = {"clean": "#D8DCE3", "stress": "#C44E52"}
FRAME_COLORS = {"normal": "#59636F", "corrupted": "#C44E52"}


def parse_bad_frames(value: str) -> list[int]:
    frames = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not frames:
        raise ValueError("--bad-frames cannot be empty")
    return frames


def gaussian_kernel(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx.square() + yy.square()) / (2 * sigma**2))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel.view(1, 1, kernel_size, kernel_size)


def blur_frame(frame: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    kernel = gaussian_kernel(kernel_size, sigma, frame.device, frame.dtype).repeat(frame.shape[0], 1, 1, 1)
    return F.conv2d(frame.unsqueeze(0), kernel, padding=kernel_size // 2, groups=frame.shape[0])[0]


def shift_frame(frame: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    c, h, w = frame.shape
    theta = torch.tensor(
        [[[1.0, 0.0, -2.0 * dx / max(w - 1, 1)], [0.0, 1.0, -2.0 * dy / max(h - 1, 1)]]],
        device=frame.device,
        dtype=frame.dtype,
    )
    grid = F.affine_grid(theta, size=(1, c, h, w), align_corners=False)
    shifted = F.grid_sample(frame.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return shifted[0]


def corrupt_frames(frames: torch.Tensor, bad_frames: list[int], args: argparse.Namespace) -> torch.Tensor:
    out = frames.clone()
    gen = torch.Generator(device=frames.device)
    gen.manual_seed(args.seed)
    for bad_order, idx in enumerate(bad_frames):
        if idx < 0 or idx >= out.shape[0]:
            raise IndexError(f"Bad frame index {idx} out of range for T={out.shape[0]}")
        if args.corruption == "blackwhite":
            out[idx] = torch.zeros_like(out[idx]) if bad_order % 2 == 0 else torch.ones_like(out[idx])
            continue
        frame = out[idx]
        if args.corruption in {"noise", "mixed"}:
            noise = torch.randn(frame.shape, generator=gen, device=frame.device, dtype=frame.dtype) * args.noise_std
            frame = frame + noise
        if args.corruption in {"blur", "mixed"}:
            frame = blur_frame(frame.clamp(0, 1), args.blur_kernel, args.blur_sigma)
        if args.corruption in {"shift", "mixed"}:
            frame = shift_frame(frame.clamp(0, 1), args.shift_dx, args.shift_dy)
        out[idx] = frame.clamp(0, 1)
    return out


def load_sequence(seq: tuple[Path, Path, str], reference_index: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lq_dir, hq_dir, _ = seq
    lq_paths = image_paths(lq_dir)
    hq_paths = image_paths(hq_dir)
    if not lq_paths or not hq_paths:
        raise FileNotFoundError(f"Missing LQ/HQ images in {lq_dir.parent}")
    frames_list = [read_image(path) for path in lq_paths]
    gt_tensor = read_image(hq_paths[min(reference_index, len(hq_paths) - 1)])
    frames_list, gt_tensor = match_common_size(frames_list, gt_tensor)
    frames = torch.stack(frames_list, dim=0).to(device)
    gt = gt_tensor.unsqueeze(0).to(device)
    return frames, gt


def normalize_alpha_history(result: dict[str, torch.Tensor]) -> torch.Tensor:
    alpha = result.get("alpha_history")
    if alpha is None:
        alpha = result.get("physical_alpha")
        if alpha is None:
            raise KeyError("Model output has neither alpha_history nor physical_alpha")
        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(0)
        if alpha.dim() == 2 and alpha.shape[0] == 1:
            alpha = alpha.repeat(1, 1)
        return alpha.detach()
    if alpha.dim() == 3 and alpha.shape[1] == 1:
        alpha = alpha[:, 0]
    elif alpha.dim() == 3:
        alpha = alpha.mean(dim=1)
    return alpha.detach()


def run_one(model, frames: torch.Tensor, gt: torch.Tensor, args: argparse.Namespace) -> tuple[dict[str, float], torch.Tensor]:
    with torch.enable_grad():
        result = model(frames)
    recon = result["reconstruction"]
    if recon.dim() == 3:
        recon = recon.unsqueeze(0)
    metrics = {
        "psnr": psnr(recon, gt),
        "ssim": ssim(recon, gt),
        "edge_f1": edge_f1_score(recon, gt, threshold=args.edge_threshold, dilate=args.edge_dilate),
    }
    alpha = normalize_alpha_history(result).cpu()
    return metrics, alpha


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=0))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(metric_rows: list[dict[str, object]], alpha_rows: list[dict[str, object]], bad_frames: list[int]) -> list[dict[str, object]]:
    summary_rows: list[dict[str, object]] = []
    for setting in ["B", "C", "G"]:
        for condition in ["clean", "stress"]:
            subset = [r for r in metric_rows if r["setting"] == setting and r["condition"] == condition]
            row: dict[str, object] = {"setting": setting, "name": METHOD_LABELS[setting], "condition": condition, "num_sequences": len(subset)}
            for key in ["psnr", "ssim", "edge_f1"]:
                mean, std = mean_std([float(r[key]) for r in subset])
                row[f"{key}_mean"] = mean
                row[f"{key}_std"] = std
            summary_rows.append(row)

    for setting in ["B", "C", "G"]:
        clean = next(r for r in summary_rows if r["setting"] == setting and r["condition"] == "clean")
        stress = next(r for r in summary_rows if r["setting"] == setting and r["condition"] == "stress")
        for key in ["psnr", "ssim", "edge_f1"]:
            stress[f"delta_{key}_vs_clean"] = float(stress[f"{key}_mean"]) - float(clean[f"{key}_mean"])

    for setting in ["B", "C", "G"]:
        for condition in ["clean", "stress"]:
            subset = [r for r in alpha_rows if r["setting"] == setting and r["condition"] == condition and int(r["frame_index"]) in bad_frames]
            if not subset:
                continue
            mean, std = mean_std([float(r["alpha_final"]) for r in subset])
            for row in summary_rows:
                if row["setting"] == setting and row["condition"] == condition:
                    row["bad_frame_alpha_final_mean"] = mean
                    row["bad_frame_alpha_final_std"] = std
    return summary_rows


def setup_plot_style() -> None:
    import matplotlib as mpl
    from matplotlib import font_manager

    for font_path in (
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
        Path(r"C:\Windows\Fonts\timesi.ttf"),
        Path(r"C:\Windows\Fonts\timesbi.ttf"),
    ):
        if font_path.exists():
            font_manager.fontManager.addfont(font_path)

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Tinos", "Times", "DejaVu Serif", "serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
        }
    )


def paired_metric_drop(metric_rows: list[dict[str, object]], setting: str, metric: str) -> np.ndarray:
    values: dict[tuple[str, str], float] = {}
    for row in metric_rows:
        if row["setting"] == setting:
            values[(str(row["sequence"]), str(row["condition"]))] = float(row[metric])
    sequences = sorted({sequence for sequence, condition in values if condition == "clean"})
    drops = [
        values[(sequence, "clean")] - values[(sequence, "stress")]
        for sequence in sequences
        if (sequence, "stress") in values
    ]
    return np.asarray(drops, dtype=float)


def plot_clean_stress(ax, metric_rows: list[dict[str, object]], metric: str, ylabel: str, title: str) -> None:
    settings = ["B", "C", "G"]
    conditions = ["clean", "stress"]
    x = np.arange(len(settings), dtype=float)
    width = 0.34
    offsets = {"clean": -width / 2, "stress": width / 2}
    all_means = []
    all_ci95 = []
    for condition in conditions:
        means = []
        ci95 = []
        for setting in settings:
            vals = np.asarray(
                [float(r[metric]) for r in metric_rows if r["setting"] == setting and r["condition"] == condition],
                dtype=float,
            )
            means.append(float(np.mean(vals)))
            ci95.append(1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        means_arr = np.asarray(means)
        ci_arr = np.asarray(ci95)
        all_means.extend(means)
        all_ci95.extend(ci95)
        xpos = x + offsets[condition]
        face = CONDITION_COLORS[condition]
        edge = "#7D8794" if condition == "clean" else CONDITION_COLORS["stress"]
        ax.bar(xpos, means_arr, width=width * 0.88, color=face, edgecolor=edge, linewidth=0.75, zorder=2)
        ax.errorbar(xpos, means_arr, yerr=ci_arr, fmt="none", ecolor=edge, elinewidth=0.75, capsize=1.8, zorder=3)
        decimals = 3 if metric == "psnr" else 4
        align_i = "right" if condition == "clean" else "left"
        shift = -0.025 if condition == "clean" else 0.025
        for xpos_i, mean_i, ci_i in zip(xpos, means_arr, ci_arr):
            ax.text(
                xpos_i + shift,
                mean_i + ci_i,
                f"{mean_i:.{decimals}f}",
                ha=align_i,
                va="bottom",
                fontsize=5.0,
            )
    means_np = np.asarray(all_means)
    ci_np = np.asarray(all_ci95)
    lower = float(np.min(means_np - ci_np))
    upper = float(np.max(means_np + ci_np))
    pad = max((upper - lower) * 0.15, 0.002 if metric == "psnr" else 0.0002)
    ax.set_ylim(lower - pad, upper + pad)
    for idx, setting in enumerate(settings):
        drop = float(np.mean(paired_metric_drop(metric_rows, setting, metric)))
        decimals = 3 if metric == "psnr" else 4
        ax.text(idx, lower - pad * 0.52, f"Δ={drop:.{decimals}f}", ha="center", va="center", fontsize=5.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["B\nEqual", "C\nPhase", "G\nFull"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8.0, pad=6)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.65)
    ax.set_axisbelow(True)


def frame_alpha_statistics(
    alpha_rows: list[dict[str, object]], bad_frames: list[int]
) -> tuple[list[int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    rows = [r for r in alpha_rows if r["setting"] == "G" and r["condition"] == "stress"]
    stored_levels = sorted({int(r["iter"]) for r in rows})
    means: dict[int, np.ndarray] = {}
    stds: dict[int, np.ndarray] = {}
    for frame_index in range(5):
        frame_means = []
        frame_stds = []
        for stored_k in stored_levels:
            vals = np.asarray(
                [
                    float(r["alpha"])
                    for r in rows
                    if int(r["frame_index"]) == frame_index and int(r["iter"]) == stored_k
                ],
                dtype=float,
            )
            frame_means.append(float(np.mean(vals)))
            frame_stds.append(float(np.std(vals, ddof=0)))
        means[frame_index] = np.asarray(frame_means)
        stds[frame_index] = np.asarray(frame_stds)
    return stored_levels, means, stds


def plot_alpha(ax, alpha_rows: list[dict[str, object]], bad_frames: list[int]):
    stored_levels, means, stds = frame_alpha_statistics(alpha_rows, bad_frames)
    display_levels = np.arange(1, len(stored_levels) + 1)
    frame_styles = {
        0: ("#C44E52", "--", "o"),
        1: ("#7D8794", "-", "s"),
        2: ("#2F4858", "-", "^"),
        3: ("#A3ACB6", "-", "D"),
        4: ("#E17C45", "--", "v"),
    }
    handles = []
    labels = []
    for frame_index in range(5):
        color, linestyle, marker = frame_styles[frame_index]
        label = f"F{frame_index + 1} {'corrupted' if frame_index in bad_frames else 'normal'}"
        line = ax.plot(
            display_levels,
            means[frame_index],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=3.0,
            linewidth=1.25,
            zorder=3,
        )[0]
        ax.fill_between(
            display_levels,
            means[frame_index] - stds[frame_index],
            means[frame_index] + stds[frame_index],
            color=color,
            alpha=0.055,
            linewidth=0,
            zorder=1,
        )
        # Fixed annotation lanes keep all values clear of curves, markers,
        # uncertainty ribbons, and one another at the final print size.
        label_lanes = (-0.028, 0.182, 0.465, 0.318, 0.150)
        for stage, value in zip(display_levels, means[frame_index]):
            value_label = "<.001" if value < 0.0005 else f"{value:.3f}"
            ax.text(
                stage,
                label_lanes[frame_index],
                value_label,
                color=color,
                ha="center",
                va="center",
                fontsize=5.0,
            )
        handles.append(line)
        labels.append(label)
    ax.set_xlabel("Unfolding stage k")
    ax.set_xticks(display_levels)
    ax.set_ylim(-0.045, 0.49)
    ax.set_ylabel("Mean normalized attention, αₜ(k)")
    ax.set_title("Normalized attention", fontsize=8.0, pad=6)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.65)
    ax.set_axisbelow(True)
    return handles, labels


def plot_final_contribution(ax, alpha_rows: list[dict[str, object]], bad_frames: list[int]) -> None:
    _, means, stds = frame_alpha_statistics(alpha_rows, bad_frames)
    final_means = np.asarray([means[idx][-1] for idx in range(5)])
    final_stds = np.asarray([stds[idx][-1] for idx in range(5)])
    colors = ["#C44E52", "#7D8794", "#2F4858", "#A3ACB6", "#E17C45"]
    x = np.arange(5)
    ax.bar(x, final_means, width=0.68, color=colors, alpha=0.92, zorder=2)
    ax.errorbar(x, final_means, yerr=final_stds, fmt="none", ecolor="#333333", elinewidth=0.75, capsize=1.8, zorder=3)
    for idx, value in enumerate(final_means):
        ax.text(idx, value + final_stds[idx] + 0.007, f"{value:.3f}", ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{i + 1}{'*' if i in bad_frames else ''}" for i in range(5)])
    ax.set_ylabel("Final attention mass")
    ax.set_ylim(0, max(0.36, float(np.max(final_means + final_stds)) + 0.04))
    ax.set_title("Final attention (k=4)", fontsize=8.0, pad=6)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.65)
    ax.set_axisbelow(True)


def plot_figure(metric_rows: list[dict[str, object]], alpha_rows: list[dict[str, object]], output_base: Path, bad_frames: list[int], args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    setup_plot_style()
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.1, 2.78),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.25, 1.0]},
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.24, top=0.70, wspace=0.60)
    plot_clean_stress(axes[0], metric_rows, "psnr", "PSNR (dB)", "Reconstruction fidelity")
    axes[0].text(-0.24, 1.10, "a", transform=axes[0].transAxes, fontsize=9, fontweight="bold", va="top")
    plot_clean_stress(axes[1], metric_rows, "edge_f1", "Edge-F1", "Structure fidelity")
    axes[1].text(-0.24, 1.10, "b", transform=axes[1].transAxes, fontsize=9, fontweight="bold", va="top")
    handles, labels = plot_alpha(axes[2], alpha_rows, bad_frames)
    axes[2].text(-0.22, 1.10, "c", transform=axes[2].transAxes, fontsize=9, fontweight="bold", va="top")
    plot_final_contribution(axes[3], alpha_rows, bad_frames)
    axes[3].text(-0.24, 1.10, "d", transform=axes[3].transAxes, fontsize=9, fontweight="bold", va="top")

    fig.suptitle("Unreliable-frame stress test without retraining", fontsize=8.8, y=0.975)
    condition_handles = [
        Patch(facecolor=CONDITION_COLORS["clean"], edgecolor="#7D8794", label="Clean"),
        Patch(facecolor=CONDITION_COLORS["stress"], edgecolor=CONDITION_COLORS["stress"], label="Stress"),
    ]
    fig.legend(
        condition_handles,
        ["Clean", "Stress"],
        loc="upper center",
        bbox_to_anchor=(0.20, 0.88),
        ncol=2,
        fontsize=5.4,
        handlelength=1.2,
        columnspacing=0.9,
        frameon=False,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.72, 0.88),
        ncol=5,
        fontsize=5.2,
        handlelength=1.25,
        columnspacing=0.65,
        frameon=False,
    )
    fig.text(
        0.5,
        0.035,
        f"Corruption: {args.corruption}; F1 and F5 are corrupted (*). Means over 164 sequences; a,b: mean ± 95% CI with paired drops Δ; c,d: mean ± SD.",
        ha="center",
        va="center",
        fontsize=6.0,
    )
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".png", ".svg", ".pdf", ".tiff"]:
        fig.savefig(output_base.with_suffix(suffix), dpi=600, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test B/C/G by corrupting 1-2 frames at inference time only.")
    parser.add_argument("--data-root", default="data/test", type=Path)
    parser.add_argument("--stage1-checkpoint", default="checkpoints/drcnet.pth", type=Path)
    parser.add_argument("--nafnet-root", default=DEFAULT_NAFNET_ROOT, type=Path)
    parser.add_argument("--nafnet-checkpoint", default="checkpoints/nafnet_initializer.pth", type=Path)
    parser.add_argument("--output-dir", default="outputs/random_corruption", type=Path)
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
    parser.add_argument("--adaptive-psf", action="store_true")
    parser.add_argument("--edge-threshold", default=0.1, type=float)
    parser.add_argument("--edge-dilate", default=1, type=int)
    parser.add_argument("--max-sequences", default=0, type=int)
    parser.add_argument("--bad-frames", default="0,4", help="0-based frame indices to corrupt, e.g. 0 or 0,4.")
    parser.add_argument("--corruption", default="mixed", choices=["noise", "blur", "shift", "mixed", "blackwhite"])
    parser.add_argument("--noise-std", default=0.08, type=float)
    parser.add_argument("--blur-kernel", default=9, type=int)
    parser.add_argument("--blur-sigma", default=2.0, type=float)
    parser.add_argument("--shift-dx", default=3.0, type=float)
    parser.add_argument("--shift-dy", default=-2.0, type=float)
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()

    bad_frames = parse_bad_frames(args.bad_frames)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    seq_dirs = paired_sequence_dirs(args.data_root)
    if args.max_sequences > 0:
        seq_dirs = seq_dirs[: args.max_sequences]
    if not seq_dirs:
        raise FileNotFoundError(f"No paired LQ/HQ sequence folders found under {args.data_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    alpha_rows: list[dict[str, object]] = []
    config_rows = [{k: str(v) for k, v in vars(args).items()}]
    config_rows[0]["bad_frames_0_based"] = ",".join(str(i) for i in bad_frames)
    config_rows[0]["bad_frames_1_based"] = ",".join(str(i + 1) for i in bad_frames)

    for setting in SETTINGS:
        print(f"========== setting {setting.key} {setting.name} ==========")
        model = build_model(args, device, setting)
        model.eval()
        for seq_idx, seq in enumerate(seq_dirs, 1):
            frames, gt = load_sequence(seq, args.reference_index, device)
            frame_sets = {"clean": frames, "stress": corrupt_frames(frames, bad_frames, args)}
            for condition, cur_frames in frame_sets.items():
                metrics, alpha = run_one(model, cur_frames, gt, args)
                metric_rows.append({
                    "setting": setting.key,
                    "name": setting.name,
                    "condition": condition,
                    "sequence": seq[2],
                    **metrics,
                })
                if alpha.dim() == 1:
                    alpha = alpha.unsqueeze(0)
                for k in range(alpha.shape[0]):
                    for frame_idx in range(alpha.shape[1]):
                        alpha_rows.append({
                            "setting": setting.key,
                            "name": setting.name,
                            "condition": condition,
                            "sequence": seq[2],
                            "iter": k,
                            "frame_index": frame_idx,
                            "frame_id": frame_idx + 1,
                            "is_corrupted": int(frame_idx in bad_frames),
                            "alpha": float(alpha[k, frame_idx]),
                            "alpha_final": float(alpha[-1, frame_idx]),
                        })
            print(f"[{setting.key} {seq_idx}/{len(seq_dirs)}] {seq[2]} done")

    summary_rows = summarize(metric_rows, alpha_rows, bad_frames)
    metric_csv = args.output_dir / "unreliable_frame_stress_metrics.csv"
    alpha_csv = args.output_dir / "unreliable_frame_stress_alpha.csv"
    summary_csv = args.output_dir / "unreliable_frame_stress_summary.csv"
    config_csv = args.output_dir / "unreliable_frame_stress_config.csv"
    write_csv(metric_csv, metric_rows, ["setting", "name", "condition", "sequence", "psnr", "ssim", "edge_f1"])
    write_csv(
        alpha_csv,
        alpha_rows,
        ["setting", "name", "condition", "sequence", "iter", "frame_index", "frame_id", "is_corrupted", "alpha", "alpha_final"],
    )
    summary_fields = sorted({key for row in summary_rows for key in row.keys()})
    write_csv(summary_csv, summary_rows, summary_fields)
    write_csv(config_csv, config_rows, list(config_rows[0].keys()))

    output_base = args.output_dir / "unreliable_frame_stress_bc_g"
    plot_figure(metric_rows, alpha_rows, output_base, bad_frames, args)
    print("saved metrics:", metric_csv)
    print("saved alpha:", alpha_csv)
    print("saved summary:", summary_csv)
    print("saved config:", config_csv)
    for suffix in [".png", ".svg", ".pdf", ".tiff"]:
        print("saved figure:", output_base.with_suffix(suffix))
    for row in summary_rows:
        if row["condition"] == "stress":
            print(
                f"{row['setting']} stress: PSNR {float(row['psnr_mean']):.4f}, "
                f"Edge-F1 {float(row['edge_f1_mean']):.4f}, "
                f"bad-alpha {float(row.get('bad_frame_alpha_final_mean', float('nan'))):.4f}"
            )


if __name__ == "__main__":
    main()

