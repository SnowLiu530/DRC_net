from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from physical_mf_pipeline import IterativeReconstructor, ReconstructionConfig
from physical_mf_pipeline.nafnet_adapter import (
    DEFAULT_CHECKPOINT as DEFAULT_NAFNET_CHECKPOINT,
    DEFAULT_NAFNET_ROOT,
    load_checkerboard_nafnet_initializer,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_paths(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS])


def paired_sequence_dirs(root: Path) -> list[tuple[Path, Path, str]]:
    nested = [
        (p / "LQ", p / "HQ", p.name)
        for p in sorted(root.iterdir())
        if (p / "LQ").is_dir() and (p / "HQ").is_dir()
    ]
    if nested:
        return nested
    lq_root = root / "LQ"
    hq_root = root / "HQ"
    if lq_root.is_dir() and hq_root.is_dir():
        hq_dirs = {p.name: p for p in hq_root.iterdir() if p.is_dir()}
        return [
            (lq_dir, hq_dirs[lq_dir.name], lq_dir.name)
            for lq_dir in sorted(lq_root.iterdir())
            if lq_dir.is_dir() and lq_dir.name in hq_dirs
        ]
    return []


def read_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def center_crop_tensor(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    _, h, w = image.shape
    top = max((h - height) // 2, 0)
    left = max((w - width) // 2, 0)
    return image[:, top:top + height, left:left + width]


def match_common_size(frames: list[torch.Tensor], gt: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    heights = [frame.shape[-2] for frame in frames] + [gt.shape[-2]]
    widths = [frame.shape[-1] for frame in frames] + [gt.shape[-1]]
    height = min(heights)
    width = min(widths)
    frames = [center_crop_tensor(frame, height, width) for frame in frames]
    gt = center_crop_tensor(gt, height, width)
    return frames, gt

def tensor_to_uint8_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().float().clamp(0, 1)
    if tensor.dim() == 4:
        tensor = tensor[0]
    array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_uint8_image(tensor).save(path)


def _turbo_colormap(values: np.ndarray) -> np.ndarray:
    values = np.clip(values.astype(np.float32), 0.0, 1.0)
    anchors = np.array([
        [48, 18, 59],
        [50, 98, 172],
        [32, 166, 172],
        [121, 209, 81],
        [253, 231, 37],
        [240, 117, 37],
        [165, 0, 38],
    ], dtype=np.float32) / 255.0
    pos = values * (len(anchors) - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.clip(lo + 1, 0, len(anchors) - 1)
    frac = (pos - lo)[..., None]
    return anchors[lo] * (1.0 - frac) + anchors[hi] * frac


def save_heatmap(array: np.ndarray, path: Path, scale: int = 8, log_view: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = array.astype(np.float32)
    raw_min = float(raw.min())
    raw_max = float(raw.max())
    display = np.log10(raw - raw_min + 1e-8) if log_view else raw
    lo = float(np.percentile(display, 1.0))
    hi = float(np.percentile(display, 99.8))
    norm = np.clip((display - lo) / (hi - lo + 1e-8), 0.0, 1.0)

    rgb = _turbo_colormap(norm)
    image = Image.fromarray((rgb * 255).round().astype(np.uint8))
    image = image.resize((image.width * scale, image.height * scale), Image.Resampling.BICUBIC)

    bar_w = 18
    gap = 12
    label_w = 110
    canvas = Image.new('RGB', (image.width + gap + bar_w + label_w, image.height + 28), 'white')
    canvas.paste(image, (0, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((0, 2), 'PSF heatmap (log scale)' if log_view else 'PSF heatmap', fill=(0, 0, 0))

    bar_h = image.height
    grad = np.linspace(1.0, 0.0, bar_h, dtype=np.float32)[:, None]
    bar_rgb = _turbo_colormap(np.repeat(grad, bar_w, axis=1))
    bar = Image.fromarray((bar_rgb * 255).round().astype(np.uint8))
    bar_x = image.width + gap
    canvas.paste(bar, (bar_x, 18))
    draw.rectangle((bar_x, 18, bar_x + bar_w - 1, 18 + bar_h - 1), outline=(0, 0, 0))
    draw.text((bar_x + bar_w + 6, 18), f'{raw_max:.2e}', fill=(0, 0, 0))
    draw.text((bar_x + bar_w + 6, 18 + bar_h - 12), f'{raw_min:.2e}', fill=(0, 0, 0))
    canvas.save(path)


def save_psf_visualization(
    model: IterativeReconstructor,
    path: Path,
    psf_params: dict[str, torch.Tensor] | None = None,
) -> None:
    with torch.no_grad():
        kernel = model.forward_model.get_kernel(
            channels=1,
            dtype=torch.float32,
            device=torch.device('cpu'),
            psf_params={k: v.detach().cpu() for k, v in psf_params.items()} if psf_params is not None else None,
        )
        psf = kernel[0, 0, 0] if kernel.dim() == 5 else kernel[0, 0]
    save_heatmap(psf.detach().cpu().numpy(), path, scale=8, log_view=True)


def save_motion_visualization(
    shifts: torch.Tensor,
    weights: torch.Tensor | None,
    alpha: torch.Tensor | None,
    path: Path,
    canvas_size: int = 320,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shifts_np = shifts.detach().cpu().float().numpy()
    weights_np = None if weights is None else weights.detach().cpu().float().numpy()
    alpha_np = None if alpha is None else alpha.detach().cpu().float().numpy()

    image = Image.new('RGB', (canvas_size, canvas_size), 'white')
    draw = ImageDraw.Draw(image)
    margin = 42
    plot_min = margin
    plot_max = canvas_size - margin
    plot_size = plot_max - plot_min

    max_abs = float(np.max(np.abs(shifts_np))) if shifts_np.size else 0.0
    axis_range = max(max_abs * 1.25, 1e-3)

    def to_xy(dx: float, dy: float) -> tuple[float, float]:
        x = plot_min + (dx + axis_range) / (2.0 * axis_range) * plot_size
        y = plot_max - (dy + axis_range) / (2.0 * axis_range) * plot_size
        return x, y

    center_x, center_y = to_xy(0.0, 0.0)
    draw.rectangle((plot_min, plot_min, plot_max, plot_max), outline=(210, 210, 210))
    draw.line((plot_min, center_y, plot_max, center_y), fill=(220, 220, 220), width=1)
    draw.line((center_x, plot_min, center_x, plot_max), fill=(220, 220, 220), width=1)
    draw.text((8, 8), 'Phase trajectory dx/dy (auto zoom)', fill=(0, 0, 0))
    draw.text((8, 24), f'axis range: +/-{axis_range:.4f} px', fill=(70, 70, 70))

    points = []
    for i, (dx, dy) in enumerate(shifts_np):
        x, y = to_xy(float(dx), float(dy))
        points.append((x, y))
        radius = 5
        color = (220, 80, 60) if i == len(shifts_np) // 2 else (60, 120, 220)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))
        label = f'I{i + 1}'
        if weights_np is not None:
            label += f' q={weights_np[i]:.2f}'
        if alpha_np is not None:
            label += f' a={alpha_np[i]:.2f}'
        draw.text((x + 7, y - 7), label, fill=(0, 0, 0))

    if len(points) > 1:
        draw.line(points, fill=(40, 40, 40), width=2)
    draw.text((plot_min, plot_max + 8), '-dx', fill=(80, 80, 80))
    draw.text((plot_max - 18, plot_max + 8), '+dx', fill=(80, 80, 80))
    draw.text((plot_min - 32, plot_min), '+dy', fill=(80, 80, 80))
    draw.text((plot_min - 32, plot_max - 10), '-dy', fill=(80, 80, 80))
    image.save(path)

def save_forward_lq_comparison(
    predicted: torch.Tensor,
    observed: torch.Tensor,
    path: Path,
    title_left: str,
    title_right: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_img = tensor_to_uint8_image(predicted)
    obs_img = tensor_to_uint8_image(observed)
    w, h = pred_img.size
    canvas = Image.new("RGB", (w * 2, h + 24), "white")
    canvas.paste(pred_img, (0, 24))
    canvas.paste(obs_img, (w, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title_left, fill=(0, 0, 0))
    draw.text((w + 4, 4), title_right, fill=(0, 0, 0))
    canvas.save(path)


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1)).item()
    return -10.0 * math.log10(max(mse, 1e-12))


def gaussian_window(size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).view(1, 1, size, size)
    return window.repeat(channels, 1, 1, 1)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)

    channels = pred.shape[1]
    window = gaussian_window(11, 1.5, channels, pred.device, pred.dtype)
    mu_x = F.conv2d(pred, window, padding=5, groups=channels)
    mu_y = F.conv2d(target, window, padding=5, groups=channels)
    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(pred * pred, window, padding=5, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(target * target, window, padding=5, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, padding=5, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return float(score.mean().item())



def build_lpips_model(device: torch.device, net: str = "alex"):
    try:
        import lpips  # type: ignore
    except ImportError:
        print("[warn] lpips package is not installed; LPIPS will be NaN.")
        return None
    model = lpips.LPIPS(net=net).to(device)
    model.eval()
    return model


def lpips_score(pred: torch.Tensor, target: torch.Tensor, model) -> float:
    if model is None:
        return float("nan")
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    with torch.no_grad():
        score = model(pred * 2.0 - 1.0, target * 2.0 - 1.0)
    return float(score.mean().item())


def rgb_to_gray(image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    r, g, b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def sobel_edges(image: torch.Tensor, threshold: float = 0.1, dilate: int = 1) -> torch.Tensor:
    gray = rgb_to_gray(image.clamp(0, 1))
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx.square() + gy.square() + 1e-12)
    scale = mag.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    edge = (mag / scale) > threshold
    if dilate > 0:
        edge = F.max_pool2d(edge.float(), kernel_size=2 * dilate + 1, stride=1, padding=dilate) > 0
    return edge


def edge_f1_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.1, dilate: int = 1) -> float:
    pred_edge = sobel_edges(pred, threshold=threshold, dilate=dilate)
    target_edge = sobel_edges(target, threshold=threshold, dilate=dilate)
    tp = (pred_edge & target_edge).float().sum()
    fp = (pred_edge & ~target_edge).float().sum()
    fn = (~pred_edge & target_edge).float().sum()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
    return float(f1.item())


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
def checkpoint_uses_adaptive_psf(state: dict[str, torch.Tensor]) -> bool:
    return any(key.startswith("forward_model.psf_predictor") for key in state.keys())


def checkpoint_uses_complementary_experts(state: dict[str, torch.Tensor]) -> bool:
    return any(key.startswith("complementary_sampler") for key in state.keys()) and any(
        key.startswith("expert_blocks") for key in state.keys()
    )


def load_stage1_model(args: argparse.Namespace, device: torch.device) -> IterativeReconstructor:
    checkpoint = torch.load(str(args.stage1_checkpoint), map_location=device, weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    adaptive_psf = args.adaptive_psf or checkpoint_uses_adaptive_psf(state)
    complementary_experts = checkpoint_uses_complementary_experts(state)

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
        use_motion_weights=args.use_motion_weights,
        motion_weight_floor=args.motion_weight_floor,
        learnable_steps=True,
        adaptive_psf=adaptive_psf,
        psf_reg_weight=args.psf_reg_weight,
        feature_width=args.feature_width,
        residual_scale=args.residual_scale,
        use_continuous_complementarity=complementary_experts,
        use_local_reliability=complementary_experts,
        use_dual_experts=complementary_experts,
    )
    model = IterativeReconstructor(init_net=init_net, config=config).to(device)
    missing, unexpected, skipped = load_compatible_state_dict(model, state)
    if missing:
        print("[warn] missing keys:", missing)
    if unexpected:
        print("[warn] unexpected keys:", unexpected)
    print("adaptive_psf:", adaptive_psf)
    print("continuous complementary experts:", complementary_experts)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Stage-1 physical multi-frame restoration.")
    parser.add_argument("--data-root", default="data/test", type=Path)
    parser.add_argument("--stage1-checkpoint", default="checkpoints/drcnet.pth", type=Path)
    parser.add_argument("--nafnet-root", default=DEFAULT_NAFNET_ROOT, type=Path)
    parser.add_argument("--nafnet-checkpoint", default=DEFAULT_NAFNET_CHECKPOINT, type=Path)
    parser.add_argument("--output-dir", default="outputs/evaluation", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iters", default=8, type=int)
    parser.add_argument("--step", default=0.05, type=float)
    parser.add_argument("--gamma", default=10.0, type=float)
    parser.add_argument("--reference-index", default=2, type=int)
    parser.add_argument("--use-motion-weights", action="store_true", default=True)
    parser.add_argument("--motion-weight-floor", default=0.2, type=float)
    parser.add_argument("--qmin", default=0.2, type=float)
    parser.add_argument("--charbonnier-eps", default=1e-3, type=float)
    parser.add_argument("--feature-width", default=24, type=int)
    parser.add_argument("--residual-scale", default=0.05, type=float)
    parser.add_argument("--adaptive-psf", action="store_true", help="Force adaptive PSF model construction. Usually auto-detected from checkpoint.")
    parser.add_argument("--psf-reg-weight", default=1e-3, type=float)
    parser.add_argument("--max-sequences", default=0, type=int, help="0 means evaluate all sequences.")
    parser.add_argument("--save-recon", action="store_true", help="Save reconstructed images. Disabled by default.")
    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS calculation.")
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"], help="LPIPS backbone.")
    parser.add_argument("--edge-threshold", default=0.1, type=float, help="Normalized Sobel edge threshold for Edge-F1.")
    parser.add_argument("--edge-dilate", default=1, type=int, help="Edge dilation radius before Edge-F1 matching.")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--compare-sequence", default="", help="Sequence name for A_t(X) vs LQ comparison. Empty uses the middle evaluated sequence.")
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = load_stage1_model(args, device)
    lpips_model = None if args.no_lpips else build_lpips_model(device, args.lpips_net)
    if args.save_visualizations and not model.config.adaptive_psf:
        save_psf_visualization(model, args.output_dir / "psf" / "global_psf_kernel.png")

    seq_dirs = paired_sequence_dirs(args.data_root)
    if args.max_sequences > 0:
        seq_dirs = seq_dirs[: args.max_sequences]
    if not seq_dirs:
        raise FileNotFoundError(f"No paired LQ/HQ sequence folders found under {args.data_root}")

    compare_seq_name = args.compare_sequence or seq_dirs[len(seq_dirs) // 2][2]
    rows = []
    motion_rows = []
    psf_rows = []
    psnr_values = []
    ssim_values = []
    lpips_values = []
    edge_f1_values = []
    for idx, (lq_dir, hq_dir, seq_name) in enumerate(seq_dirs, 1):
        lq_paths = image_paths(lq_dir)
        hq_paths = image_paths(hq_dir)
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
        if args.save_recon:
            save_image(recon, args.output_dir / "recon" / f"{seq_name}.png")

        if args.save_visualizations:
            shifts = result["motion_shifts"]
            weights = result.get("motion_weights")
            alpha = result.get("physical_alpha")
            save_motion_visualization(shifts, weights, alpha, args.output_dir / "motion" / f"{seq_name}.png")

            if "psf_params" in result:
                save_psf_visualization(model, args.output_dir / "psf" / f"{seq_name}.png", result["psf_params"])
                row = {
                    "name": seq_name,
                    "sigma_parallel": float(result["psf_sigma_parallel"].detach().cpu().flatten()[0]),
                    "sigma_perp": float(result["psf_sigma_perp"].detach().cpu().flatten()[0]),
                    "theta": float(result["psf_theta"].detach().cpu().flatten()[0]),
                }
                psf_rows.append(row)

            shifts_cpu = shifts.detach().cpu().float()
            weights_cpu = None if weights is None else weights.detach().cpu().float()
            alpha_cpu = None if alpha is None else alpha.detach().cpu().float()
            for frame_idx in range(shifts_cpu.shape[0]):
                motion_rows.append({
                    "name": seq_name,
                    "frame": frame_idx + 1,
                    "dx": float(shifts_cpu[frame_idx, 0]),
                    "dy": float(shifts_cpu[frame_idx, 1]),
                    "qt": "" if weights_cpu is None else float(weights_cpu[frame_idx]),
                    "alpha": "" if alpha_cpu is None else float(alpha_cpu[frame_idx]),
                })
            if seq_name == compare_seq_name:
                with torch.no_grad():
                    predictions = model.forward_model(
                        recon,
                        result["motion_shifts"],
                        frames=frames.unsqueeze(0),
                        psf_params=result.get("psf_params"),
                    )
                for frame_idx in range(predictions.shape[1]):
                    save_forward_lq_comparison(
                        predictions[:, frame_idx],
                        frames[frame_idx].unsqueeze(0),
                        args.output_dir / "forward_compare" / seq_name / f"frame_{frame_idx + 1}.png",
                        title_left=f"A_{frame_idx + 1}(X)",
                        title_right=f"LQ I{frame_idx + 1}",
                    )

        rows.append({"name": seq_name, "psnr": cur_psnr, "ssim": cur_ssim, "lpips": cur_lpips, "edge_f1": cur_edge_f1})
        print(f"[{idx}/{len(seq_dirs)}] {seq_name} PSNR {cur_psnr:.4f} SSIM {cur_ssim:.6f} LPIPS {cur_lpips:.6f} Edge-F1 {cur_edge_f1:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "psnr", "ssim", "lpips", "edge_f1"])
        writer.writeheader()
        writer.writerows(rows)

    if args.save_visualizations:
        motion_csv = args.output_dir / "motion_summary.csv"
        with motion_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "frame", "dx", "dy", "qt", "alpha"])
            writer.writeheader()
            writer.writerows(motion_rows)
        if psf_rows:
            psf_csv = args.output_dir / "psf_summary.csv"
            fieldnames = sorted({key for row in psf_rows for key in row.keys()}, key=lambda x: (x != "name", x))
            with psf_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(psf_rows)
            print("saved psf summary:", psf_csv)
        print("saved psf:", args.output_dir / "psf")
        print("saved motion:", args.output_dir / "motion")
        print("saved motion summary:", motion_csv)
        print("saved forward comparison:", args.output_dir / "forward_compare" / compare_seq_name)
    if args.save_recon:
        print("saved recon:", args.output_dir / "recon")
    print("saved metrics:", csv_path)
    print(f"Average PSNR: {float(np.mean(psnr_values)):.4f}")
    print(f"Average SSIM: {float(np.mean(ssim_values)):.6f}")
    print(f"Average LPIPS: {float(np.nanmean(lpips_values)):.6f}")
    print(f"Average Edge-F1: {float(np.mean(edge_f1_values)):.6f}")


if __name__ == "__main__":
    main()
