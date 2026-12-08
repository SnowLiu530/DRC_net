from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from physical_mf_pipeline import IterativeReconstructor, ReconstructionConfig
from physical_mf_pipeline.forward_model import MotionParams
from physical_mf_pipeline.nafnet_adapter import (
    DEFAULT_CHECKPOINT,
    DEFAULT_NAFNET_ROOT,
    load_checkerboard_nafnet_initializer,
)
from physical_mf_pipeline.rigid_motion import load_rigid_motion_estimator
from physical_mf_pipeline.validation_visualization import save_validation_visualizations


IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class CheckerboardSequenceDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        reference_index: int = 2,
        crop_size: int | None = 256,
        train: bool = True,
    ) -> None:
        self.root = Path(root)
        self.reference_index = reference_index
        self.crop_size = crop_size
        self.train = train
        nested_samples = [
            (p / 'LQ', p / 'HQ', p.name)
            for p in sorted(self.root.iterdir())
            if (p / 'LQ').is_dir() and (p / 'HQ').is_dir()
        ]
        split_samples = []
        lq_root = self.root / 'LQ'
        hq_root = self.root / 'HQ'
        if lq_root.is_dir() and hq_root.is_dir():
            hq_dirs = {p.name: p for p in hq_root.iterdir() if p.is_dir()}
            split_samples = [
                (lq_dir, hq_dirs[lq_dir.name], lq_dir.name)
                for lq_dir in sorted(lq_root.iterdir())
                if lq_dir.is_dir() and lq_dir.name in hq_dirs
            ]
        self.samples = nested_samples if nested_samples else split_samples
        if len(self.samples) == 0:
            raise FileNotFoundError(f'No paired LQ/HQ sequence folders found under {self.root}')

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        lq_dir, hq_dir, name = self.samples[index]
        lq_paths = self._image_paths(lq_dir)
        hq_paths = self._image_paths(hq_dir)
        if len(lq_paths) == 0 or len(hq_paths) == 0:
            raise FileNotFoundError(f'Missing LQ/HQ images in {name}')

        frame_list = [self._read_image(path) for path in lq_paths]
        if len(frame_list) != 5:
            raise ValueError(f'{name} must contain exactly five LQ frames, found {len(frame_list)}')
        gt_index = min(self.reference_index, len(hq_paths) - 1)
        gt = self._read_image(hq_paths[gt_index])
        frame_list, gt = self._match_common_size(frame_list, gt)
        frames = torch.stack(frame_list, dim=0)
        frames, gt, valid_mask = self._crop_pair(frames, gt)
        return {'frames': frames, 'gt': gt, 'valid_mask': valid_mask, 'name': name}

    @staticmethod
    def _image_paths(folder: Path) -> list[Path]:
        return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS])

    @staticmethod
    def _read_image(path: Path) -> torch.Tensor:
        image = Image.open(path).convert('RGB')
        array = np.asarray(image).astype(np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    @staticmethod
    def _center_crop_tensor(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
        _, h, w = image.shape
        top = max((h - height) // 2, 0)
        left = max((w - width) // 2, 0)
        return image[:, top:top + height, left:left + width]

    def _match_common_size(
        self,
        frames: list[torch.Tensor],
        gt: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        heights = [frame.shape[-2] for frame in frames] + [gt.shape[-2]]
        widths = [frame.shape[-1] for frame in frames] + [gt.shape[-1]]
        height = min(heights)
        width = min(widths)
        frames = [self._center_crop_tensor(frame, height, width) for frame in frames]
        gt = self._center_crop_tensor(gt, height, width)
        return frames, gt

    @staticmethod
    def _border_median(images: torch.Tensor) -> torch.Tensor:
        """Per-image/channel background estimate from the outermost pixels."""
        top = images[..., 0, :]
        bottom = images[..., -1, :]
        left = images[..., :, 0]
        right = images[..., :, -1]
        border = torch.cat([top, bottom, left, right], dim=-1)
        return border.median(dim=-1).values

    def _crop_pair(
        self, frames: torch.Tensor, gt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = gt.new_ones((1, gt.shape[-2], gt.shape[-1]))
        if self.crop_size is None or self.crop_size <= 0:
            return frames, gt, valid_mask
        _, _, h, w = frames.shape
        target = self.crop_size
        pad_h = max(target - h, 0)
        pad_w = max(target - w, 0)
        if pad_h > 0 or pad_w > 0:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            # Do not use reflection here: these crops are smaller than 256 and
            # reflection duplicates the aircraft into a tiled-looking GT.
            # Fill only the batching canvas with an estimated border background.
            new_h, new_w = h + pad_h, w + pad_w
            frame_fill = self._border_median(frames)
            padded_frames = frame_fill[:, :, None, None].expand(-1, -1, new_h, new_w).clone()
            padded_frames[:, :, pad_top:pad_top + h, pad_left:pad_left + w] = frames
            gt_fill = self._border_median(gt.unsqueeze(0))[0]
            padded_gt = gt_fill[:, None, None].expand(-1, new_h, new_w).clone()
            padded_gt[:, pad_top:pad_top + h, pad_left:pad_left + w] = gt
            padded_mask = gt.new_zeros((1, new_h, new_w))
            padded_mask[:, pad_top:pad_top + h, pad_left:pad_left + w] = 1.0
            frames, gt, valid_mask = padded_frames, padded_gt, padded_mask
            h, w = frames.shape[-2:]
        size = target
        if self.train:
            top = random.randint(0, h - size) if h > size else 0
            left = random.randint(0, w - size) if w > size else 0
        else:
            top = max((h - size) // 2, 0)
            left = max((w - size) // 2, 0)
        frames = frames[:, :, top:top + size, left:left + size]
        gt = gt[:, top:top + size, left:left + size]
        valid_mask = valid_mask[:, top:top + size, left:left + size]
        return frames, gt, valid_mask


def compute_physical_loss(model: IterativeReconstructor, result: dict[str, torch.Tensor], frames: torch.Tensor) -> torch.Tensor:
    motion = MotionParams(
        shifts=result['motion_shifts'],
        reliability=None,
        angles=result.get('motion_angles'),
        scales=result.get('motion_scales'),
    )
    predictions = model.forward_model(result['reconstruction'], motion, frames=frames, psf_params=result.get('psf_params'))
    residual = torch.sqrt((predictions - frames).square() + model.config.charbonnier_eps ** 2).mean(dim=(-3, -2, -1))
    alpha = result['physical_alpha'].detach()
    return (alpha * residual).sum(dim=1).mean()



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
def psnr_from_l1_safe(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1)).item()
    return -10.0 * math.log10(max(mse, 1e-12))


def masked_mean(value: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return value.mean()
    expanded = mask.expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


def psnr_per_sample(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    squared = (pred.clamp(0, 1) - target.clamp(0, 1)).square()
    if mask is None:
        mse = squared.mean(dim=(1, 2, 3))
    else:
        expanded = mask.expand_as(squared)
        mse = (squared * expanded).sum(dim=(1, 2, 3)) / expanded.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def image_gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
    kernel_x = image.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 8.0
    kernel_y = kernel_x.transpose(-1, -2)
    return F.conv2d(gray, kernel_x, padding=1), F.conv2d(gray, kernel_y, padding=1)


def edge_reconstruction_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    pred_x, pred_y = image_gradients(pred)
    target_x, target_y = image_gradients(target)
    return masked_mean((pred_x - target_x).abs(), mask) + masked_mean((pred_y - target_y).abs(), mask)


def unfolding_auxiliary_losses(
    result: dict[str, torch.Tensor],
    target: torch.Tensor,
    monotonic_margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Supervise every round and discourage a later round from increasing MSE."""
    history = result['reconstruction_history']
    round_losses = [F.l1_loss(history[idx], target) for idx in range(1, history.shape[0])]
    round_loss = torch.stack(round_losses).mean() if round_losses else target.sum() * 0.0
    monotonic_terms = []
    previous_mse = ((history[0] - target) ** 2).mean(dim=(1, 2, 3)).detach()
    for idx in range(1, history.shape[0]):
        current_mse = ((history[idx] - target) ** 2).mean(dim=(1, 2, 3))
        relative_increase = (current_mse - previous_mse) / previous_mse.clamp_min(1e-8)
        monotonic_terms.append(F.relu(relative_increase + monotonic_margin).mean())
        previous_mse = current_mse.detach()
    monotonic_loss = torch.stack(monotonic_terms).mean() if monotonic_terms else target.sum() * 0.0
    offset_loss = result['continuous_offsets'].abs().mean()
    kernel = result['continuous_kernel_weights'].clamp_min(1e-8)
    # Minimizing negative entropy rewards use of multiple fixed anchors.
    kernel_entropy_loss = (kernel * kernel.log()).sum(dim=2).mean()
    return round_loss, monotonic_loss, offset_loss, kernel_entropy_loss


def fusion_supervision_losses(
    result: dict[str, torch.Tensor],
    target: torch.Tensor,
    temperature: float,
    patch_size: int,
    teacher_edge_weight: float,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if 'aligned_candidate_reconstructions' not in result:
        zero = target.sum() * 0.0
        return zero, zero
    candidates = result['aligned_candidate_reconstructions']
    b, t, c, h, w = candidates.shape
    target_frames = target[:, None].expand(-1, t, -1, -1, -1)
    intensity_error = (candidates - target_frames).abs().mean(dim=2, keepdim=True)
    flat_candidates = candidates.reshape(b * t, c, h, w)
    flat_target = target_frames.reshape(b * t, c, h, w)
    candidate_x, candidate_y = image_gradients(flat_candidates)
    target_x, target_y = image_gradients(flat_target)
    edge_error = (candidate_x - target_x).abs() + (candidate_y - target_y).abs()
    edge_error = edge_error.view(b, t, 1, h, w)
    local_error = intensity_error + teacher_edge_weight * edge_error
    kernel = max(int(patch_size), 1)
    if kernel > 1:
        local_error = F.avg_pool3d(
            local_error,
            kernel_size=(1, kernel, kernel),
            stride=1,
            padding=(0, kernel // 2, kernel // 2),
        )
    teacher = torch.softmax(-local_error / max(temperature, 1e-6), dim=1).detach()
    predicted = result['fusion_weights'].clamp_min(1e-8)
    teacher_cross_entropy = -(teacher * predicted.log()).sum(dim=1)
    teacher_loss = masked_mean(teacher_cross_entropy, valid_mask)

    safe_base = result.get('fusion_reconstruction', result['fixed_fusion_reconstruction']).detach()
    predicted_error = (result['reconstruction'] - target).square()
    base_error = (safe_base - target).square()
    if valid_mask is None:
        predicted_mse = predicted_error.mean(dim=(1, 2, 3))
        fixed_mse = base_error.mean(dim=(1, 2, 3)).clamp_min(1e-8)
    else:
        expanded = valid_mask.expand_as(predicted_error)
        denom = expanded.sum(dim=(1, 2, 3)).clamp_min(1.0)
        predicted_mse = (predicted_error * expanded).sum(dim=(1, 2, 3)) / denom
        fixed_mse = ((base_error * expanded).sum(dim=(1, 2, 3)) / denom).clamp_min(1e-8)
    safety_loss = F.relu((predicted_mse - fixed_mse) / fixed_mse).mean()
    return teacher_loss, safety_loss


def slice_result_batch(result: dict, sample_idx: int, batch_size: int) -> dict:
    history_keys = {
        'loss_history', 'alpha_history', 'residual_history', 'reconstruction_history',
        'local_weight_history', 'expert_proposal_history',
    }
    sliced = {}
    for key, value in result.items():
        if isinstance(value, dict):
            sliced[key] = slice_result_batch(value, sample_idx, batch_size)
        elif not torch.is_tensor(value) or value.dim() == 0:
            sliced[key] = value
        elif key in history_keys and value.dim() > 1 and value.shape[1] == batch_size:
            sliced[key] = value[:, sample_idx:sample_idx + 1]
        elif value.shape[0] == batch_size:
            sliced[key] = value[sample_idx:sample_idx + 1]
        else:
            sliced[key] = value
    return sliced


def save_checkpoint(
    path: Path,
    model: IterativeReconstructor,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None,
    step: int,
    extra_state: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'step': step,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': model.config,
    }
    if scheduler is not None:
        payload['scheduler'] = scheduler.state_dict()
    if extra_state is not None:
        payload.update(extra_state)
    torch.save(payload, path)


def validate(
    model: IterativeReconstructor,
    loader: DataLoader,
    device: torch.device,
    rec_weight: float,
    phys_weight: float,
    init_consistency_weight: float,
    edge_weight: float,
    round_weight: float,
    monotonic_weight: float,
    monotonic_margin: float,
    offset_weight: float,
    kernel_entropy_weight: float,
    fusion_teacher_weight: float,
    fusion_safety_weight: float,
    fusion_teacher_temperature: float,
    fusion_teacher_patch: int,
    fusion_teacher_edge_weight: float,
    edge_residual_weight: float,
    max_batches: int,
    visualization_root: Path | None = None,
    visualization_epoch: int = 0,
    visualization_count: int = 0,
    visualization_dpi: int = 240,
) -> dict[str, object]:
    model.eval()
    losses = []
    psnrs = []
    edge_losses = []
    fixed_psnrs = []
    fusion_base_psnrs = []
    history_psnrs: list[list[float]] = []
    visualized_sources: set[str] = set()
    visualized_count = 0
    with torch.enable_grad():
        for idx, batch in enumerate(loader):
            if max_batches > 0 and idx >= max_batches:
                break
            frames = batch['frames'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)
            valid_mask = batch['valid_mask'].to(device, non_blocking=True)
            result = model(frames)
            rec_loss = masked_l1_loss(result['reconstruction'], gt, valid_mask)
            phys_loss = compute_physical_loss(model, result, frames) if phys_weight > 0 else gt.sum() * 0.0
            psf_reg = model.forward_model.psf_regularization(result.get('psf_params')) if model.config.psf_reg_weight > 0 else gt.sum() * 0.0
            init_loss = masked_l1_loss(result['reconstruction'], result['initial_reconstruction'].detach(), valid_mask)
            edge_loss = edge_reconstruction_loss(result['reconstruction'], gt, valid_mask)
            round_loss, monotonic_loss, offset_loss, kernel_entropy_loss = unfolding_auxiliary_losses(
                result, gt, monotonic_margin
            )
            fusion_teacher_loss, fusion_safety_loss = fusion_supervision_losses(
                result, gt, fusion_teacher_temperature, fusion_teacher_patch, fusion_teacher_edge_weight, valid_mask
            )
            edge_residual_loss = masked_mean(
                result.get('applied_edge_refinement', gt.new_zeros(gt.shape)).abs(), valid_mask
            )
            loss = (
                rec_weight * rec_loss
                + phys_weight * phys_loss
                + init_consistency_weight * init_loss
                + edge_weight * edge_loss
                + round_weight * round_loss
                + monotonic_weight * monotonic_loss
                + offset_weight * offset_loss
                + kernel_entropy_weight * kernel_entropy_loss
                + fusion_teacher_weight * fusion_teacher_loss
                + fusion_safety_weight * fusion_safety_loss
                + edge_residual_weight * edge_residual_loss
                + model.config.psf_reg_weight * psf_reg
            )
            losses.append(loss.item())
            psnrs.extend(psnr_per_sample(result['reconstruction'].detach(), gt, valid_mask).cpu().tolist())
            if 'fixed_fusion_reconstruction' in result:
                fixed_psnrs.extend(
                    psnr_per_sample(result['fixed_fusion_reconstruction'].detach(), gt, valid_mask).cpu().tolist()
                )
            if 'fusion_reconstruction' in result:
                fusion_base_psnrs.extend(
                    psnr_per_sample(result['fusion_reconstruction'].detach(), gt, valid_mask).cpu().tolist()
                )
            edge_losses.append(edge_loss.item())
            history = result['reconstruction_history'].detach()
            history_psnrs.append(
                torch.stack(
                    [psnr_per_sample(history[k], gt, valid_mask) for k in range(history.shape[0])], dim=1
                ).cpu().numpy()
            )
            if visualization_root is not None and visualized_count < visualization_count:
                names = list(batch['name'])
                for sample_idx, sample_name in enumerate(names):
                    source_name = re.sub(r'__(?:orig|hflip|vflip|rot180)$', '', str(sample_name))
                    if source_name in visualized_sources:
                        continue
                    save_validation_visualizations(
                        frames=frames[sample_idx:sample_idx + 1],
                        gt=gt[sample_idx:sample_idx + 1],
                        valid_mask=valid_mask[sample_idx:sample_idx + 1],
                        result=slice_result_batch(result, sample_idx, frames.shape[0]),
                        names=[str(sample_name)],
                        output_root=visualization_root,
                        epoch=visualization_epoch,
                        max_samples=1,
                        dpi=visualization_dpi,
                    )
                    visualized_sources.add(source_name)
                    visualized_count += 1
                    if visualized_count >= visualization_count:
                        break
    model.train()
    mean_history_psnr = np.concatenate(history_psnrs, axis=0).mean(axis=0).tolist()
    return {
        'loss': float(np.mean(losses)),
        'psnr': float(np.mean(psnrs)),
        'edge_loss': float(np.mean(edge_losses)),
        'history_psnr': [float(value) for value in mean_history_psnr],
        'fixed_fusion_psnr': float(np.mean(fixed_psnrs)) if fixed_psnrs else None,
        'fusion_base_psnr': float(np.mean(fusion_base_psnrs)) if fusion_base_psnrs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Train the physics-guided multi-frame pipeline with frozen NAFNet.')
    parser.add_argument('--train-root', default='data/train', type=Path)
    parser.add_argument('--val-root', default='data/val', type=Path)
    parser.add_argument('--output-dir', default='outputs/train', type=Path)
    parser.add_argument('--nafnet-root', default=DEFAULT_NAFNET_ROOT, type=Path)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--batch-size', default=1, type=int)
    parser.add_argument('--val-batch-size', default=1, type=int)
    parser.add_argument('--crop-size', default=256, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight-decay', default=0.0, type=float)
    parser.add_argument('--iters', default=2, type=int)
    parser.add_argument('--step', default=0.05, type=float)
    parser.add_argument('--gamma', default=10.0, type=float)
    parser.add_argument('--reference-index', default=2, type=int)
    parser.add_argument('--rec-weight', default=1.0, type=float)
    parser.add_argument('--phys-weight', default=0.1, type=float)
    parser.add_argument('--init-consistency-weight', default=0.0, type=float, help='Keep the final reconstruction close to the NAFNet initialization.')
    parser.add_argument('--edge-weight', default=0.2, type=float, help='Sobel-gradient reconstruction loss weight.')
    parser.add_argument('--round-weight', default=0.3, type=float, help='Weight for supervision of every unfolding round.')
    parser.add_argument('--monotonic-weight', default=0.5, type=float, help='Penalize later rounds that increase reconstruction MSE.')
    parser.add_argument('--monotonic-margin', default=0.0, type=float)
    parser.add_argument('--offset-weight', default=0.01, type=float, help='Regularize residual sub-pixel offsets.')
    parser.add_argument('--kernel-entropy-weight', default=1e-3, type=float, help='Prevent fixed-anchor sampling collapse.')
    parser.add_argument('--use-reconstruction-domain-fusion', action='store_true')
    parser.add_argument('--fusion-neighbor-prior', default=0.5, type=float)
    parser.add_argument('--fusion-teacher-weight', default=0.0, type=float)
    parser.add_argument('--fusion-safety-weight', default=0.0, type=float)
    parser.add_argument('--fusion-teacher-temperature', default=0.01, type=float)
    parser.add_argument('--fusion-teacher-patch', default=7, type=int)
    parser.add_argument('--fusion-teacher-edge-weight', default=0.2, type=float)
    parser.add_argument('--use-edge-refinement-expert', action='store_true')
    parser.add_argument('--edge-refinement-width', default=16, type=int)
    parser.add_argument('--edge-refinement-scale', default=0.05, type=float)
    parser.add_argument('--train-fusion-with-edge-expert', action='store_true')
    parser.add_argument('--edge-residual-weight', default=0.0, type=float)
    parser.add_argument('--validate-before-training', action='store_true')
    parser.add_argument('--use-motion-weights', action='store_true', default=True)
    parser.add_argument('--motion-weight-floor', default=0.2, type=float)
    parser.add_argument('--rigid-motion-checkpoint', default=None, type=Path,
                        help='Checkpoint from train_rigid_motion; enables mask-free global similarity motion.')
    parser.add_argument('--train-rigid-motion-with-reconstruction', action='store_true',
                        help='Fine-tune rigid motion jointly; it is frozen by default.')
    parser.add_argument('--qmin', default=0.2, type=float)
    parser.add_argument('--charbonnier-eps', default=1e-3, type=float)
    parser.add_argument('--feature-width', default=24, type=int)
    parser.add_argument('--residual-scale', default=0.02, type=float)
    parser.add_argument('--continuous-offset-radius', default=0.25, type=float)
    parser.add_argument('--continuous-kernel-floor', default=0.10, type=float)
    parser.add_argument('--iteration-decay', default=0.5, type=float)
    parser.add_argument('--local-reliability-temperature', default=1.0, type=float)
    parser.add_argument('--disable-continuous-complementarity', action='store_true')
    parser.add_argument('--disable-local-reliability', action='store_true')
    parser.add_argument('--disable-dual-experts', action='store_true')
    parser.add_argument('--disable-physical-gradient-step', action='store_true')
    parser.add_argument('--create-graph-update', action='store_true')
    parser.add_argument('--fixed-steps', action='store_true', help='Use fixed eta_k instead of learnable step sizes.')
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--log-freq', default=50, type=int)
    parser.add_argument('--val-freq', default=0, type=int, help='Validate every N steps. 0 means once per epoch.')
    parser.add_argument('--val-every-epochs', default=0, type=int, help='Validate every N completed epochs; overrides --val-freq when positive.')
    parser.add_argument('--save-freq', default=1000, type=int)
    parser.add_argument('--max-steps', default=0, type=int, help='Stop training after this many optimization steps. 0 disables the limit.')
    parser.add_argument('--val-batches', default=0, type=int, help='Maximum validation batches. 0 uses the full validation split.')
    parser.add_argument('--early-stop-patience', default=0, type=int, help='Stop after this many validations without PSNR improvement. 0 disables early stopping.')
    parser.add_argument('--early-stop-min-delta', default=1e-4, type=float, help='Minimum validation PSNR gain required to reset early stopping.')
    parser.add_argument('--early-stop-lr-grace-validations', default=1, type=int, help='After an LR drop, train this many complete validation intervals before stopping.')
    parser.add_argument('--reset-validation-state', action='store_true', help='Reset best metric and early-stop counters when loading model weights.')
    parser.add_argument('--save-val-visuals', action='store_true')
    parser.add_argument('--val-visual-count', default=3, type=int)
    parser.add_argument('--val-visual-dpi', default=240, type=int)
    parser.add_argument('--lr-plateau-patience', default=4, type=int)
    parser.add_argument('--lr-plateau-factor', default=0.5, type=float)
    parser.add_argument('--min-lr', default=1e-6, type=float)
    parser.add_argument('--seed', default=123, type=int)
    parser.add_argument('--finetune-nafnet', action='store_true')
    parser.add_argument('--resume-stage1', default=None, type=Path, help='Resume/fine-tune from a trained Stage-1 checkpoint.')
    parser.add_argument('--resume-optimizer', action='store_true', help='Also restore optimizer state from --resume-stage1 when available.')
    parser.add_argument('--restart-training-state', action='store_true', help='Load model weights but restart epoch/step/validation state from zero.')
    parser.add_argument('--adaptive-psf', action='store_true', default=True, help='Predict sequence-specific effective PSF parameters sigma_parallel/sigma_perp/theta.')
    parser.add_argument('--disable-adaptive-psf', action='store_true')
    parser.add_argument('--psf-reg-weight', default=1e-3, type=float, help='Regularize adaptive effective PSF scale and anisotropy.')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    train_set = CheckerboardSequenceDataset(args.train_root, args.reference_index, args.crop_size, train=True)
    val_set = CheckerboardSequenceDataset(args.val_root, args.reference_index, args.crop_size, train=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=max(args.num_workers // 2, 0),
        pin_memory=(device.type == 'cuda'),
        worker_init_fn=seed_worker,
        persistent_workers=max(args.num_workers // 2, 0) > 0,
    )

    init_net = load_checkerboard_nafnet_initializer(
        checkpoint=args.checkpoint,
        nafnet_root=args.nafnet_root,
        device=device,
        freeze=not args.finetune_nafnet,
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
        learnable_steps=not args.fixed_steps,
        adaptive_psf=args.adaptive_psf and not args.disable_adaptive_psf,
        psf_reg_weight=args.psf_reg_weight,
        feature_width=args.feature_width,
        residual_scale=args.residual_scale,
        create_graph_update=args.create_graph_update,
        continuous_offset_radius=args.continuous_offset_radius,
        continuous_kernel_floor=args.continuous_kernel_floor,
        iteration_decay=args.iteration_decay,
        local_reliability_temperature=args.local_reliability_temperature,
        use_continuous_complementarity=not args.disable_continuous_complementarity,
        use_local_reliability=not args.disable_local_reliability,
        use_dual_experts=not args.disable_dual_experts,
        use_physical_gradient_step=not args.disable_physical_gradient_step,
        use_reconstruction_domain_fusion=args.use_reconstruction_domain_fusion,
        fusion_neighbor_prior=args.fusion_neighbor_prior,
        use_edge_refinement_expert=args.use_edge_refinement_expert,
        edge_refinement_width=args.edge_refinement_width,
        edge_refinement_scale=args.edge_refinement_scale,
        freeze_fusion_for_edge_refinement=not args.train_fusion_with_edge_expert,
    )
    motion_estimator = None
    if args.rigid_motion_checkpoint is not None:
        motion_estimator = load_rigid_motion_estimator(
            args.rigid_motion_checkpoint,
            device=device,
            reference_index=args.reference_index,
            freeze=not args.train_rigid_motion_with_reconstruction,
        )
        print(
            f'loaded global rigid-motion estimator: {args.rigid_motion_checkpoint} '
            f'(frozen={not args.train_rigid_motion_with_reconstruction})'
        )
    model = IterativeReconstructor(init_net=init_net, motion_estimator=motion_estimator, config=config).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=args.lr_plateau_factor,
        patience=args.lr_plateau_patience,
        min_lr=args.min_lr,
    )
    if args.val_every_epochs > 0:
        val_frequency = args.val_every_epochs * len(train_loader)
    else:
        val_frequency = args.val_freq if args.val_freq > 0 else len(train_loader)

    global_step = 0
    best_val_psnr = -float('inf')
    best_val_loss = float('inf')
    best_step = 0
    early_stop_best_psnr = -float('inf')
    bad_val_count = 0
    lr_grace_remaining = 0
    start_epoch = 0
    stop_training = False
    if args.resume_stage1 is not None:
        resume_path = Path(args.resume_stage1)
        checkpoint_data = torch.load(str(resume_path), map_location=device, weights_only=False)
        state = checkpoint_data['model'] if isinstance(checkpoint_data, dict) and 'model' in checkpoint_data else checkpoint_data
        missing, unexpected, skipped = load_compatible_state_dict(model, state)
        if args.resume_optimizer and isinstance(checkpoint_data, dict) and 'optimizer' in checkpoint_data:
            try:
                optimizer.load_state_dict(checkpoint_data['optimizer'])
            except ValueError as exc:
                print(f'[warn] optimizer state not restored: {exc}')
        if args.resume_optimizer and isinstance(checkpoint_data, dict) and 'scheduler' in checkpoint_data:
            scheduler.load_state_dict(checkpoint_data['scheduler'])
        if not args.restart_training_state and isinstance(checkpoint_data, dict) and 'step' in checkpoint_data:
            global_step = int(checkpoint_data['step'])
        if isinstance(checkpoint_data, dict) and not args.restart_training_state:
            start_epoch = int(checkpoint_data.get('epoch', global_step // max(len(train_loader), 1)))
            if not args.reset_validation_state:
                best_val_psnr = float(checkpoint_data.get('best_val_psnr', best_val_psnr))
                best_val_loss = float(checkpoint_data.get('best_val_loss', best_val_loss))
                best_step = int(checkpoint_data.get('best_step', best_step))
                early_stop_best_psnr = float(checkpoint_data.get('early_stop_best_psnr', best_val_psnr))
                bad_val_count = int(checkpoint_data.get('bad_val_count', bad_val_count))
                lr_grace_remaining = int(checkpoint_data.get('lr_grace_remaining', lr_grace_remaining))
        print(f'resumed stage1 checkpoint: {resume_path}')
        if missing:
            print('[warn] missing keys:', missing)
        if unexpected:
            print('[warn] unexpected keys:', unexpected)
        if skipped:
            print('[warn] skipped shape-mismatched keys:', skipped)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'run_config.json').open('w', encoding='utf-8') as handle:
        json.dump(
            {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            handle,
            indent=2,
        )
    metrics_path = args.output_dir / 'validation_metrics.jsonl'
    model.train()
    print(f'train sequences: {len(train_set)}, val sequences: {len(val_set)}')
    print(f'device: {device}, trainable parameters: {sum(p.numel() for p in trainable)}')
    print('NAFNet frozen:', not args.finetune_nafnet)
    print(
        f'validation: every {args.val_every_epochs} epochs ({val_frequency} steps), '
        f'{"full split" if args.val_batches <= 0 else str(args.val_batches) + " batches"}'
    ) if args.val_every_epochs > 0 else print(
        f'validation: every {val_frequency} steps, '
        f'{"full split" if args.val_batches <= 0 else str(args.val_batches) + " batches"}'
    )
    if args.early_stop_patience > 0:
        print(f'early stopping enabled: patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}')

    if args.validate_before_training and start_epoch == 0:
        baseline_metrics = validate(
            model,
            val_loader,
            device,
            args.rec_weight,
            args.phys_weight,
            args.init_consistency_weight,
            args.edge_weight,
            args.round_weight,
            args.monotonic_weight,
            args.monotonic_margin,
            args.offset_weight,
            args.kernel_entropy_weight,
            args.fusion_teacher_weight,
            args.fusion_safety_weight,
            args.fusion_teacher_temperature,
            args.fusion_teacher_patch,
            args.fusion_teacher_edge_weight,
            args.edge_residual_weight,
            args.val_batches,
            args.output_dir / 'validation_visuals' if args.save_val_visuals else None,
            0,
            args.val_visual_count,
            args.val_visual_dpi,
        )
        best_val_psnr = float(baseline_metrics['psnr'])
        best_val_loss = float(baseline_metrics['loss'])
        best_step = 0
        early_stop_best_psnr = best_val_psnr
        baseline_state = {
            'best_val_psnr': best_val_psnr,
            'best_val_loss': best_val_loss,
            'best_step': best_step,
            'bad_val_count': 0,
            'early_stop_best_psnr': early_stop_best_psnr,
            'epoch': 0,
            'fixed_fusion_psnr': baseline_metrics['fixed_fusion_psnr'],
            'fusion_base_psnr': baseline_metrics['fusion_base_psnr'],
        }
        save_checkpoint(args.output_dir / 'fixed_fusion_baseline.pth', model, optimizer, scheduler, 0, baseline_state)
        save_checkpoint(args.output_dir / 'physical_mf_best.pth', model, optimizer, scheduler, 0, baseline_state)
        with metrics_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({
                'step': 0,
                'epoch': 0,
                'val_loss': baseline_metrics['loss'],
                'val_psnr': baseline_metrics['psnr'],
                'val_edge_loss': baseline_metrics['edge_loss'],
                'history_psnr': baseline_metrics['history_psnr'],
                'fixed_fusion_psnr': baseline_metrics['fixed_fusion_psnr'],
                'fusion_base_psnr': baseline_metrics['fusion_base_psnr'],
                'best_val_psnr': best_val_psnr,
                'best_step': 0,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'baseline': True,
            }) + '\n')
        print(
            f'[baseline-val] loss {baseline_metrics["loss"]:.6f} psnr {best_val_psnr:.6f} '
            f'history_psnr {[round(x, 6) for x in baseline_metrics["history_psnr"]]} '
            f'fixed_fusion_psnr {baseline_metrics["fixed_fusion_psnr"]} '
            f'fusion_base_psnr {baseline_metrics["fusion_base_psnr"]}'
        )

    print(f'epoch range: {start_epoch + 1}..{args.epochs}')
    for epoch in range(start_epoch + 1, args.epochs + 1):
        for batch in train_loader:
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break
            global_step += 1
            frames = batch['frames'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)
            valid_mask = batch['valid_mask'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            result = model(frames)
            rec_loss = masked_l1_loss(result['reconstruction'], gt, valid_mask)
            phys_loss = compute_physical_loss(model, result, frames) if args.phys_weight > 0 else gt.sum() * 0.0
            psf_reg = model.forward_model.psf_regularization(result.get('psf_params')) if args.psf_reg_weight > 0 else gt.sum() * 0.0
            init_loss = masked_l1_loss(result['reconstruction'], result['initial_reconstruction'].detach(), valid_mask)
            edge_loss = edge_reconstruction_loss(result['reconstruction'], gt, valid_mask)
            round_loss, monotonic_loss, offset_loss, kernel_entropy_loss = unfolding_auxiliary_losses(
                result, gt, args.monotonic_margin
            )
            fusion_teacher_loss, fusion_safety_loss = fusion_supervision_losses(
                result,
                gt,
                args.fusion_teacher_temperature,
                args.fusion_teacher_patch,
                args.fusion_teacher_edge_weight,
                valid_mask,
            )
            edge_residual_loss = masked_mean(
                result.get('applied_edge_refinement', gt.new_zeros(gt.shape)).abs(), valid_mask
            )
            loss = (
                args.rec_weight * rec_loss
                + args.phys_weight * phys_loss
                + args.init_consistency_weight * init_loss
                + args.edge_weight * edge_loss
                + args.round_weight * round_loss
                + args.monotonic_weight * monotonic_loss
                + args.offset_weight * offset_loss
                + args.kernel_entropy_weight * kernel_entropy_loss
                + args.fusion_teacher_weight * fusion_teacher_loss
                + args.fusion_safety_weight * fusion_safety_loss
                + args.edge_residual_weight * edge_residual_loss
                + args.psf_reg_weight * psf_reg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

            if global_step % args.log_freq == 0:
                steps = result['step_sizes'].detach().cpu().tolist()
                alpha = result['physical_alpha'].detach().mean(dim=0).cpu().tolist()
                q = result['motion_weights'].detach().mean(dim=0).cpu().tolist()
                local = result['local_weight_history'][-1].detach().mean(dim=(0, 2, 3, 4)).cpu().tolist()
                kernel = result['continuous_kernel_weights'].detach().mean(dim=(0, 1, 3, 4)).cpu().tolist()
                psf_text = ''
                if 'psf_sigma_parallel' in result:
                    sp = result['psf_sigma_parallel'].detach().mean().item()
                    st = result['psf_sigma_perp'].detach().mean().item()
                    theta = result['psf_theta'].detach().mean().item()
                    psf_text = f' sigma_parallel {sp:.4f} sigma_perp {st:.4f} theta {theta:.4f}'
                print(
                    f'epoch {epoch:03d} step {global_step:06d} '
                    f'loss {loss.item():.6f} rec {rec_loss.item():.6f} phys {phys_loss.item():.6f} init {init_loss.item():.6f} psf_reg {psf_reg.item():.6f} '
                    f'edge {edge_loss.item():.6f} round {round_loss.item():.6f} mono {monotonic_loss.item():.6f} '
                    f'offset {offset_loss.item():.6f} teacher {fusion_teacher_loss.item():.6f} '
                    f'safety {fusion_safety_loss.item():.6f} edge_res {edge_residual_loss.item():.6f} '
                    f'lr {optimizer.param_groups[0]["lr"]:.2e} '
                    f"psnr {psnr_per_sample(result['reconstruction'].detach(), gt, valid_mask).mean().item():.2f} "
                    f'steps {[round(x, 5) for x in steps]} '
                    f'alpha {[round(x, 4) for x in alpha]} '
                    f'local {[round(x, 4) for x in local]} '
                    f'kernel {[round(x, 4) for x in kernel]} '
                    f'qt {[round(x, 4) for x in q]}'
                    f'{psf_text}'
                )

            if global_step % val_frequency == 0:
                val_metrics = validate(
                    model,
                    val_loader,
                    device,
                    args.rec_weight,
                    args.phys_weight,
                    args.init_consistency_weight,
                    args.edge_weight,
                    args.round_weight,
                    args.monotonic_weight,
                    args.monotonic_margin,
                    args.offset_weight,
                    args.kernel_entropy_weight,
                    args.fusion_teacher_weight,
                    args.fusion_safety_weight,
                    args.fusion_teacher_temperature,
                    args.fusion_teacher_patch,
                    args.fusion_teacher_edge_weight,
                    args.edge_residual_weight,
                    args.val_batches,
                    args.output_dir / 'validation_visuals' if args.save_val_visuals else None,
                    epoch,
                    args.val_visual_count,
                    args.val_visual_dpi,
                )
                val_loss = float(val_metrics['loss'])
                val_psnr = float(val_metrics['psnr'])
                val_edge = float(val_metrics['edge_loss'])
                history_psnr = list(val_metrics['history_psnr'])
                fixed_fusion_psnr = val_metrics['fixed_fusion_psnr']
                fusion_base_psnr = val_metrics['fusion_base_psnr']
                previous_lr = optimizer.param_groups[0]['lr']
                scheduler.step(val_psnr)
                current_lr = optimizer.param_groups[0]['lr']
                lr_dropped = current_lr < previous_lr - 1e-15
                if lr_dropped:
                    lr_grace_remaining = max(lr_grace_remaining, args.early_stop_lr_grace_validations)
                early_stop_improved = val_psnr > early_stop_best_psnr + args.early_stop_min_delta
                if early_stop_improved:
                    early_stop_best_psnr = val_psnr
                    bad_val_count = 0
                else:
                    bad_val_count += 1
                checkpoint_improved = val_psnr > best_val_psnr
                if checkpoint_improved:
                    best_val_psnr = val_psnr
                    best_val_loss = val_loss
                    best_step = global_step
                    save_checkpoint(
                        args.output_dir / 'physical_mf_best.pth',
                        model,
                        optimizer,
                        scheduler,
                        global_step,
                        {
                            'best_val_psnr': best_val_psnr,
                            'best_val_loss': best_val_loss,
                            'best_step': best_step,
                            'bad_val_count': bad_val_count,
                            'early_stop_best_psnr': early_stop_best_psnr,
                            'epoch': epoch,
                            'lr_grace_remaining': lr_grace_remaining,
                        },
                    )
                    best_text = ' improved -> saved physical_mf_best.pth'
                else:
                    best_text = ''
                if args.early_stop_patience > 0:
                    best_text += f' early_stop_count {bad_val_count}/{args.early_stop_patience}'
                print(
                    f'[val] step {global_step:06d} loss {val_loss:.6f} psnr {val_psnr:.2f} edge {val_edge:.6f} '
                    f'history_psnr {[round(x, 4) for x in history_psnr]} '
                    f'fixed_fusion_psnr {fixed_fusion_psnr if fixed_fusion_psnr is not None else "n/a"} '
                    f'fusion_base_psnr {fusion_base_psnr if fusion_base_psnr is not None else "n/a"} '
                    f'best_psnr {best_val_psnr:.2f} best_step {best_step}{best_text}'
                )
                with metrics_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({
                        'step': global_step,
                        'epoch': epoch,
                        'val_loss': val_loss,
                        'val_psnr': val_psnr,
                        'val_edge_loss': val_edge,
                        'best_val_psnr': best_val_psnr,
                        'best_step': best_step,
                        'early_stop_best_psnr': early_stop_best_psnr,
                        'bad_validation_count': bad_val_count,
                        'learning_rate': optimizer.param_groups[0]['lr'],
                        'history_psnr': history_psnr,
                        'fixed_fusion_psnr': fixed_fusion_psnr,
                        'fusion_base_psnr': fusion_base_psnr,
                        'lr_dropped': lr_dropped,
                        'lr_grace_remaining': lr_grace_remaining,
                    }) + '\n')
                may_early_stop = lr_grace_remaining <= 0
                if not lr_dropped and lr_grace_remaining > 0:
                    lr_grace_remaining -= 1
                    may_early_stop = lr_grace_remaining <= 0
                if args.early_stop_patience > 0 and bad_val_count >= args.early_stop_patience and may_early_stop:
                    print(
                        f'[early-stop] stopped at step {global_step:06d}; '
                        f'best_step {best_step}, best_val_psnr {best_val_psnr:.4f}'
                    )
                    stop_training = True
                    break

            if global_step % args.save_freq == 0:
                save_checkpoint(args.output_dir / f'physical_mf_step_{global_step}.pth', model, optimizer, scheduler, global_step)

        save_checkpoint(
            args.output_dir / 'physical_mf_latest.pth', model, optimizer, scheduler, global_step,
            {'best_val_psnr': best_val_psnr, 'best_val_loss': best_val_loss, 'best_step': best_step,
             'early_stop_best_psnr': early_stop_best_psnr, 'bad_val_count': bad_val_count,
             'lr_grace_remaining': lr_grace_remaining, 'epoch': epoch},
        )
        if stop_training:
            break

    save_checkpoint(
        args.output_dir / 'physical_mf_final.pth', model, optimizer, scheduler, global_step,
        {'best_val_psnr': best_val_psnr, 'best_val_loss': best_val_loss, 'best_step': best_step,
         'early_stop_best_psnr': early_stop_best_psnr, 'bad_val_count': bad_val_count,
         'lr_grace_remaining': lr_grace_remaining, 'epoch': epoch},
    )
    print(f'training finished: step {global_step}, best_step {best_step}, best_val_psnr {best_val_psnr:.4f}')


if __name__ == '__main__':
    main()



