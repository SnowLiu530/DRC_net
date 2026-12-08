from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 7,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def _rgb(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def _save_rgb(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (_rgb(tensor) * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def _psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.detach().clamp(0, 1) - target.detach().clamp(0, 1)).square()).item()
    return -10.0 * np.log10(max(mse, 1e-12))


def _imshow_rgb(axis: plt.Axes, image: torch.Tensor, title: str) -> None:
    axis.imshow(_rgb(image))
    axis.set_title(title, fontsize=7, pad=2)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_validation_visualizations(
    frames: torch.Tensor,
    gt: torch.Tensor,
    valid_mask: torch.Tensor | None,
    result: dict[str, torch.Tensor],
    names: list[str] | tuple[str, ...],
    output_root: Path,
    epoch: int,
    max_samples: int = 3,
    dpi: int = 240,
) -> None:
    """Save fixed-sample reconstruction, reliability, and sampling diagnostics."""
    epoch_root = output_root / f'epoch_{epoch:04d}'
    sample_count = min(max_samples, frames.shape[0])
    reconstruction_history = result['reconstruction_history']
    local_weights = result['local_weight_history'][-1]
    expert_proposals = result['expert_proposal_history'][-1]
    kernel_weights = result['continuous_kernel_weights']
    continuous_offsets = result['continuous_offsets']

    for sample_idx in range(sample_count):
        sample_name = str(names[sample_idx])
        sample_root = epoch_root / sample_name
        sample_root.mkdir(parents=True, exist_ok=True)
        if valid_mask is not None:
            coordinates = torch.nonzero(valid_mask[sample_idx, 0] > 0.5, as_tuple=False)
            if coordinates.numel() > 0:
                top, left = coordinates.min(dim=0).values.tolist()
                bottom, right = (coordinates.max(dim=0).values + 1).tolist()
            else:
                top, left, bottom, right = 0, 0, gt.shape[-2], gt.shape[-1]
        else:
            top, left, bottom, right = 0, 0, gt.shape[-2], gt.shape[-1]

        def crop_spatial(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[..., top:bottom, left:right]

        sample_frames = crop_spatial(frames[sample_idx])
        sample_gt = crop_spatial(gt[sample_idx])
        for frame_idx in range(5):
            _save_rgb(sample_frames[frame_idx], sample_root / 'raw' / f'frame_{frame_idx + 1}.png')
        _save_rgb(sample_gt, sample_root / 'raw' / 'gt.png')
        _save_rgb(crop_spatial(result['initial_reconstruction'][sample_idx]), sample_root / 'raw' / 'initial.png')
        _save_rgb(crop_spatial(result['reconstruction'][sample_idx]), sample_root / 'raw' / 'reconstruction.png')

        fig, axes = plt.subplots(2, 6, figsize=(9.2, 3.15), constrained_layout=True)
        for frame_idx in range(5):
            _imshow_rgb(axes[0, frame_idx], sample_frames[frame_idx], f'Frame {frame_idx + 1}')
        _imshow_rgb(axes[0, 5], sample_gt, 'Ground truth (frame 3)')
        initial = crop_spatial(result['initial_reconstruction'][sample_idx])
        init_psnr = _psnr(initial, sample_gt)
        _imshow_rgb(axes[1, 0], initial, f'NAFNet init\n{init_psnr:.2f} dB')
        iteration_count = min(reconstruction_history.shape[0] - 1, 4)
        for iter_idx in range(iteration_count):
            recon = crop_spatial(reconstruction_history[iter_idx + 1, sample_idx])
            iter_psnr = _psnr(recon, sample_gt)
            label = 'Safe fusion' if iter_idx == 0 and reconstruction_history.shape[0] > 2 else f'Update {iter_idx + 1}'
            if iter_idx == 1 and reconstruction_history.shape[0] > 2:
                label = 'Edge refined'
            _imshow_rgb(axes[1, iter_idx + 1], recon, f'{label}\n{iter_psnr:.2f} dB')
        for empty_idx in range(iteration_count + 1, 5):
            axes[1, empty_idx].axis('off')
        error = (crop_spatial(result['reconstruction'][sample_idx]) - sample_gt).abs().mean(dim=0).detach().cpu().numpy()
        vmax = max(float(np.percentile(error, 99.0)), 1e-4)
        image = axes[1, 5].imshow(error, cmap='magma', vmin=0.0, vmax=vmax)
        axes[1, 5].set_title('Final absolute error', fontsize=7, pad=2)
        axes[1, 5].set_xticks([])
        axes[1, 5].set_yticks([])
        fig.colorbar(image, ax=axes[1, 5], fraction=0.046, pad=0.03)
        fig.suptitle(f'Validation reconstruction | {sample_name} | epoch {epoch}', fontsize=9)
        fig.savefig(sample_root / 'reconstruction_panel.png', dpi=dpi, bbox_inches='tight')
        fig.savefig(sample_root / 'reconstruction_panel.pdf', bbox_inches='tight')
        fig.savefig(sample_root / 'reconstruction_panel.svg', bbox_inches='tight')
        plt.close(fig)

        weights = crop_spatial(local_weights[sample_idx, :, 0]).detach().float().cpu().numpy()
        proposal_magnitude = crop_spatial(expert_proposals[sample_idx]).detach().float().abs().mean(dim=1).cpu().numpy()
        contribution = weights * proposal_magnitude
        weight_max = max(float(np.percentile(weights, 99.5)), 1e-6)
        contribution_max = max(float(np.percentile(contribution, 99.5)), 1e-8)
        fig, axes = plt.subplots(2, 5, figsize=(8.1, 3.35), constrained_layout=True)
        weight_image = None
        contribution_image = None
        for frame_idx in range(5):
            weight_image = axes[0, frame_idx].imshow(weights[frame_idx], cmap='viridis', vmin=0.0, vmax=weight_max)
            axes[0, frame_idx].set_title(f'Frame {frame_idx + 1}\nlocal reliability', fontsize=7, pad=2)
            contribution_image = axes[1, frame_idx].imshow(
                contribution[frame_idx], cmap='magma', vmin=0.0, vmax=contribution_max
            )
            axes[1, frame_idx].set_title(f'Frame {frame_idx + 1}\nweighted contribution', fontsize=7, pad=2)
            axes[0, frame_idx].set_xticks([])
            axes[0, frame_idx].set_yticks([])
            axes[1, frame_idx].set_xticks([])
            axes[1, frame_idx].set_yticks([])
        fig.colorbar(weight_image, ax=axes[0, :], fraction=0.018, pad=0.01, label='Normalized local weight')
        fig.colorbar(contribution_image, ax=axes[1, :], fraction=0.018, pad=0.01, label='Mean |weighted correction|')
        fig.suptitle(f'Dual-reliability expert diagnostics | {sample_name} | epoch {epoch}', fontsize=9)
        fig.savefig(sample_root / 'reliability_contribution_panel.png', dpi=dpi, bbox_inches='tight')
        fig.savefig(sample_root / 'reliability_contribution_panel.pdf', bbox_inches='tight')
        fig.savefig(sample_root / 'reliability_contribution_panel.svg', bbox_inches='tight')
        plt.close(fig)

        sample_kernel_full = crop_spatial(kernel_weights[sample_idx]).detach().float().cpu().numpy()
        sample_offsets_full = crop_spatial(continuous_offsets[sample_idx]).detach().float().cpu().numpy()
        sample_kernel = sample_kernel_full.mean(axis=(-2, -1))
        offset_magnitude = np.linalg.norm(sample_offsets_full, axis=2).mean(axis=(-2, -1))
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), constrained_layout=True)
        heatmap = axes[0].imshow(sample_kernel, cmap='Blues', vmin=0.0, vmax=1.0, aspect='auto')
        axes[0].set_title('Continuous-kernel weights')
        axes[0].set_xlabel('Kernel point')
        axes[0].set_ylabel('Input frame')
        axes[0].set_xticks(
            range(5), ['center', 'left', 'right', 'up', 'down'],
            rotation=30, ha='right', rotation_mode='anchor',
        )
        axes[0].set_yticks(range(5), [str(i) for i in range(1, 6)])
        fig.colorbar(heatmap, ax=axes[0], fraction=0.046, pad=0.03)
        offset_map = axes[1].imshow(offset_magnitude, cmap='Oranges', vmin=0.0, aspect='auto')
        axes[1].set_title('Learned residual offset magnitude')
        axes[1].set_xlabel('Kernel point')
        axes[1].set_ylabel('Input frame')
        axes[1].set_xticks(
            range(5), ['center', 'left', 'right', 'up', 'down'],
            rotation=30, ha='right', rotation_mode='anchor',
        )
        axes[1].set_yticks(range(5), [str(i) for i in range(1, 6)])
        fig.colorbar(offset_map, ax=axes[1], fraction=0.046, pad=0.03, label='pixels')
        fig.suptitle(f'Continuous sampling diagnostics | {sample_name} | epoch {epoch}', fontsize=9)
        fig.savefig(sample_root / 'continuous_sampling_panel.png', dpi=dpi, bbox_inches='tight')
        fig.savefig(sample_root / 'continuous_sampling_panel.pdf', bbox_inches='tight')
        fig.savefig(sample_root / 'continuous_sampling_panel.svg', bbox_inches='tight')
        plt.close(fig)

        if 'edge_refinement_mask' in result:
            edge_mask = crop_spatial(result['edge_refinement_mask'][sample_idx, 0]).detach().float().cpu().numpy()
            applied = crop_spatial(result['applied_edge_refinement'][sample_idx]).detach().float().abs().mean(dim=0).cpu().numpy()
            fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.4), constrained_layout=True)
            mask_image = axes[0].imshow(edge_mask, cmap='viridis', vmin=0.0, vmax=max(float(edge_mask.max()), 1e-6))
            axes[0].set_title('High-confidence edge mask')
            residual_image = axes[1].imshow(applied, cmap='magma', vmin=0.0, vmax=max(float(np.percentile(applied, 99.5)), 1e-8))
            axes[1].set_title('Applied edge correction')
            for axis in axes:
                axis.set_xticks([])
                axis.set_yticks([])
            fig.colorbar(mask_image, ax=axes[0], fraction=0.046, pad=0.03)
            fig.colorbar(residual_image, ax=axes[1], fraction=0.046, pad=0.03)
            fig.suptitle(f'Edge refinement diagnostics | {sample_name} | epoch {epoch}', fontsize=9)
            fig.savefig(sample_root / 'edge_refinement_panel.png', dpi=dpi, bbox_inches='tight')
            fig.savefig(sample_root / 'edge_refinement_panel.pdf', bbox_inches='tight')
            fig.savefig(sample_root / 'edge_refinement_panel.svg', bbox_inches='tight')
            plt.close(fig)
