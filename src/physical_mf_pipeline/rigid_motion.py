from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .motion import PhaseCorrelationEstimator


@dataclass
class RigidMotionResult:
    """Global similarity motion from the reference frame to every frame.

    ``shifts`` is in pixels and stores (dx, dy), ``angles`` is in radians, and
    ``scales`` is unitless.  One parameter tuple is shared by every pixel, so
    rigidity is an architectural constraint rather than a mask/keypoint loss.
    """

    shifts: torch.Tensor
    angles: torch.Tensor
    scales: torch.Tensor
    weights: torch.Tensor
    residual_parameters: torch.Tensor


class _MotionFeatureEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        mean = gray.mean(dim=(-2, -1), keepdim=True)
        std = gray.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-4)
        return self.net((gray - mean) / std)


class ProgressiveRigidMotionEstimator(nn.Module):
    """Mask-free global rigid-motion estimator with a PCSE translation anchor.

    The network predicts only a bounded correction to phase correlation plus a
    small rotation and isotropic scale.  It never predicts dense flow or a
    spatial mask.  The zero-initialized output head makes a newly constructed
    module exactly reproduce the established PCSE translation path.
    """

    def __init__(
        self,
        reference_index: int = 2,
        width: int = 24,
        max_translation_correction: float = 4.0,
        max_rotation_degrees: float = 8.0,
        max_log_scale: float = 0.08,
        phase_max_size: int = 128,
    ) -> None:
        super().__init__()
        self.reference_index = reference_index
        self.max_translation_correction = float(max_translation_correction)
        self.max_rotation_radians = float(max_rotation_degrees) * torch.pi / 180.0
        self.max_log_scale = float(max_log_scale)
        self.phase_max_size = int(phase_max_size)
        self.phase_estimator = PhaseCorrelationEstimator(reference_index=reference_index)
        self.encoder = _MotionFeatureEncoder(width)
        self.pair_net = nn.Sequential(
            nn.Conv2d(4 * width, 2 * width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(2 * width, width, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 4),
        )
        nn.init.zeros_(self.pair_net[-1].weight)
        nn.init.zeros_(self.pair_net[-1].bias)

    def forward(self, frames: torch.Tensor) -> RigidMotionResult:
        squeeze = frames.dim() == 4
        if squeeze:
            frames = frames.unsqueeze(0)
        if frames.dim() != 5:
            raise ValueError('frames must have shape [T,C,H,W] or [B,T,C,H,W]')
        b, t, c, h, w = frames.shape
        if c != 3:
            raise ValueError(f'expected RGB frames, got C={c}')
        if not 0 <= self.reference_index < t:
            raise ValueError(f'reference_index={self.reference_index} is outside T={t}')

        # PCSE is deliberately a non-learned anchor.  The learned branch only
        # corrects it, which keeps the initial behavior identical to the old
        # pipeline and makes the single motion objective easy to optimize.
        phase_frames = frames
        phase_scale_x = phase_scale_y = 1.0
        if self.phase_max_size > 0 and max(h, w) > self.phase_max_size:
            ratio = self.phase_max_size / float(max(h, w))
            phase_h = max(16, int(round(h * ratio)))
            phase_w = max(16, int(round(w * ratio)))
            phase_frames = F.interpolate(
                frames.reshape(b * t, c, h, w),
                size=(phase_h, phase_w),
                mode='area',
            ).view(b, t, c, phase_h, phase_w)
            phase_scale_x = w / float(phase_w)
            phase_scale_y = h / float(phase_h)
        phase = self.phase_estimator(phase_frames)
        # The original FFT implementation decodes the frame-to-reference peak,
        # while the rest of this module uses reference-to-frame transforms.
        # Negate once at this boundary so synthesis, forward warping and
        # alignment all share the documented convention.
        base_shifts = -phase.shifts.to(device=frames.device, dtype=frames.dtype)
        base_shifts = base_shifts * frames.new_tensor([phase_scale_x, phase_scale_y])
        phase_weights = phase.weights.to(device=frames.device, dtype=frames.dtype)

        features = self.encoder(frames.reshape(b * t, c, h, w))
        _, f, fh, fw = features.shape
        features = features.view(b, t, f, fh, fw)
        reference = features[:, self.reference_index]
        residuals = []
        for frame_idx in range(t):
            current = features[:, frame_idx]
            pair = torch.cat([reference, current, current - reference, current * reference], dim=1)
            residuals.append(self.pair_net(pair))
        residual = torch.stack(residuals, dim=1)
        frame_mask = residual.new_ones((1, t, 1))
        frame_mask[:, self.reference_index] = 0.0
        residual = residual * frame_mask

        dxdy = self.max_translation_correction * torch.tanh(residual[..., :2])
        angles = self.max_rotation_radians * torch.tanh(residual[..., 2])
        log_scales = self.max_log_scale * torch.tanh(residual[..., 3])
        shifts = (base_shifts + dxdy) * frame_mask
        angles = angles * frame_mask[..., 0]
        scales = torch.exp(log_scales) * frame_mask[..., 0] + (1.0 - frame_mask[..., 0])

        result = RigidMotionResult(shifts, angles, scales, phase_weights, residual)
        if not squeeze:
            return result
        return RigidMotionResult(
            shifts=result.shifts[0],
            angles=result.angles[0],
            scales=result.scales[0],
            weights=result.weights[0],
            residual_parameters=result.residual_parameters[0],
        )


def _as_batched_motion(
    image: torch.Tensor,
    shifts: torch.Tensor,
    angles: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    squeeze = image.dim() == 3
    if squeeze:
        image = image.unsqueeze(0)
    if shifts.dim() == 1:
        shifts = shifts.unsqueeze(0)
    if angles.dim() == 0:
        angles = angles.unsqueeze(0)
    if scales.dim() == 0:
        scales = scales.unsqueeze(0)
    return image, shifts, angles, scales, squeeze


def warp_image_by_similarity(
    image: torch.Tensor,
    shifts: torch.Tensor,
    angles: torch.Tensor,
    scales: torch.Tensor,
    padding_mode: str = 'border',
) -> torch.Tensor:
    """Apply a forward global similarity transform to image content.

    Positive dx moves content right; positive dy moves it down; positive angle
    rotates counter-clockwise in image coordinates.  Parameters describe the
    reference-to-frame transform, matching ``PhaseCorrelationEstimator``.
    """

    image, shifts, angles, scales, squeeze = _as_batched_motion(image, shifts, angles, scales)
    b, _, h, w = image.shape
    shifts = shifts.to(device=image.device, dtype=image.dtype)
    angles = angles.to(device=image.device, dtype=image.dtype)
    scales = scales.to(device=image.device, dtype=image.dtype).clamp_min(1e-4)
    cos = torch.cos(angles) / scales
    sin = torch.sin(angles) / scales
    tx = 2.0 * shifts[:, 0] / max(w - 1, 1)
    ty = 2.0 * shifts[:, 1] / max(h - 1, 1)

    # affine_grid maps output coordinates to input coordinates, hence the
    # inverse of p_out = scale * R * p_in + translation is used here.
    theta = image.new_zeros((b, 2, 3))
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = sin
    theta[:, 1, 0] = -sin
    theta[:, 1, 1] = cos
    theta[:, 0, 2] = -(cos * tx + sin * ty)
    theta[:, 1, 2] = sin * tx - cos * ty
    grid = F.affine_grid(theta, image.shape, align_corners=True)
    warped = F.grid_sample(image, grid, mode='bilinear', padding_mode=padding_mode, align_corners=True)
    return warped[0] if squeeze else warped


def invert_similarity_parameters(
    shifts: torch.Tensor, angles: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scales = scales.clamp_min(1e-4)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    dx, dy = shifts[..., 0], shifts[..., 1]
    inv_dx = -(cos * dx + sin * dy) / scales
    inv_dy = -(-sin * dx + cos * dy) / scales
    return torch.stack([inv_dx, inv_dy], dim=-1), -angles, scales.reciprocal()


def align_frames_by_similarity(
    frames: torch.Tensor,
    shifts: torch.Tensor,
    angles: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Warp [B,T,C,H,W] frames back to the reference coordinate system."""

    squeeze = frames.dim() == 4
    if squeeze:
        frames = frames.unsqueeze(0)
        shifts = shifts.unsqueeze(0)
        angles = angles.unsqueeze(0)
        scales = scales.unsqueeze(0)
    inv_shifts, inv_angles, inv_scales = invert_similarity_parameters(shifts, angles, scales)
    aligned = [
        warp_image_by_similarity(frames[:, idx], inv_shifts[:, idx], inv_angles[:, idx], inv_scales[:, idx])
        for idx in range(frames.shape[1])
    ]
    output = torch.stack(aligned, dim=1)
    return output[0] if squeeze else output


def load_rigid_motion_estimator(
    checkpoint: str | Path,
    device: torch.device | str,
    reference_index: int = 2,
    freeze: bool = True,
) -> ProgressiveRigidMotionEstimator:
    checkpoint_data = torch.load(str(checkpoint), map_location=device, weights_only=False)
    config = checkpoint_data.get('model_config', {}) if isinstance(checkpoint_data, dict) else {}
    model = ProgressiveRigidMotionEstimator(
        reference_index=reference_index,
        width=int(config.get('width', 24)),
        max_translation_correction=float(config.get('max_translation_correction', 4.0)),
        max_rotation_degrees=float(config.get('max_rotation_degrees', 8.0)),
        max_log_scale=float(config.get('max_log_scale', 0.08)),
        phase_max_size=int(config.get('phase_max_size', 128)),
    ).to(device)
    state = checkpoint_data['model'] if isinstance(checkpoint_data, dict) and 'model' in checkpoint_data else checkpoint_data
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f'incompatible rigid-motion checkpoint: missing={missing}, unexpected={unexpected}')
    if freeze:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return model
