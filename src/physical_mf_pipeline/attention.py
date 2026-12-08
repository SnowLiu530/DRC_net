from __future__ import annotations

import torch
import torch.nn as nn

from .forward_model import ForwardImagingModel, MotionParams
from .motion import align_frames_by_shift


class PhysicalReliabilityAttention(nn.Module):
    """Observation confidence from physical forward consistency."""

    def __init__(self, forward_model: ForwardImagingModel, gamma: float = 10.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.forward_model = forward_model
        self.gamma = gamma
        self.eps = eps

    def weights(
        self,
        latent: torch.Tensor,
        observations: torch.Tensor,
        motion: MotionParams | torch.Tensor,
        psf_params: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        predictions = self.forward_model(latent, motion, frames=observations, psf_params=psf_params)
        residual = (observations - predictions).abs().mean(dim=(-3, -2, -1))
        return torch.softmax(-self.gamma * residual, dim=1)

    def fuse_observations(
        self,
        latent: torch.Tensor,
        observations: torch.Tensor,
        motion: MotionParams | torch.Tensor,
        features: torch.Tensor | None = None,
        psf_params: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.weights(latent, observations, motion, psf_params=psf_params)
        alpha_weights = alpha
        shifts = motion.shifts if isinstance(motion, MotionParams) else motion
        aligned = features if features is not None else align_frames_by_shift(observations, shifts)
        while alpha.dim() < aligned.dim():
            alpha = alpha.unsqueeze(-1)
        fused = (alpha * aligned).sum(dim=1)
        return fused, alpha_weights
