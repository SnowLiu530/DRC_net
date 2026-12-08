from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .motion import shift_image
from .rigid_motion import warp_image_by_similarity
from .psf import AnisotropicGaussianPSF, EffectivePSFPredictor, dynamic_depthwise_psf_convolution


@dataclass
class MotionParams:
    shifts: torch.Tensor
    reliability: torch.Tensor | None = None
    angles: torch.Tensor | None = None
    scales: torch.Tensor | None = None


class ForwardImagingModel(nn.Module):
    """Differentiable A_t(X)=h_hat * W(X; m_t) for DRC-Net."""

    def __init__(
        self,
        psf: AnisotropicGaussianPSF | None = None,
        adaptive_psf: bool = False,
        psf_predictor: EffectivePSFPredictor | None = None,
    ) -> None:
        super().__init__()
        self.psf = psf or AnisotropicGaussianPSF()
        self.adaptive_psf = adaptive_psf
        self.psf_predictor = psf_predictor if psf_predictor is not None else (
            EffectivePSFPredictor(
                sigma_parallel_base=float(self.psf.sigma_parallel.detach().cpu()),
                sigma_perp_base=float(self.psf.sigma_perp.detach().cpu()),
            )
            if adaptive_psf
            else None
        )

    def predict_psf(self, frames: torch.Tensor | None) -> dict[str, torch.Tensor] | None:
        if not self.adaptive_psf:
            return None
        if frames is None:
            raise ValueError('frames are required when adaptive_psf=True')
        return self.psf_predictor(frames)

    def psf_regularization(self, psf_params: dict[str, torch.Tensor] | None) -> torch.Tensor:
        if self.adaptive_psf and self.psf_predictor is not None and psf_params is not None:
            return self.psf_predictor.regularization(psf_params)
        device = self.psf.sigma_parallel.device
        return torch.tensor(0.0, device=device)

    def get_kernel(
        self,
        channels: int,
        dtype: torch.dtype,
        device: torch.device,
        psf_params: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if psf_params is None:
            return self.psf(channels=channels, dtype=dtype, device=device)
        return self.psf(
            channels=channels,
            dtype=dtype,
            device=device,
            sigma_parallel=psf_params['sigma_parallel'],
            sigma_perp=psf_params['sigma_perp'],
            theta=psf_params['theta'],
        )

    def forward(
        self,
        latent: torch.Tensor,
        motion: MotionParams | torch.Tensor,
        frames: torch.Tensor | None = None,
        psf_params: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if latent.dim() != 4:
            raise ValueError('latent must have shape [B,C,H,W]')
        shifts = motion.shifts if isinstance(motion, MotionParams) else motion
        angles = motion.angles if isinstance(motion, MotionParams) else None
        scales = motion.scales if isinstance(motion, MotionParams) else None
        if shifts.dim() == 2:
            shifts = shifts.unsqueeze(0).expand(latent.shape[0], -1, -1)
        if psf_params is None:
            psf_params = self.predict_psf(frames)

        _, c, _, _ = latent.shape
        kernel = self.get_kernel(c, latent.dtype, latent.device, psf_params)
        predictions = []
        for idx in range(shifts.shape[1]):
            if angles is not None and scales is not None:
                warped = warp_image_by_similarity(
                    latent, shifts[:, idx], angles[:, idx], scales[:, idx]
                )
            else:
                warped = shift_image(latent, shifts[:, idx, 0], shifts[:, idx, 1])
            predictions.append(dynamic_depthwise_psf_convolution(warped, kernel))
        return torch.stack(predictions, dim=1)
