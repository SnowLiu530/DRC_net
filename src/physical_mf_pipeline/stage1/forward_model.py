from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..motion import shift_image
from ..psf import AnisotropicGaussianPSF, EffectivePSFPredictor, dynamic_depthwise_psf_convolution


@dataclass
class MotionParams:
    shifts: torch.Tensor
    reliability: torch.Tensor | None = None


class ForwardImagingModel(nn.Module):
    """Paper-era translation-only differentiable image formation model."""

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
        return torch.tensor(0.0, device=self.psf.sigma_parallel.device)

    def get_kernel(self, channels, dtype, device, psf_params=None) -> torch.Tensor:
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

    def forward(self, latent, motion, frames=None, psf_params=None) -> torch.Tensor:
        if latent.dim() != 4:
            raise ValueError('latent must have shape [B,C,H,W]')
        shifts = motion.shifts if hasattr(motion, 'shifts') else motion
        if shifts.dim() == 2:
            shifts = shifts.unsqueeze(0).expand(latent.shape[0], -1, -1)
        if psf_params is None:
            psf_params = self.predict_psf(frames)
        kernel = self.get_kernel(latent.shape[1], latent.dtype, latent.device, psf_params)
        predictions = []
        for idx in range(shifts.shape[1]):
            warped = shift_image(latent, shifts[:, idx, 0], shifts[:, idx, 1])
            predictions.append(dynamic_depthwise_psf_convolution(warped, kernel))
        return torch.stack(predictions, dim=1)
