from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnisotropicGaussianPSF(nn.Module):
    """Differentiable short-sequence effective PSF used by DRC-Net.

    The kernel is a non-negative, normalized anisotropic Gaussian parameterized by
    sigma_parallel, sigma_perp and theta, matching the Stage-1 manuscript.
    """

    def __init__(
        self,
        kernel_size: int = 21,
        sigma_parallel_init: float = 1.6,
        sigma_perp_init: float = 1.0,
        theta_init: float = 0.0,
        eps: float = 1e-8,
        learnable: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('kernel_size must be odd')
        self.kernel_size = kernel_size
        self.eps = eps
        sigma_parallel = torch.tensor(float(sigma_parallel_init))
        sigma_perp = torch.tensor(float(sigma_perp_init))
        theta = torch.tensor(float(theta_init))
        if learnable:
            self.sigma_parallel = nn.Parameter(sigma_parallel)
            self.sigma_perp = nn.Parameter(sigma_perp)
            self.theta = nn.Parameter(theta)
        else:
            self.register_buffer('sigma_parallel', sigma_parallel)
            self.register_buffer('sigma_perp', sigma_perp)
            self.register_buffer('theta', theta)

    def forward(
        self,
        channels: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        sigma_parallel: torch.Tensor | None = None,
        sigma_perp: torch.Tensor | None = None,
        theta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = dtype or self.sigma_parallel.dtype
        device = device or self.sigma_parallel.device
        sp = self.sigma_parallel if sigma_parallel is None else sigma_parallel
        st = self.sigma_perp if sigma_perp is None else sigma_perp
        th = self.theta if theta is None else theta
        sp = sp.to(device=device, dtype=dtype)
        st = st.to(device=device, dtype=dtype)
        th = th.to(device=device, dtype=dtype)

        batched = sp.dim() > 0 and sp.numel() > 1
        coords = torch.arange(self.kernel_size, device=device, dtype=dtype) - self.kernel_size // 2
        yy, xx = torch.meshgrid(coords, coords, indexing='ij')

        if batched:
            b = sp.shape[0]
            x = xx.unsqueeze(0).expand(b, -1, -1)
            y = yy.unsqueeze(0).expand(b, -1, -1)
            sp = sp.view(b, 1, 1).clamp_min(self.eps)
            st = st.view(b, 1, 1).clamp_min(self.eps)
            th = th.view(b, 1, 1)
            cos_t, sin_t = torch.cos(th), torch.sin(th)
            x_rot = cos_t * x + sin_t * y
            y_rot = -sin_t * x + cos_t * y
            exponent = -0.5 * (x_rot.square() / sp.square() + y_rot.square() / st.square())
            kernel = torch.exp(exponent)
            kernel = kernel / kernel.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
            return kernel.view(b, 1, 1, self.kernel_size, self.kernel_size).repeat(1, channels, 1, 1, 1)

        sp = sp.reshape(1).abs()[0].clamp_min(self.eps)
        st = st.reshape(1).abs()[0].clamp_min(self.eps)
        th = th.reshape(1)[0]
        cos_t, sin_t = torch.cos(th), torch.sin(th)
        x_rot = cos_t * xx + sin_t * yy
        y_rot = -sin_t * xx + cos_t * yy
        exponent = -0.5 * (x_rot.square() / sp.square() + y_rot.square() / st.square())
        kernel = torch.exp(exponent)
        kernel = kernel / kernel.sum().clamp_min(self.eps)
        return kernel.view(1, 1, self.kernel_size, self.kernel_size).repeat(channels, 1, 1, 1)


class EffectivePSFPredictor(nn.Module):
    """Regress sigma_parallel, sigma_perp and theta from sequence features."""

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 24,
        sigma_parallel_base: float = 1.6,
        sigma_perp_base: float = 1.0,
        sigma_delta: float = 0.45,
        theta_limit: float = math.pi / 2,
    ) -> None:
        super().__init__()
        self.sigma_parallel_base = sigma_parallel_base
        self.sigma_perp_base = sigma_perp_base
        self.sigma_delta = sigma_delta
        self.theta_limit = theta_limit
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(width * 2, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
        if frames.dim() != 5:
            raise ValueError('frames must have shape [T,C,H,W] or [B,T,C,H,W]')
        x = frames.mean(dim=1)
        raw = self.head(self.encoder(x).flatten(1))
        sigma_perp = self.sigma_perp_base * torch.exp(self.sigma_delta * torch.tanh(raw[:, 1]))
        ratio = 1.0 + F.softplus(raw[:, 0])
        sigma_parallel = torch.maximum(
            self.sigma_parallel_base * torch.exp(self.sigma_delta * torch.tanh(raw[:, 0])),
            sigma_perp * ratio,
        )
        theta = self.theta_limit * torch.tanh(raw[:, 2])
        return {
            'sigma_parallel': sigma_parallel,
            'sigma_perp': sigma_perp,
            'theta': theta,
            'raw': raw,
        }

    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        sp = params['sigma_parallel']
        st = params['sigma_perp']
        theta = params['theta']
        scale_loss = ((sp - self.sigma_parallel_base) / max(self.sigma_parallel_base, 1e-6)).pow(2).mean()
        scale_loss = scale_loss + ((st - self.sigma_perp_base) / max(self.sigma_perp_base, 1e-6)).pow(2).mean()
        ordering_loss = F.relu(st - sp).pow(2).mean()
        theta_loss = (theta / max(self.theta_limit, 1e-6)).pow(2).mean()
        return scale_loss + ordering_loss + 0.05 * theta_loss


def depthwise_psf_convolution(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    padding = kernel.shape[-1] // 2
    return F.conv2d(image, kernel.to(device=image.device, dtype=image.dtype), padding=padding, groups=image.shape[1])


def dynamic_depthwise_psf_convolution(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    if kernel.dim() != 5:
        return depthwise_psf_convolution(image, kernel)
    b, c, h, w = image.shape
    padding = kernel.shape[-1] // 2
    image_grouped = image.reshape(1, b * c, h, w)
    kernel_grouped = kernel.to(device=image.device, dtype=image.dtype).reshape(b * c, 1, kernel.shape[-2], kernel.shape[-1])
    out = F.conv2d(image_grouped, kernel_grouped, padding=padding, groups=b * c)
    return out.reshape(b, c, h, w)


# Backward-compatible names used by older scripts. The implementation now follows
# the manuscript's anisotropic effective PSF, not an Airy-polynomial kernel.
AiryPolynomialPSF = AnisotropicGaussianPSF
PSFParameterPredictor = EffectivePSFPredictor