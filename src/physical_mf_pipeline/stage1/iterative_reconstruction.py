from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .forward_model import ForwardImagingModel, MotionParams
from ..motion import PhaseCorrelationEstimator, align_frames_by_shift
from ..nafnet_adapter import NAFNetInitializer
from ..psf import dynamic_depthwise_psf_convolution


@dataclass
class Stage1ReconstructionConfig:
    reference_index: int = 2
    num_iters: int = 2
    step_size: float = 0.05
    gamma: float = 10.0
    qmin: float = 0.2
    charbonnier_eps: float = 1e-3
    gt_weight: float = 0.0
    clamp_min: float = 0.0
    clamp_max: float = 1.0
    use_motion_weights: bool = True
    motion_weight_floor: float = 0.2
    learnable_steps: bool = True
    adaptive_psf: bool = True
    psf_reg_weight: float = 0.0
    feature_width: int = 24
    residual_scale: float = 0.02
    create_graph_update: bool = False
    use_phase_prior: bool = True
    use_dynamic_residual: bool = True
    use_feature_domain: bool = True
    use_physical_domain: bool = True
    bypass_reconstruction: bool = False


class ConvResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AlignedFeatureEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, width: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(width),
            ConvResidualBlock(width),
        )

    def forward(self, aligned_frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = aligned_frames.shape
        feat = self.net(aligned_frames.reshape(b * t, c, h, w))
        return feat.view(b, t, feat.shape[1], h, w)


class ReliabilityUpdateBlock(nn.Module):
    def __init__(self, feature_width: int = 24, residual_scale: float = 0.05) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.net = nn.Sequential(
            nn.Conv2d(3 + feature_width + 3, feature_width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(feature_width),
            ConvResidualBlock(feature_width),
            nn.Conv2d(feature_width, 3, 3, padding=1),
        )

    def forward(self, image, fused_feature, physical_guidance) -> torch.Tensor:
        value = torch.cat([image, fused_feature, physical_guidance], dim=1)
        return self.residual_scale * torch.tanh(self.net(value))


class Stage1IterativeReconstructor(nn.Module):
    """Recovered pre-complementarity DRC-Net Stage-1 module graph."""

    def __init__(self, init_net=None, forward_model=None, motion_estimator=None, config=None) -> None:
        super().__init__()
        self.config = config or Stage1ReconstructionConfig()
        self.init_net = init_net or NAFNetInitializer()
        self.forward_model = forward_model or ForwardImagingModel(adaptive_psf=self.config.adaptive_psf)
        self.motion_estimator = motion_estimator or PhaseCorrelationEstimator(self.config.reference_index)
        self.feature_encoder = AlignedFeatureEncoder(width=self.config.feature_width)
        self.update_blocks = nn.ModuleList([
            ReliabilityUpdateBlock(self.config.feature_width, self.config.residual_scale)
            for _ in range(self.config.num_iters)
        ])
        init_step = torch.full((self.config.num_iters,), float(self.config.step_size))
        if self.config.learnable_steps:
            self.step_logits = nn.Parameter(torch.log(torch.exp(init_step) - 1.0))
        else:
            self.register_buffer('fixed_steps', init_step)

    def get_step_sizes(self) -> torch.Tensor:
        return F.softplus(self.step_logits) if self.config.learnable_steps else self.fixed_steps

    def charbonnier(self, residual: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(residual.square() + self.config.charbonnier_eps ** 2)

    def reliability_weights(self, residual_per_frame, phase_quality):
        if self.config.use_dynamic_residual:
            weights = torch.exp(-self.config.gamma * residual_per_frame)
        else:
            weights = torch.ones_like(residual_per_frame)
        if self.config.use_phase_prior and self.config.use_motion_weights and phase_quality is not None:
            weights = weights * (self.config.qmin + (1.0 - self.config.qmin) * phase_quality)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def physical_backprojections(self, signed_residual, motion, psf_params):
        b, t, c, _, _ = signed_residual.shape
        kernel = self.forward_model.get_kernel(c, signed_residual.dtype, signed_residual.device, psf_params)
        blurred = [dynamic_depthwise_psf_convolution(signed_residual[:, idx], kernel) for idx in range(t)]
        return align_frames_by_shift(torch.stack(blurred, dim=1), motion.shifts).clamp(-1.0, 1.0)

    def physical_backprojection(self, signed_residual, motion, alpha, psf_params):
        stacked = self.physical_backprojections(signed_residual, motion, psf_params)
        return (alpha[:, :, None, None, None] * stacked).sum(dim=1).clamp(-1.0, 1.0)

    def forward(self, frames, gt=None, motion_override=None):
        squeeze_batch = False
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
            squeeze_batch = True
        if frames.dim() != 5:
            raise ValueError('frames must have shape [T,C,H,W] or [B,T,C,H,W]')
        if motion_override is None:
            estimated = self.motion_estimator(frames)
            motion = MotionParams(estimated.shifts, estimated.weights)
        else:
            motion = motion_override
        psf_params = self.forward_model.predict_psf(frames)
        reference = frames[:, self.config.reference_index]
        latent = self.init_net(reference).clamp(self.config.clamp_min, self.config.clamp_max)
        initial_reconstruction = latent.detach()
        if not latent.requires_grad:
            latent = latent.detach().requires_grad_(True)
        aligned_frames = align_frames_by_shift(frames, motion.shifts)
        aligned_features = self.feature_encoder(aligned_frames)

        if self.config.bypass_reconstruction:
            alpha = frames.new_full((frames.shape[0], frames.shape[1]), 1.0 / frames.shape[1])
            result = self._result(latent, initial_reconstruction, aligned_frames, motion, alpha, [], [], [], [initial_reconstruction], psf_params)
            return self._squeeze(result) if squeeze_batch else result

        history_loss, history_alpha, history_residual = [], [], []
        history_reconstruction = [initial_reconstruction]
        steps = self.get_step_sizes().to(frames)
        final_alpha = None
        for idx in range(self.config.num_iters):
            predictions = self.forward_model(latent, motion, frames=frames, psf_params=psf_params)
            signed_residual = predictions - frames
            residual = self.charbonnier(signed_residual).mean(dim=(-3, -2, -1))
            alpha = self.reliability_weights(residual, motion.reliability)
            if self.config.use_physical_domain:
                data_loss = (alpha.detach() * residual).sum(dim=1).mean()
                gradient = torch.autograd.grad(
                    data_loss, latent, create_graph=self.config.create_graph_update, retain_graph=True
                )[0]
                updated = (latent - steps[idx] * gradient).clamp(self.config.clamp_min, self.config.clamp_max)
                physical = self.physical_backprojection(signed_residual, motion, alpha.detach(), psf_params)
            else:
                data_loss = latent.sum() * 0.0
                updated = latent
                physical = torch.zeros_like(latent)
            if gt is not None and self.config.gt_weight > 0:
                data_loss = data_loss + self.config.gt_weight * (latent - gt).abs().mean()
            if self.config.use_feature_domain:
                fused_feature = (alpha[:, :, None, None, None] * aligned_features).sum(dim=1)
            else:
                fused_feature = aligned_features.new_zeros(
                    aligned_features.shape[0], aligned_features.shape[2], aligned_features.shape[3], aligned_features.shape[4]
                )
            if self.config.use_feature_domain or self.config.use_physical_domain:
                delta = self.update_blocks[idx](updated, fused_feature, physical)
            else:
                delta = torch.zeros_like(updated)
            latent = (updated + delta).clamp(self.config.clamp_min, self.config.clamp_max)
            history_loss.append(data_loss.detach())
            history_alpha.append(alpha.detach())
            history_residual.append(residual.detach())
            history_reconstruction.append(latent.detach())
            final_alpha = alpha
        result = self._result(
            latent, initial_reconstruction, aligned_frames, motion, final_alpha,
            history_loss, history_alpha, history_residual, history_reconstruction, psf_params,
        )
        return self._squeeze(result) if squeeze_batch else result

    def _result(self, latent, initial, aligned, motion, alpha, losses, alphas, residuals, reconstructions, psf_params):
        fused = (alpha[:, :, None, None, None] * aligned).sum(dim=1)
        result = {
            'reconstruction': latent,
            'initial_reconstruction': initial,
            'fused_observation': fused,
            'motion_shifts': motion.shifts,
            'motion_weights': motion.reliability,
            'physical_alpha': alpha,
            'loss_history': torch.stack(losses) if losses else latent.new_empty(0),
            'alpha_history': torch.stack(alphas) if alphas else latent.new_empty(0),
            'residual_history': torch.stack(residuals) if residuals else latent.new_empty(0),
            'step_sizes': self.get_step_sizes().to(latent).detach(),
            'reconstruction_history': torch.stack(reconstructions),
        }
        if psf_params is not None:
            result.update({
                'psf_sigma_parallel': psf_params['sigma_parallel'],
                'psf_sigma_perp': psf_params['sigma_perp'],
                'psf_theta': psf_params['theta'],
                'psf_params': psf_params,
            })
        return result

    @staticmethod
    def _squeeze(result):
        keep = {'loss_history', 'alpha_history', 'residual_history', 'step_sizes', 'psf_params', 'reconstruction_history'}
        return {k: (v[0] if torch.is_tensor(v) and v.dim() > 0 and k not in keep else v) for k, v in result.items()}
