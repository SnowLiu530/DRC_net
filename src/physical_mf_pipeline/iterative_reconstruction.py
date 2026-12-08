from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .forward_model import ForwardImagingModel, MotionParams
from .motion import PhaseCorrelationEstimator, align_frames_by_shift
from .nafnet_adapter import NAFNetInitializer
from .psf import dynamic_depthwise_psf_convolution
from .rigid_motion import align_frames_by_similarity


@dataclass
class ReconstructionConfig:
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
    continuous_kernel_points: int = 5
    continuous_offset_radius: float = 0.25
    continuous_kernel_floor: float = 0.10
    local_reliability_temperature: float = 1.0
    use_continuous_complementarity: bool = True
    use_local_reliability: bool = True
    use_dual_experts: bool = True
    neighbor_only_experts: bool = True
    share_expert_weights: bool = True
    iteration_decay: float = 0.5
    use_physical_gradient_step: bool = True
    use_reconstruction_domain_fusion: bool = False
    fusion_neighbor_prior: float = 0.5
    use_edge_refinement_expert: bool = False
    edge_refinement_width: int = 16
    edge_refinement_scale: float = 0.05
    freeze_fusion_for_edge_refinement: bool = True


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


class ContinuousComplementarySampler(nn.Module):
    """Sample raw frame features around PCSE coordinates with a learned continuous kernel.

    PCSE supplies the rigid translation.  A small, bounded residual offset and a
    normalized kernel are predicted from the coarsely aligned feature difference.
    The final feature is sampled from the *unwarped* per-frame feature map so that
    frame identity and sub-pixel observations are retained until interaction.
    """

    def __init__(
        self,
        width: int,
        reference_index: int = 2,
        kernel_points: int = 5,
        offset_radius: float = 0.75,
        kernel_floor: float = 0.10,
    ) -> None:
        super().__init__()
        if kernel_points != 5:
            raise ValueError('ContinuousComplementarySampler currently uses a five-point kernel')
        self.reference_index = reference_index
        self.kernel_points = kernel_points
        self.offset_radius = offset_radius
        self.kernel_floor = kernel_floor
        self.parameter_net = nn.Sequential(
            nn.Conv2d(6 * width, width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(width),
            nn.Conv2d(width, 3 * kernel_points, 3, padding=1),
        )
        self.interaction = nn.Sequential(
            nn.Conv2d(4 * width, width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(width),
            ConvResidualBlock(width),
        )
        basis = torch.tensor(
            [[0.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [0.0, -0.5], [0.0, 0.5]],
            dtype=torch.float32,
        )
        self.register_buffer('kernel_basis', basis)
        final = self.parameter_net[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            # Begin close to PCSE bilinear alignment while leaving four nearby
            # samples active enough to learn useful sub-pixel phase diversity.
            final.bias[2 * kernel_points] = 2.0

    @staticmethod
    def _sample_feature(feature: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feature.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=feature.device, dtype=feature.dtype),
            torch.linspace(-1.0, 1.0, w, device=feature.device, dtype=feature.dtype),
            indexing='ij',
        )
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1).clone()
        grid[..., 0] += 2.0 * dx / max(w - 1, 1)
        grid[..., 1] += 2.0 * dy / max(h - 1, 1)
        return F.grid_sample(feature, grid, mode='bilinear', padding_mode='border', align_corners=True)

    @staticmethod
    def _gradient_magnitude(feature: torch.Tensor) -> torch.Tensor:
        dx = F.pad(feature[..., 1:] - feature[..., :-1], (0, 1, 0, 0))
        dy = F.pad(feature[..., 1:, :] - feature[..., :-1, :], (0, 0, 0, 1))
        return torch.sqrt(dx.square() + dy.square() + 1e-6)

    def forward(
        self,
        raw_features: torch.Tensor,
        shifts: torch.Tensor,
        angles: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, c, h, w = raw_features.shape
        if t != 5:
            raise ValueError(f'continuous complementary sampling expects five frames, got T={t}')
        use_similarity = angles is not None and scales is not None
        coarse = (
            align_frames_by_similarity(raw_features, shifts, angles, scales)
            if use_similarity
            else align_frames_by_shift(raw_features, shifts)
        )
        reference = raw_features[:, self.reference_index]
        complementary = []
        offset_summaries = []
        kernel_summaries = []
        for frame_idx in range(t):
            coarse_frame = coarse[:, frame_idx]
            difference = coarse_frame - reference
            gradient_difference = self._gradient_magnitude(coarse_frame) - self._gradient_magnitude(reference)
            params = self.parameter_net(
                torch.cat(
                    [coarse_frame, reference, difference, difference.abs(), gradient_difference, gradient_difference.abs()],
                    dim=1,
                )
            )
            offset_x, offset_y, kernel_logits = params.chunk(3, dim=1)
            offset_x = self.offset_radius * torch.tanh(offset_x)
            offset_y = self.offset_radius * torch.tanh(offset_y)
            # Independent bounded gates plus a positive floor prevent the
            # five-point kernel from collapsing to a single sampling point.
            kernel = self.kernel_floor + (1.0 - self.kernel_floor) * torch.sigmoid(kernel_logits)
            kernel = kernel / kernel.sum(dim=1, keepdim=True).clamp_min(1e-8)

            sampled = torch.zeros_like(coarse_frame)
            # With similarity motion, global translation/rotation/scale has
            # already been applied to ``coarse``.  The five-point sampler then
            # only searches a small residual neighborhood in reference space.
            source_feature = coarse_frame if use_similarity else raw_features[:, frame_idx]
            base_dx = (torch.zeros_like(shifts[:, frame_idx, 0]) if use_similarity else shifts[:, frame_idx, 0]).view(b, 1, 1)
            base_dy = (torch.zeros_like(shifts[:, frame_idx, 1]) if use_similarity else shifts[:, frame_idx, 1]).view(b, 1, 1)
            for point_idx in range(self.kernel_points):
                dx = base_dx + self.kernel_basis[point_idx, 0].to(raw_features.dtype) + offset_x[:, point_idx]
                dy = base_dy + self.kernel_basis[point_idx, 1].to(raw_features.dtype) + offset_y[:, point_idx]
                point_feature = self._sample_feature(source_feature, dx, dy)
                sampled = sampled + kernel[:, point_idx:point_idx + 1] * point_feature

            sampled_difference = sampled - reference
            sampled_gradient_difference = self._gradient_magnitude(sampled) - self._gradient_magnitude(reference)
            # The expert receives only complementary evidence, never an
            # absolute neighbour feature that can overwrite the base image.
            interacted = self.interaction(
                torch.cat(
                    [
                        sampled_difference,
                        sampled_difference.abs(),
                        sampled_gradient_difference,
                        sampled_gradient_difference.abs(),
                    ],
                    dim=1,
                )
            )
            complementary.append(interacted)
            offset_summaries.append(torch.stack([offset_x, offset_y], dim=2))
            kernel_summaries.append(kernel)
        return (
            torch.stack(complementary, dim=1),
            torch.stack(offset_summaries, dim=1),
            torch.stack(kernel_summaries, dim=1),
        )


class ReliabilityUpdateBlock(nn.Module):
    def __init__(self, feature_width: int = 24, residual_scale: float = 0.05) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        channels = 3 + feature_width + 3
        self.net = nn.Sequential(
            nn.Conv2d(channels, feature_width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(feature_width),
            ConvResidualBlock(feature_width),
            nn.Conv2d(feature_width, 3, 3, padding=1),
        )

    def forward(
        self,
        image: torch.Tensor,
        fused_feature: torch.Tensor,
        physical_guidance: torch.Tensor,
    ) -> torch.Tensor:
        delta = torch.tanh(self.net(torch.cat([image, fused_feature, physical_guidance], dim=1)))
        return self.residual_scale * delta


class DualReliabilityExpertBlock(nn.Module):
    """Neighbour-only experts with independent quality/consistency/novelty gates.

    The reference frame is the stable reconstruction base and never competes
    against its neighbours.  Each neighbour proposes only a bounded residual.
    """

    def __init__(self, feature_width: int = 24, residual_scale: float = 0.05) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        channels = 3 + feature_width + 3 + 1
        self.trunk = nn.Sequential(
            nn.Conv2d(channels, feature_width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(feature_width),
            ConvResidualBlock(feature_width),
        )
        self.correction_head = nn.Conv2d(feature_width, 3, 3, padding=1)
        self.local_consistency_head = nn.Conv2d(feature_width, 1, 3, padding=1)
        self.novelty_head = nn.Conv2d(feature_width, 1, 3, padding=1)
        self.absolute_update_head = nn.Conv2d(feature_width, 1, 3, padding=1)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)
        nn.init.zeros_(self.absolute_update_head.weight)
        nn.init.constant_(self.absolute_update_head.bias, -2.0)

    def forward(
        self,
        image: torch.Tensor,
        complementary_features: torch.Tensor,
        frame_backprojections: torch.Tensor,
        global_alpha: torch.Tensor,
        temperature: float,
        use_local_reliability: bool,
        reference_index: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _, h, w = complementary_features.shape
        proposals = []
        weights = []
        for frame_idx in range(t):
            frame_flag = image.new_full((b, 1, h, w), float(frame_idx == reference_index))
            hidden = self.trunk(
                torch.cat(
                    [image, complementary_features[:, frame_idx], frame_backprojections[:, frame_idx], frame_flag],
                    dim=1,
                )
            )
            proposals.append(self.residual_scale * torch.tanh(self.correction_head(hidden)))
            if frame_idx == reference_index:
                weights.append(image.new_zeros((b, 1, h, w)))
                continue
            if use_local_reliability:
                local_consistency = torch.sigmoid(self.local_consistency_head(hidden) / max(temperature, 1e-4))
                novelty = torch.sigmoid(self.novelty_head(hidden) / max(temperature, 1e-4))
            else:
                local_consistency = image.new_ones((b, 1, h, w))
                novelty = image.new_ones((b, 1, h, w))
            physical_consistency = torch.exp(-5.0 * frame_backprojections[:, frame_idx].abs().mean(dim=1, keepdim=True))
            global_quality = global_alpha[:, frame_idx].view(b, 1, 1, 1)
            absolute_update = torch.sigmoid(self.absolute_update_head(hidden))
            weights.append(global_quality * local_consistency * novelty * physical_consistency * absolute_update)
        proposals_t = torch.stack(proposals, dim=1)
        weights_t = torch.stack(weights, dim=1)
        # No normalization: if all evidence is unreliable, all weights can
        # approach zero and the network falls back exactly to the base image.
        correction = (weights_t * proposals_t).sum(dim=1)
        return correction, weights_t, proposals_t


class ReconstructionDomainFusion(nn.Module):
    """Local convex fusion of five aligned, independently restored frames."""

    def __init__(self, width: int = 24, reference_index: int = 2, neighbor_prior: float = 0.5) -> None:
        super().__init__()
        self.reference_index = reference_index
        self.encoder = nn.Sequential(
            nn.Conv2d(12, width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(width),
            ConvResidualBlock(width),
        )
        self.logit_head = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.logit_head.weight)
        nn.init.zeros_(self.logit_head.bias)
        prior = torch.full((5,), float(neighbor_prior), dtype=torch.float32)
        prior[reference_index] = 1.0
        self.register_buffer('prior_logits', prior.log())

    def forward(self, aligned_reconstructions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _, h, w = aligned_reconstructions.shape
        if t != 5:
            raise ValueError(f'reconstruction-domain fusion expects five frames, got T={t}')
        center = aligned_reconstructions[:, self.reference_index]
        local_logits = []
        for frame_idx in range(t):
            candidate = aligned_reconstructions[:, frame_idx]
            difference = candidate - center
            hidden = self.encoder(torch.cat([candidate, center, difference, difference.abs()], dim=1))
            local_logits.append(self.logit_head(hidden))
        logits = torch.stack(local_logits, dim=1)
        logits = logits + self.prior_logits.view(1, t, 1, 1, 1).to(logits.dtype)
        weights = torch.softmax(logits, dim=1)
        reconstruction = (weights * aligned_reconstructions).sum(dim=1)
        fixed_weights = torch.softmax(
            self.prior_logits.view(1, t, 1, 1, 1).expand(b, -1, -1, h, w).to(logits.dtype), dim=1
        )
        fixed_reconstruction = (fixed_weights * aligned_reconstructions).sum(dim=1)
        return reconstruction, weights, fixed_reconstruction


class LightweightEdgeRefinementExpert(nn.Module):
    """Predict a bounded residual only on reliable edge locations.

    The expert cannot replace the safe convex fusion.  Its RGB residual is
    zero-initialized, bounded by ``residual_scale``, and multiplied by a soft
    mask combining image edges, aligned-candidate agreement, fusion certainty,
    and a learned confidence head.
    """

    def __init__(self, width: int = 16, residual_scale: float = 0.05) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.encoder = nn.Sequential(
            nn.Conv2d(15, width, 3, padding=1),
            nn.GELU(),
            ConvResidualBlock(width),
            ConvResidualBlock(width),
        )
        self.residual_head = nn.Conv2d(width, 3, 3, padding=1)
        self.confidence_head = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.zeros_(self.confidence_head.bias)

    @staticmethod
    def _edge_strength(image: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        kernel_x = image.new_tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        grad_x = F.conv2d(gray, kernel_x, padding=1)
        grad_y = F.conv2d(gray, kernel_x.transpose(-1, -2), padding=1)
        return torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)

    def forward(
        self,
        fused: torch.Tensor,
        center: torch.Tensor,
        candidates: torch.Tensor,
        fusion_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        candidate_mean = candidates.mean(dim=1)
        candidate_std = candidates.std(dim=1, unbiased=False)
        max_weight = fusion_weights.max(dim=1).values
        entropy = -(fusion_weights.clamp_min(1e-8) * fusion_weights.clamp_min(1e-8).log()).sum(dim=1)
        entropy_confidence = (1.0 - entropy / torch.log(fused.new_tensor(5.0))).clamp(0.0, 1.0)
        edge = self._edge_strength(fused)

        # Per-image normalization makes the mask select actual contours rather
        # than the constant background introduced only for batching.
        edge_mean = edge.mean(dim=(-2, -1), keepdim=True)
        edge_std = edge.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-6)
        edge_mask = torch.sigmoid(2.0 * ((edge - edge_mean) / edge_std - 0.5))
        agreement = torch.exp(-20.0 * candidate_std.mean(dim=1, keepdim=True)).clamp(0.0, 1.0)

        features = torch.cat(
            [fused, center, candidate_mean, candidate_std, max_weight, entropy_confidence, edge], dim=1
        )
        hidden = self.encoder(features)
        residual = self.residual_scale * torch.tanh(self.residual_head(hidden))
        learned_confidence = torch.sigmoid(self.confidence_head(hidden))
        evidence_confidence = torch.sqrt((agreement * max_weight).clamp_min(1e-8))
        mask = (edge_mask * evidence_confidence * learned_confidence).detach() + (
            edge_mask * evidence_confidence * learned_confidence
            - (edge_mask * evidence_confidence * learned_confidence).detach()
        )
        applied_residual = mask * residual
        refined = (fused + applied_residual).clamp(0.0, 1.0)
        return refined, mask, residual, applied_residual


class IterativeReconstructor(nn.Module):
    """DRC-Net Stage-1: dynamic reliability-constrained unfolded reconstruction."""

    def __init__(
        self,
        init_net: nn.Module | None = None,
        forward_model: ForwardImagingModel | None = None,
        motion_estimator: PhaseCorrelationEstimator | None = None,
        config: ReconstructionConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ReconstructionConfig()
        self.init_net = init_net or NAFNetInitializer()
        self.forward_model = forward_model or ForwardImagingModel(adaptive_psf=self.config.adaptive_psf)
        self.motion_estimator = motion_estimator or PhaseCorrelationEstimator(self.config.reference_index)
        self.feature_encoder = AlignedFeatureEncoder(width=self.config.feature_width)
        self.reconstruction_fusion = ReconstructionDomainFusion(
            width=self.config.feature_width,
            reference_index=self.config.reference_index,
            neighbor_prior=self.config.fusion_neighbor_prior,
        )
        self.edge_refinement_expert = LightweightEdgeRefinementExpert(
            width=self.config.edge_refinement_width,
            residual_scale=self.config.edge_refinement_scale,
        )
        self.complementary_sampler = ContinuousComplementarySampler(
            width=self.config.feature_width,
            reference_index=self.config.reference_index,
            kernel_points=self.config.continuous_kernel_points,
            offset_radius=self.config.continuous_offset_radius,
            kernel_floor=self.config.continuous_kernel_floor,
        )
        if self.config.share_expert_weights:
            shared_expert = DualReliabilityExpertBlock(self.config.feature_width, self.config.residual_scale)
            self.expert_blocks = nn.ModuleList([shared_expert for _ in range(self.config.num_iters)])
        else:
            self.expert_blocks = nn.ModuleList(
                [DualReliabilityExpertBlock(self.config.feature_width, self.config.residual_scale) for _ in range(self.config.num_iters)]
            )
        # Retained for exact loading/evaluation of pre-complementarity DRC-Net
        # checkpoints. New training uses expert_blocks by default.
        self.update_blocks = nn.ModuleList(
            [ReliabilityUpdateBlock(self.config.feature_width, self.config.residual_scale) for _ in range(self.config.num_iters)]
        )
        inactive = self.update_blocks if self.config.use_dual_experts else self.expert_blocks
        for parameter in inactive.parameters():
            parameter.requires_grad_(False)
        if not self.config.use_continuous_complementarity:
            for parameter in self.complementary_sampler.parameters():
                parameter.requires_grad_(False)
        if self.config.use_reconstruction_domain_fusion:
            for module in (self.feature_encoder, self.complementary_sampler, self.expert_blocks, self.update_blocks):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
            if self.config.use_edge_refinement_expert and self.config.freeze_fusion_for_edge_refinement:
                for parameter in self.reconstruction_fusion.parameters():
                    parameter.requires_grad_(False)
        else:
            for parameter in self.reconstruction_fusion.parameters():
                parameter.requires_grad_(False)
        if not (self.config.use_reconstruction_domain_fusion and self.config.use_edge_refinement_expert):
            for parameter in self.edge_refinement_expert.parameters():
                parameter.requires_grad_(False)

        init_step = torch.full((self.config.num_iters,), float(self.config.step_size))
        if self.config.learnable_steps:
            self.step_logits = nn.Parameter(torch.log(torch.exp(init_step) - 1.0))
        else:
            self.register_buffer('fixed_steps', init_step)
        if self.config.use_reconstruction_domain_fusion:
            for parameter in self.forward_model.parameters():
                parameter.requires_grad_(False)
            if hasattr(self, 'step_logits'):
                self.step_logits.requires_grad_(False)

    def get_step_sizes(self) -> torch.Tensor:
        if self.config.learnable_steps:
            return F.softplus(self.step_logits)
        return self.fixed_steps

    def charbonnier(self, residual: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(residual.square() + self.config.charbonnier_eps ** 2)

    def reliability_weights(
        self,
        residual_per_frame: torch.Tensor,
        phase_quality: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.config.use_dynamic_residual:
            b = torch.exp(-self.config.gamma * residual_per_frame)
        else:
            b = torch.ones_like(residual_per_frame)
        if self.config.use_phase_prior and self.config.use_motion_weights and phase_quality is not None:
            q_prior = self.config.qmin + (1.0 - self.config.qmin) * phase_quality
            b = b * q_prior
        return b / b.sum(dim=1, keepdim=True).clamp_min(1e-8)

    @staticmethod
    def align_with_motion(frames: torch.Tensor, motion: MotionParams) -> torch.Tensor:
        if motion.angles is not None and motion.scales is not None:
            return align_frames_by_similarity(frames, motion.shifts, motion.angles, motion.scales)
        return align_frames_by_shift(frames, motion.shifts)


    def physical_backprojections(
        self,
        signed_residual: torch.Tensor,
        motion: MotionParams,
        psf_params: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Approximate each A_t^T residual in the reference coordinate system."""
        b, t, c, _, _ = signed_residual.shape
        kernel = self.forward_model.get_kernel(c, signed_residual.dtype, signed_residual.device, psf_params)
        backprojected = []
        for idx in range(t):
            blurred_residual = dynamic_depthwise_psf_convolution(signed_residual[:, idx], kernel)
            frame_motion = MotionParams(
                shifts=motion.shifts[:, idx:idx + 1],
                angles=motion.angles[:, idx:idx + 1] if motion.angles is not None else None,
                scales=motion.scales[:, idx:idx + 1] if motion.scales is not None else None,
            )
            backprojected.append(self.align_with_motion(blurred_residual.unsqueeze(1), frame_motion)[:, 0])
        stacked = torch.stack(backprojected, dim=1)
        return stacked.clamp(-1.0, 1.0)

    def physical_backprojection(
        self,
        signed_residual: torch.Tensor,
        motion: MotionParams,
        alpha: torch.Tensor,
        psf_params: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        stacked = self.physical_backprojections(signed_residual, motion, psf_params)
        b, t = alpha.shape
        weights = alpha.view(b, t, 1, 1, 1)
        guidance = (weights * stacked).sum(dim=1)
        return guidance.clamp(-1.0, 1.0)

    def _forward_reconstruction_domain_fusion(
        self,
        frames: torch.Tensor,
        motion: MotionParams,
        psf_params: dict[str, torch.Tensor] | None,
        squeeze_batch: bool,
    ) -> dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        per_frame = self.init_net(frames.reshape(b * t, c, h, w)).clamp(
            self.config.clamp_min, self.config.clamp_max
        ).view(b, t, c, h, w)
        aligned_candidates = self.align_with_motion(per_frame, motion)
        fusion_reconstruction, fusion_weights, fixed_reconstruction = self.reconstruction_fusion(aligned_candidates)
        center = aligned_candidates[:, self.config.reference_index]
        if self.config.use_edge_refinement_expert:
            reconstruction, edge_mask, edge_residual, applied_edge_residual = self.edge_refinement_expert(
                fusion_reconstruction, center, aligned_candidates, fusion_weights
            )
            reconstruction_history = torch.stack([center, fusion_reconstruction, reconstruction])
        else:
            reconstruction = fusion_reconstruction
            edge_mask = reconstruction.new_zeros((b, 1, h, w))
            edge_residual = reconstruction.new_zeros((b, c, h, w))
            applied_edge_residual = reconstruction.new_zeros((b, c, h, w))
            reconstruction_history = torch.stack([center, reconstruction])
        aligned_raw = self.align_with_motion(frames, motion)
        fused_observation = (fusion_weights * aligned_raw).sum(dim=1)
        global_weights = fusion_weights.mean(dim=(-1, -2)).squeeze(2)
        proposals = aligned_candidates - center.unsqueeze(1)
        continuous_offsets = frames.new_zeros(b, t, 5, 2, h, w)
        continuous_kernel_weights = frames.new_full((b, t, 5, h, w), 1.0 / 5.0)
        out = {
            'reconstruction': reconstruction,
            'initial_reconstruction': center,
            'fusion_reconstruction': fusion_reconstruction,
            'fixed_fusion_reconstruction': fixed_reconstruction,
            'aligned_candidate_reconstructions': aligned_candidates,
            'fusion_weights': fusion_weights,
            'fused_observation': fused_observation,
            'motion_shifts': motion.shifts,
            'motion_angles': motion.angles if motion.angles is not None else motion.shifts[..., 0] * 0.0,
            'motion_scales': motion.scales if motion.scales is not None else motion.shifts[..., 0] * 0.0 + 1.0,
            'motion_weights': motion.reliability,
            'physical_alpha': global_weights,
            'loss_history': reconstruction.new_zeros(1),
            'alpha_history': global_weights.unsqueeze(0),
            'residual_history': reconstruction.new_zeros(1, b, t),
            'step_sizes': self.get_step_sizes().to(frames).detach(),
            'reconstruction_history': reconstruction_history,
            'local_weight_history': fusion_weights.unsqueeze(0),
            'expert_proposal_history': proposals.unsqueeze(0),
            'edge_refinement_mask': edge_mask,
            'edge_refinement_residual': edge_residual,
            'applied_edge_refinement': applied_edge_residual,
            'continuous_offsets': continuous_offsets,
            'continuous_kernel_weights': continuous_kernel_weights,
        }
        if psf_params is not None:
            out['psf_sigma_parallel'] = psf_params['sigma_parallel']
            out['psf_sigma_perp'] = psf_params['sigma_perp']
            out['psf_theta'] = psf_params['theta']
            out['psf_params'] = psf_params
        if squeeze_batch:
            squeezed = {}
            history_keys = {
                'loss_history', 'alpha_history', 'residual_history', 'step_sizes', 'psf_params',
                'local_weight_history', 'expert_proposal_history', 'reconstruction_history',
            }
            for key, value in out.items():
                if key in {'alpha_history', 'residual_history', 'local_weight_history', 'expert_proposal_history', 'reconstruction_history'}:
                    squeezed[key] = value[:, 0]
                elif torch.is_tensor(value) and value.dim() > 0 and key not in history_keys:
                    squeezed[key] = value[0]
                else:
                    squeezed[key] = value
            out = squeezed
        return out

    def forward(
        self,
        frames: torch.Tensor,
        gt: torch.Tensor | None = None,
        motion_override: MotionParams | None = None,
    ) -> dict[str, torch.Tensor]:
        squeeze_batch = False
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
            squeeze_batch = True
        if frames.dim() != 5:
            raise ValueError('frames must have shape [T,C,H,W] or [B,T,C,H,W]')

        if motion_override is None:
            motion_result = self.motion_estimator(frames)
            motion = MotionParams(
                shifts=motion_result.shifts,
                reliability=motion_result.weights,
                angles=getattr(motion_result, 'angles', None),
                scales=getattr(motion_result, 'scales', None),
            )
        else:
            motion = motion_override
        psf_params = self.forward_model.predict_psf(frames)
        if self.config.use_reconstruction_domain_fusion:
            return self._forward_reconstruction_domain_fusion(frames, motion, psf_params, squeeze_batch)
        reference = frames[:, self.config.reference_index]
        latent = self.init_net(reference).clamp(self.config.clamp_min, self.config.clamp_max)
        initial_reconstruction = latent.detach()
        if not latent.requires_grad:
            latent = latent.detach().requires_grad_(True)

        aligned_frames = self.align_with_motion(frames, motion)
        if self.config.use_continuous_complementarity:
            raw_features = self.feature_encoder(frames)
            complementary_features, continuous_offsets, continuous_kernel_weights = self.complementary_sampler(
                raw_features, motion.shifts, motion.angles, motion.scales
            )
        else:
            complementary_features = self.feature_encoder(aligned_frames)
            continuous_offsets = frames.new_zeros(
                frames.shape[0], frames.shape[1], 5, 2, frames.shape[-2], frames.shape[-1]
            )
            continuous_kernel_weights = frames.new_full(
                (frames.shape[0], frames.shape[1], 5, frames.shape[-2], frames.shape[-1]), 1.0 / 5.0
            )
        if self.config.bypass_reconstruction:
            uniform_alpha = torch.full(
                (frames.shape[0], frames.shape[1]),
                1.0 / float(frames.shape[1]),
                device=frames.device,
                dtype=frames.dtype,
            )
            alpha_view = uniform_alpha.view(uniform_alpha.shape[0], uniform_alpha.shape[1], 1, 1, 1)
            fused_observation = (alpha_view * aligned_frames).sum(dim=1)
            step_sizes = self.get_step_sizes().to(device=frames.device, dtype=frames.dtype)
            out = {
                'reconstruction': initial_reconstruction,
                'initial_reconstruction': initial_reconstruction,
                'fused_observation': fused_observation,
                'motion_shifts': motion.shifts,
                'motion_angles': motion.angles if motion.angles is not None else motion.shifts[..., 0] * 0.0,
                'motion_scales': motion.scales if motion.scales is not None else motion.shifts[..., 0] * 0.0 + 1.0,
                'motion_weights': motion.reliability,
                'physical_alpha': uniform_alpha,
                'loss_history': torch.empty(0, device=frames.device, dtype=frames.dtype),
                'alpha_history': torch.empty(0, device=frames.device, dtype=frames.dtype),
                'residual_history': torch.empty(0, device=frames.device, dtype=frames.dtype),
                'step_sizes': step_sizes.detach(),
                'reconstruction_history': initial_reconstruction.unsqueeze(0),
                'continuous_offsets': continuous_offsets,
                'continuous_kernel_weights': continuous_kernel_weights,
            }
            if psf_params is not None:
                out['psf_sigma_parallel'] = psf_params['sigma_parallel']
                out['psf_sigma_perp'] = psf_params['sigma_perp']
                out['psf_theta'] = psf_params['theta']
                out['psf_params'] = psf_params
            if squeeze_batch:
                keep = {
                    'loss_history', 'alpha_history', 'residual_history', 'step_sizes', 'psf_params',
                    'local_weight_history', 'expert_proposal_history',
                }
                out = {key: value[0] if torch.is_tensor(value) and value.dim() > 0 and key not in keep else value for key, value in out.items()}
            return out

        history_loss = []
        history_alpha = []
        history_residual = []
        history_reconstruction = [initial_reconstruction.detach()]
        history_local_weights = []
        history_expert_proposals = []
        step_sizes = self.get_step_sizes().to(device=frames.device, dtype=frames.dtype)
        final_predictions = None
        final_alpha = None

        for idx in range(self.config.num_iters):
            predictions = self.forward_model(latent, motion, frames=frames, psf_params=psf_params)
            signed_residual = predictions - frames
            residual_map = self.charbonnier(signed_residual)
            residual = residual_map.mean(dim=(-3, -2, -1))
            alpha = self.reliability_weights(residual, motion.reliability)

            if self.config.use_physical_domain:
                frame_backprojections = self.physical_backprojections(signed_residual, motion, psf_params)
                data_loss = (alpha.detach() * residual).sum(dim=1).mean()
            else:
                frame_backprojections = signed_residual.new_zeros(signed_residual.shape)
                data_loss = latent.sum() * 0.0
            if gt is not None and self.config.gt_weight > 0:
                data_loss = data_loss + self.config.gt_weight * (latent - gt).abs().mean()

            if self.config.use_physical_domain and self.config.use_physical_gradient_step:
                grad = torch.autograd.grad(
                    data_loss,
                    latent,
                    create_graph=self.config.create_graph_update,
                    retain_graph=True,
                )[0]
                z = latent - step_sizes[idx] * grad
                z = z.clamp(self.config.clamp_min, self.config.clamp_max)
            else:
                z = latent
            if self.config.use_dual_experts and (self.config.use_feature_domain or self.config.use_physical_domain):
                expert_features = complementary_features if self.config.use_feature_domain else torch.zeros_like(complementary_features)
                delta, local_weights, expert_proposals = self.expert_blocks[idx](
                    z,
                    expert_features,
                    frame_backprojections,
                    alpha.detach(),
                    self.config.local_reliability_temperature,
                    self.config.use_local_reliability,
                    self.config.reference_index,
                )
            elif self.config.use_feature_domain or self.config.use_physical_domain:
                alpha_view = alpha.view(alpha.shape[0], alpha.shape[1], 1, 1, 1)
                fused_feature = (alpha_view * complementary_features).sum(dim=1)
                physical_guidance = (alpha_view * frame_backprojections).sum(dim=1)
                delta = self.update_blocks[idx](z, fused_feature, physical_guidance)
                local_weights = alpha_view.expand(-1, -1, 1, z.shape[-2], z.shape[-1])
                expert_proposals = signed_residual.new_zeros(signed_residual.shape)
            else:
                delta = torch.zeros_like(z)
                local_weights = alpha.view(alpha.shape[0], alpha.shape[1], 1, 1, 1).expand(
                    -1, -1, 1, z.shape[-2], z.shape[-1]
                )
                expert_proposals = signed_residual.new_zeros(signed_residual.shape)
            iteration_scale = self.config.iteration_decay ** idx
            latent = (z + iteration_scale * delta).clamp(self.config.clamp_min, self.config.clamp_max)

            history_loss.append(data_loss.detach())
            history_alpha.append(alpha.detach())
            history_residual.append(residual.detach())
            # Keep the graph so training can supervise every unfolding round.
            history_reconstruction.append(latent)
            history_local_weights.append(local_weights.detach())
            history_expert_proposals.append(expert_proposals.detach())
            final_predictions = predictions
            final_alpha = alpha

        if final_predictions is None or final_alpha is None:
            final_predictions = self.forward_model(latent, motion, frames=frames, psf_params=psf_params)
            final_residual = self.charbonnier(final_predictions - frames).mean(dim=(-3, -2, -1))
            final_alpha = self.reliability_weights(final_residual, motion.reliability)

        alpha_view = final_alpha.view(final_alpha.shape[0], final_alpha.shape[1], 1, 1, 1)
        fused_observation = (alpha_view * aligned_frames).sum(dim=1)
        out = {
            'reconstruction': latent,
            'initial_reconstruction': initial_reconstruction,
            'fused_observation': fused_observation,
            'motion_shifts': motion.shifts,
            'motion_angles': motion.angles if motion.angles is not None else motion.shifts[..., 0] * 0.0,
            'motion_scales': motion.scales if motion.scales is not None else motion.shifts[..., 0] * 0.0 + 1.0,
            'motion_weights': motion.reliability,
            'physical_alpha': final_alpha,
            'loss_history': torch.stack(history_loss),
            'alpha_history': torch.stack(history_alpha),
            'residual_history': torch.stack(history_residual),
            'step_sizes': step_sizes.detach(),
            'reconstruction_history': torch.stack(history_reconstruction),
            'local_weight_history': torch.stack(history_local_weights),
            'expert_proposal_history': torch.stack(history_expert_proposals),
            'continuous_offsets': continuous_offsets,
            'continuous_kernel_weights': continuous_kernel_weights,
        }
        if psf_params is not None:
            out['psf_sigma_parallel'] = psf_params['sigma_parallel']
            out['psf_sigma_perp'] = psf_params['sigma_perp']
            out['psf_theta'] = psf_params['theta']
            out['psf_params'] = psf_params
        if squeeze_batch:
            squeezed = {}
            keep = {
                'loss_history', 'alpha_history', 'residual_history', 'step_sizes', 'psf_params',
                'local_weight_history', 'expert_proposal_history',
            }
            for key, value in out.items():
                if key == 'reconstruction_history' and torch.is_tensor(value) and value.dim() == 5:
                    squeezed[key] = value[:, 0]
                elif key in {'local_weight_history', 'expert_proposal_history'} and torch.is_tensor(value):
                    squeezed[key] = value[:, 0]
                elif torch.is_tensor(value) and value.dim() > 0 and key not in keep:
                    squeezed[key] = value[0]
                else:
                    squeezed[key] = value
            out = squeezed
        return out


