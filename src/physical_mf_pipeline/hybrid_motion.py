from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .motion import PhaseCorrelationEstimator
from .rigid_trajectory_regressor import RigidTrajectoryRegressor


@dataclass
class HybridMotionResult:
    shifts: torch.Tensor
    weights: torch.Tensor
    angles: torch.Tensor
    scales: torch.Tensor
    relative_shifts: torch.Tensor
    relative_angles: torch.Tensor


class PCSERelativeRigidMotion(nn.Module):
    """PCSE background motion plus a learned mask-free relative rigid trajectory."""

    def __init__(self, trajectory: RigidTrajectoryRegressor, gain: float = 0.25, reference_index: int = 2):
        super().__init__()
        self.trajectory = trajectory
        self.gain = float(gain)
        self.pcse = PhaseCorrelationEstimator(reference_index=reference_index)

    @staticmethod
    def _canonicalize(frames: torch.Tensor):
        portrait = frames.shape[-2] > frames.shape[-1]
        return (torch.rot90(frames, k=1, dims=(-2, -1)) if portrait else frames), portrait

    @staticmethod
    def _restore_vectors(shifts: torch.Tensor, portrait: bool):
        return torch.stack([-shifts[..., 1], shifts[..., 0]], dim=-1) if portrait else shifts

    def forward(self, frames: torch.Tensor, trajectory_frames: torch.Tensor | None = None) -> HybridMotionResult:
        source = frames if trajectory_frames is None else trajectory_frames
        canonical, portrait = self._canonicalize(source)
        relative = self.trajectory(canonical)
        relative_shifts = self._restore_vectors(relative.relative_shifts, portrait)
        pcse = self.pcse(frames)
        return HybridMotionResult(
            shifts=pcse.shifts + self.gain * relative_shifts,
            weights=pcse.weights,
            angles=self.gain * relative.relative_angles,
            scales=torch.ones_like(relative.relative_angles),
            relative_shifts=relative_shifts,
            relative_angles=relative.relative_angles,
        )


def load_pcse_relative_rigid_motion(checkpoint: str | Path, device='cuda', gain: float = 0.25):
    device = torch.device(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    trajectory = RigidTrajectoryRegressor(**payload['model_config']).to(device)
    trajectory.load_state_dict(payload['model'], strict=True); trajectory.eval()
    return PCSERelativeRigidMotion(trajectory, gain=gain).to(device).eval()
