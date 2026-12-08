from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PhaseCorrelationResult:
    shifts: torch.Tensor
    weights: torch.Tensor
    correlation: torch.Tensor
    peak_values: torch.Tensor
    peak_to_sidelobe: torch.Tensor


class PhaseCorrelationEstimator:
    """Estimate frame translations against a reference frame with phase correlation.

    Input tensors use shape [T, C, H, W] or [B, T, C, H, W]. Returned shifts are
    (dx, dy), measured as the translation that maps the reference frame to frame t.
    """

    def __init__(
        self,
        reference_index: int = 2,
        eps: float = 1e-8,
        temperature: float = 0.25,
        sidelobe_radius: int = 3,
        subpixel: bool = True,
    ) -> None:
        self.reference_index = reference_index
        self.eps = eps
        self.temperature = temperature
        self.sidelobe_radius = sidelobe_radius
        self.subpixel = subpixel
        self.fft_device = torch.device('cpu')

    def __call__(self, frames: torch.Tensor) -> PhaseCorrelationResult:
        output_device = frames.device
        frames = frames.detach().to(device=self.fft_device, dtype=torch.float32).contiguous()

        squeeze_batch = False
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
            squeeze_batch = True
        if frames.dim() != 5:
            raise ValueError("frames must have shape [T,C,H,W] or [B,T,C,H,W]")

        b, t, c, h, w = frames.shape
        ref_idx = self.reference_index if self.reference_index >= 0 else t + self.reference_index
        if not 0 <= ref_idx < t:
            raise ValueError(f"reference_index {self.reference_index} is outside T={t}")

        gray = frames.mean(dim=2)
        reference = gray[:, ref_idx]
        ref_fft = torch.fft.fft2(reference, dim=(-2, -1))

        correlations = []
        shifts = []
        peak_values = []
        psr_values = []
        for idx in range(t):
            cur_fft = torch.fft.fft2(gray[:, idx], dim=(-2, -1))
            cross_power = ref_fft * cur_fft.conj()
            cross_power = cross_power / (cross_power.abs() + self.eps)
            corr = torch.fft.ifft2(cross_power, dim=(-2, -1)).real
            corr = torch.fft.fftshift(corr, dim=(-2, -1))

            shift, peak, psr = self._decode_correlation(corr)
            correlations.append(corr)
            shifts.append(shift)
            peak_values.append(peak)
            psr_values.append(psr)

        correlation = torch.stack(correlations, dim=1)
        shifts_t = torch.stack(shifts, dim=1)
        peak_t = torch.stack(peak_values, dim=1)
        psr_t = torch.stack(psr_values, dim=1)
        psr_std = psr_t.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
        psr_norm = (psr_t - psr_t.mean(dim=1, keepdim=True)) / psr_std
        weights = 0.2 + 0.8 * torch.sigmoid(psr_norm)
        weights[:, ref_idx] = 1.0

        if squeeze_batch:
            return PhaseCorrelationResult(
                shifts=shifts_t[0].to(output_device),
                weights=weights[0].to(output_device),
                correlation=correlation[0].to(output_device),
                peak_values=peak_t[0].to(output_device),
                peak_to_sidelobe=psr_t[0].to(output_device),
            )
        return PhaseCorrelationResult(shifts_t.to(output_device), weights.to(output_device), correlation.to(output_device), peak_t.to(output_device), psr_t.to(output_device))

    def _decode_correlation(self, corr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, w = corr.shape
        flat = corr.flatten(1)
        peak, peak_idx = flat.max(dim=1)
        py = torch.div(peak_idx, w, rounding_mode="floor")
        px = peak_idx % w

        dy = py.to(corr.dtype) - h // 2
        dx = px.to(corr.dtype) - w // 2
        if self.subpixel:
            dx, dy = self._parabolic_subpixel(corr, px, py, dx, dy)

        sidelobe = self._sidelobe_stats(corr, px, py)
        psr = (peak - sidelobe["mean"]) / (sidelobe["std"] + self.eps)
        shift = torch.stack([dx, dy], dim=-1)
        return shift, peak, psr

    def _parabolic_subpixel(
        self, corr: torch.Tensor, px: torch.Tensor, py: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, w = corr.shape
        rows = torch.arange(b, device=corr.device)
        x0 = px
        xm = (px - 1).clamp_min(0)
        xp = (px + 1).clamp_max(w - 1)
        y0 = py
        ym = (py - 1).clamp_min(0)
        yp = (py + 1).clamp_max(h - 1)

        center = corr[rows, y0, x0]
        left = corr[rows, y0, xm]
        right = corr[rows, y0, xp]
        up = corr[rows, ym, x0]
        down = corr[rows, yp, x0]

        denom_x = (left - 2.0 * center + right).clamp(min=-1e6, max=-self.eps)
        denom_y = (up - 2.0 * center + down).clamp(min=-1e6, max=-self.eps)
        off_x = 0.5 * (left - right) / denom_x
        off_y = 0.5 * (up - down) / denom_y
        return dx + off_x.clamp(-0.5, 0.5), dy + off_y.clamp(-0.5, 0.5)

    def _sidelobe_stats(self, corr: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> dict[str, torch.Tensor]:
        b, h, w = corr.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=corr.device),
            torch.arange(w, device=corr.device),
            indexing="ij",
        )
        masks = []
        radius = self.sidelobe_radius
        for i in range(b):
            near_peak = (xx - px[i]).abs() <= radius
            near_peak = near_peak & ((yy - py[i]).abs() <= radius)
            masks.append(~near_peak)
        mask = torch.stack(masks, dim=0)
        values = corr[mask].view(b, -1)
        return {"mean": values.mean(dim=1), "std": values.std(dim=1, unbiased=False)}


def align_frames_by_shift(frames: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Warp frames back to the reference coordinate system using estimated shifts."""
    if frames.dim() == 4:
        frames_b = frames.unsqueeze(0)
        shifts_b = shifts.unsqueeze(0)
        squeeze = True
    else:
        frames_b = frames
        shifts_b = shifts
        squeeze = False

    b, t, c, h, w = frames_b.shape
    aligned = []
    for idx in range(t):
        dx = -shifts_b[:, idx, 0]
        dy = -shifts_b[:, idx, 1]
        aligned.append(shift_image(frames_b[:, idx], dx, dy))
    out = torch.stack(aligned, dim=1)
    return out[0] if squeeze else out


def shift_image(image: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Differentiably shift [B,C,H,W] images by per-sample dx/dy in pixels."""
    b, _, h, w = image.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=image.device, dtype=image.dtype),
        torch.linspace(-1.0, 1.0, w, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
    norm_dx = 2.0 * dx.to(image.dtype).view(b, 1, 1) / max(w - 1, 1)
    norm_dy = 2.0 * dy.to(image.dtype).view(b, 1, 1) / max(h - 1, 1)
    grid[..., 0] = grid[..., 0] - norm_dx
    grid[..., 1] = grid[..., 1] - norm_dy
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)



