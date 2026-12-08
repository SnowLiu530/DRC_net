from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


DEFAULT_NAFNET_ROOT = Path(os.environ.get('NAFNET_ROOT', 'third_party/NAFNet'))
DEFAULT_CHECKPOINT = Path(os.environ.get('NAFNET_CHECKPOINT', 'checkpoints/nafnet_initializer.pth'))


class NAFNetInitializer(nn.Module):
    # Adapter that lets a trained NAFNet provide X0 for the physics pipeline.

    def __init__(self, model: nn.Module | None = None, freeze: bool = True) -> None:
        super().__init__()
        self.model = model
        self.freeze = freeze
        if self.model is not None and freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)

    def forward(self, reference_frame: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            return reference_frame.clone()

        original_channels = reference_frame.shape[1]
        net_input = self._adapt_input_channels(reference_frame)
        if self.freeze:
            with torch.no_grad():
                output = self.model(net_input)
        else:
            output = self.model(net_input)
        return self._adapt_output_channels(output, original_channels)

    @staticmethod
    def _adapt_input_channels(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3:
            return x
        if x.shape[1] == 1:
            return x.repeat(1, 3, 1, 1)
        raise ValueError(f'NAFNet initializer expects 1 or 3 channels, got {x.shape[1]}')

    @staticmethod
    def _adapt_output_channels(x: torch.Tensor, original_channels: int) -> torch.Tensor:
        if original_channels == x.shape[1]:
            return x
        if original_channels == 1 and x.shape[1] == 3:
            return x.mean(dim=1, keepdim=True)
        return x


def build_checkerboard_nafnet(nafnet_root: str | Path = DEFAULT_NAFNET_ROOT) -> nn.Module:
    # Build the same NAFNetLocal structure used by NAFNet-Checkerboard-width32.
    nafnet_root = Path(nafnet_root)
    root_str = str(nafnet_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from basicsr.models.archs.NAFNet_arch import NAFNetLocal

    return NAFNetLocal(
        img_channel=3,
        width=32,
        enc_blk_nums=[1, 1, 1, 28],
        middle_blk_num=1,
        dec_blk_nums=[1, 1, 1, 1],
        train_size=(1, 3, 256, 256),
    )


def load_checkerboard_nafnet(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    nafnet_root: str | Path = DEFAULT_NAFNET_ROOT,
    map_location: str | torch.device = 'cpu',
    strict: bool = True,
) -> nn.Module:
    model = build_checkerboard_nafnet(nafnet_root)
    checkpoint_data = torch.load(str(checkpoint), map_location=map_location)
    state_dict = _extract_state_dict(checkpoint_data)
    state_dict = _strip_state_prefixes(state_dict)
    model.load_state_dict(state_dict, strict=strict)
    return model


def load_checkerboard_nafnet_initializer(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    nafnet_root: str | Path = DEFAULT_NAFNET_ROOT,
    device: str | torch.device = 'cuda',
    freeze: bool = True,
    strict: bool = True,
) -> NAFNetInitializer:
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'
    model = load_checkerboard_nafnet(
        checkpoint=checkpoint,
        nafnet_root=nafnet_root,
        map_location=device,
        strict=strict,
    ).to(device)
    return NAFNetInitializer(model=model, freeze=freeze)


def _extract_state_dict(checkpoint_data: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_data, dict):
        for key in ('params_ema', 'params', 'state_dict', 'net', 'network_g', 'model'):
            value = checkpoint_data.get(key)
            if isinstance(value, dict):
                return value
        if all(torch.is_tensor(v) for v in checkpoint_data.values()):
            return checkpoint_data
    raise ValueError('Cannot find a model state_dict in the checkpoint.')


def _strip_state_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ('module.', 'net_g.', 'network_g.', 'model.'):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned
