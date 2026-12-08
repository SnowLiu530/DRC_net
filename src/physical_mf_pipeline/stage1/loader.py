from __future__ import annotations

from pathlib import Path

import torch

from .iterative_reconstruction import Stage1IterativeReconstructor, Stage1ReconstructionConfig
from ..nafnet_adapter import load_checkerboard_nafnet_initializer


def load_stage1(checkpoint, nafnet_checkpoint, nafnet_root, device='cuda'):
    device = torch.device(device)
    payload = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    saved_config = dict(payload['config'].__dict__)
    allowed = Stage1ReconstructionConfig.__dataclass_fields__
    unexpected_config = sorted(set(saved_config) - set(allowed))
    if unexpected_config:
        raise RuntimeError(f'checkpoint contains non-Stage-1 config fields: {unexpected_config}')
    config = Stage1ReconstructionConfig(**saved_config)
    init_net = load_checkerboard_nafnet_initializer(
        checkpoint=nafnet_checkpoint,
        nafnet_root=nafnet_root,
        device=device,
        freeze=True,
        strict=True,
    )
    model = Stage1IterativeReconstructor(init_net=init_net, config=config).to(device)
    result = model.load_state_dict(payload['model'], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f'non-exact Stage-1 load: {result}')
    return model.eval(), payload
