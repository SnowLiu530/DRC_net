from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .loader import load_stage1
from ..train_physical_pipeline import CheckerboardSequenceDataset


class Stage1CheckerboardSequenceDataset(CheckerboardSequenceDataset):
    """Dataset behavior recovered from the 2026-08-27 CPython bytecode."""

    def __getitem__(self, index):
        lq_dir, hq_dir, name = self.samples[index]
        lq_paths = self._image_paths(lq_dir)
        hq_paths = self._image_paths(hq_dir)
        if not lq_paths or not hq_paths:
            raise FileNotFoundError(f'Missing LQ/HQ images in {name}')
        frame_list = [self._read_image(path) for path in lq_paths]
        gt = self._read_image(hq_paths[min(self.reference_index, len(hq_paths) - 1)])
        frame_list, gt = self._match_common_size(frame_list, gt)
        frames = torch.stack(frame_list, dim=0)
        frames, gt = self._crop_pair(frames, gt)
        return {'frames': frames, 'gt': gt, 'name': name}

    def _crop_pair(self, frames, gt):
        if self.crop_size is None or self.crop_size <= 0:
            return frames, gt
        _, _, height, width = frames.shape
        size = min(self.crop_size, height, width)
        if self.train:
            top = random.randint(0, height - size) if height > size else 0
            left = random.randint(0, width - size) if width > size else 0
        else:
            top = max((height - size) // 2, 0)
            left = max((width - size) // 2, 0)
        return (
            frames[:, :, top:top + size, left:left + size],
            gt[:, top:top + size, left:left + size],
        )


def stage1_psnr(prediction, target):
    mse = F.mse_loss(prediction.clamp(0, 1), target.clamp(0, 1)).item()
    return -10.0 * np.log10(max(mse, 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--nafnet-checkpoint', type=Path, required=True)
    parser.add_argument('--nafnet-root', type=Path, required=True)
    parser.add_argument('--val-root', type=Path, required=True)
    parser.add_argument('--val-lq-root', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-batches', type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, payload = load_stage1(
        args.checkpoint, args.nafnet_checkpoint, args.nafnet_root, device
    )
    dataset = Stage1CheckerboardSequenceDataset(args.val_root, reference_index=2, crop_size=256, train=False)
    if args.val_lq_root is not None:
        lq_dirs = {path.name: path for path in args.val_lq_root.iterdir() if path.is_dir()}
        remapped = []
        missing = []
        for _, hq_dir, name in dataset.samples:
            if name not in lq_dirs:
                missing.append(name)
            else:
                remapped.append((lq_dirs[name], hq_dir, name))
        if missing:
            raise FileNotFoundError(f'missing {len(missing)} Stage-1 LQ sequences: {missing[:5]}')
        dataset.samples = remapped
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    values = []
    with torch.enable_grad():
        for index, batch in enumerate(loader):
            if args.max_batches and index >= args.max_batches:
                break
            frames = batch['frames'].to(device)
            target = batch['gt'].to(device)
            output = model(frames)
            values.append(float(stage1_psnr(output['reconstruction'].detach(), target)))
    summary = {
        'count': len(values),
        'recovered_psnr': float(np.mean(values)),
        'checkpoint_best_val_psnr': float(payload['best_val_psnr']),
        'difference_db': float(np.mean(values) - payload['best_val_psnr']),
        'checkpoint_step': int(payload['step']),
        'strict_load': True,
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
