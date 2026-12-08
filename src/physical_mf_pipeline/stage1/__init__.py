"""Recovered paper-era DRC-Net Stage-1 implementation.

This package is deliberately isolated from the evolving main pipeline.  Its
module graph matches the parameter contract stored in the paper Stage-1
checkpoint and must remain free of later complementarity/expert modules.
"""

from .iterative_reconstruction import Stage1IterativeReconstructor, Stage1ReconstructionConfig
from .loader import load_stage1

__all__ = [
    'Stage1IterativeReconstructor',
    'Stage1ReconstructionConfig',
    'load_stage1',
]
