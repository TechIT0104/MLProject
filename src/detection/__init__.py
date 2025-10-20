"""
Detection module for text detection in images.

Provides implementations of:
- DBNet (Differentiable Binarization Network)
- CRAFT (Character Region Awareness For Text)
"""

from .dbnet_cli import DBNet, DBNetPredictor
from .craft_wrapper import CRAFT, CRAFTPredictor

__all__ = [
    'DBNet',
    'DBNetPredictor',
    'CRAFT',
    'CRAFTPredictor',
]
