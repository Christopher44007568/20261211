"""Deterministic hard box mining for object-detection training batches."""

from .engine import ExhaustivePairFilter, SweepPairFilter
from .losses import bce_with_logits, smooth_l1_box_loss
from .miner import HardBoxMiner, mine
from .model import (
    Box,
    BoxMatch,
    Candidate,
    GroundTruth,
    ImageRecord,
    MiningConfig,
    MiningResult,
    MiningStats,
    SelectedBox,
    TrainingBatch,
)

__all__ = [
    "Box",
    "BoxMatch",
    "Candidate",
    "ExhaustivePairFilter",
    "GroundTruth",
    "HardBoxMiner",
    "ImageRecord",
    "MiningConfig",
    "MiningResult",
    "MiningStats",
    "SelectedBox",
    "SweepPairFilter",
    "TrainingBatch",
    "bce_with_logits",
    "mine",
    "smooth_l1_box_loss",
]

__version__ = "0.1.0"
