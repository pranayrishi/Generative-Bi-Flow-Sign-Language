"""
BiFlow-SignViP: Generative Video Bi-Flow for Sign Language Production

A sophisticated experimental framework that replaces the Sign Video Diffusion Model
in SignViP with the Generative Video Bi-flow approach (Liu & Ritschel, 2025).
"""

__version__ = "1.0.0"
__author__ = "BiFlow-SignViP Team"

from biflow_signvip.models import (
    BiFlowODE,
    MultiConditionEncoder,
    FSQAutoencoder,
    TokenTranslator,
    BiFlowSignViP,
)
from biflow_signvip.training import (
    Stage1Trainer,
    Stage2Trainer,
    Stage3Trainer,
)
from biflow_signvip.inference import BiFlowInference
from biflow_signvip.evaluation import EvaluationSuite

__all__ = [
    "BiFlowODE",
    "MultiConditionEncoder",
    "FSQAutoencoder",
    "TokenTranslator",
    "BiFlowSignViP",
    "Stage1Trainer",
    "Stage2Trainer",
    "Stage3Trainer",
    "BiFlowInference",
    "EvaluationSuite",
]
