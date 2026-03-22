"""
BiFlow-SignViP Training Pipelines

Three-stage training:
- Stage 1: Bi-Flow Generator + Multi-Condition Encoder
- Stage 2: FSQ Autoencoder
- Stage 3: Token Translator
"""

from biflow_signvip.training.stage1_biflow import Stage1Trainer, Stage1Config
from biflow_signvip.training.stage2_fsq import Stage2Trainer, Stage2Config
from biflow_signvip.training.stage3_translator import Stage3Trainer, Stage3Config
from biflow_signvip.training.base_trainer import BaseTrainer

__all__ = [
    "Stage1Trainer",
    "Stage1Config",
    "Stage2Trainer",
    "Stage2Config",
    "Stage3Trainer",
    "Stage3Config",
    "BaseTrainer",
]
