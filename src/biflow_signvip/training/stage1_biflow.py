"""
Stage 1 Trainer: Bi-Flow Generator + Multi-Condition Encoder

Trains the bi-flow video generator with multi-condition encoder using:
- Bilinear objective combining reconstruction and temporal consistency
- Controlled noise injection for denoising flow
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from biflow_signvip.training.base_trainer import BaseTrainer, BaseTrainerConfig
from biflow_signvip.models.biflow_ode import BiFlowODE, BiFlowConfig, BiFlowLoss
from biflow_signvip.models.multi_condition_encoder import MultiConditionEncoder, MultiConditionConfig


@dataclass
class Stage1Config(BaseTrainerConfig):
    """Configuration for Stage 1 training."""
    # Model configs
    biflow_config: BiFlowConfig = field(default_factory=BiFlowConfig)
    condition_config: MultiConditionConfig = field(default_factory=MultiConditionConfig)
    
    # Loss weights
    reconstruction_weight: float = 1.0
    temporal_weight: float = 0.5
    velocity_weight: float = 0.1
    perceptual_weight: float = 0.1
    
    # Bi-flow specific
    noise_injection_schedule: str = "constant"  # "constant", "linear", "cosine"
    initial_noise_level: float = 0.3
    final_noise_level: float = 0.1
    
    # ODE training
    ode_steps_schedule: str = "constant"  # "constant", "curriculum"
    initial_ode_steps: int = 5
    final_ode_steps: int = 10
    
    # Data augmentation
    use_augmentation: bool = True
    random_crop: bool = True
    color_jitter: float = 0.1
    horizontal_flip: float = 0.5


class Stage1Trainer(BaseTrainer):
    """
    Stage 1 Trainer for Bi-Flow Generator with Multi-Condition Encoder.
    """
    
    def __init__(
        self,
        biflow: BiFlowODE,
        condition_encoder: MultiConditionEncoder,
        config: Stage1Config,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
    ):
        # Combine models
        self.biflow = biflow
        self.condition_encoder = condition_encoder
        
        # Create combined model wrapper
        combined_model = Stage1Model(biflow, condition_encoder)
        
        super().__init__(
            model=combined_model,
            config=config,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )
        
        # Loss function
        self.loss_fn = BiFlowLoss(
            recon_weight=config.reconstruction_weight,
            temporal_weight=config.temporal_weight,
            velocity_weight=config.velocity_weight,
            perceptual_weight=config.perceptual_weight,
        )
    
    def get_noise_level(self) -> float:
        """Get current noise level based on schedule."""
        config = self.config
        
        if config.noise_injection_schedule == "constant":
            return config.initial_noise_level
        
        # Calculate progress
        if self.train_dataloader:
            total_steps = len(self.train_dataloader) * config.num_epochs
            progress = min(self.global_step / total_steps, 1.0)
        else:
            progress = 0.0
        
        if config.noise_injection_schedule == "linear":
            return config.initial_noise_level + progress * (config.final_noise_level - config.initial_noise_level)
        elif config.noise_injection_schedule == "cosine":
            import math
            return config.final_noise_level + 0.5 * (config.initial_noise_level - config.final_noise_level) * (1 + math.cos(math.pi * progress))
        
        return config.initial_noise_level
    
    def get_ode_steps(self) -> int:
        """Get current ODE steps based on schedule."""
        config = self.config
        
        if config.ode_steps_schedule == "constant":
            return config.initial_ode_steps
        
        # Curriculum learning: gradually increase steps
        if self.train_dataloader:
            total_steps = len(self.train_dataloader) * config.num_epochs
            progress = min(self.global_step / total_steps, 1.0)
        else:
            progress = 0.0
        
        return int(config.initial_ode_steps + progress * (config.final_ode_steps - config.initial_ode_steps))
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step for Stage 1.
        
        Expected batch keys:
        - frames: (B, T, C, H, W)
        - body_keypoints: (B, T, 25, 3)
        - left_hand: (B, T, 21, 3)
        - right_hand: (B, T, 21, 3)
        - face_keypoints: (B, T, 70, 3)
        """
        frames = batch['frames']
        
        # Encode conditions
        conditions = self.condition_encoder(
            body_keypoints=batch['body_keypoints'],
            left_hand=batch['left_hand'],
            right_hand=batch['right_hand'],
            face_keypoints=batch['face_keypoints'],
            mano_params=batch.get('mano_params'),
        )
        
        # Get current training parameters
        noise_level = self.get_noise_level()
        ode_steps = self.get_ode_steps()
        
        # Forward through bi-flow
        self.biflow.config.num_steps = ode_steps
        output_frames, components = self.biflow(
            frames=frames,
            condition=conditions,
            noise_level=noise_level,
            return_loss_components=True,
        )
        
        # Compute loss
        total_loss, losses = self.loss_fn(
            pred_frames=output_frames,
            target_frames=frames,
        )
        
        # Add auxiliary losses
        losses['noise_level'] = torch.tensor(noise_level)
        losses['ode_steps'] = torch.tensor(float(ode_steps))
        
        return losses
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation loop for Stage 1."""
        self.model.eval()
        
        total_losses = {}
        num_batches = 0
        
        for batch in self.val_dataloader:
            batch = self._to_device(batch)
            
            frames = batch['frames']
            conditions = self.condition_encoder(
                body_keypoints=batch['body_keypoints'],
                left_hand=batch['left_hand'],
                right_hand=batch['right_hand'],
                face_keypoints=batch['face_keypoints'],
            )
            
            output_frames = self.biflow(
                frames=frames,
                condition=conditions,
                noise_level=0.0,  # No noise during validation
            )
            
            _, losses = self.loss_fn(output_frames, frames)
            
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1
        
        return {k: v / num_batches for k, v in total_losses.items()}


class Stage1Model(nn.Module):
    """Wrapper combining BiFlow and ConditionEncoder for training."""
    
    def __init__(
        self,
        biflow: BiFlowODE,
        condition_encoder: MultiConditionEncoder,
    ):
        super().__init__()
        self.biflow = biflow
        self.condition_encoder = condition_encoder
    
    def forward(
        self,
        frames: Tensor,
        body_keypoints: Tensor,
        left_hand: Tensor,
        right_hand: Tensor,
        face_keypoints: Tensor,
        noise_level: float = 0.3,
        **kwargs,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Combined forward pass."""
        conditions = self.condition_encoder(
            body_keypoints=body_keypoints,
            left_hand=left_hand,
            right_hand=right_hand,
            face_keypoints=face_keypoints,
        )
        
        return self.biflow(
            frames=frames,
            condition=conditions,
            noise_level=noise_level,
            return_loss_components=True,
        )


def create_stage1_trainer(
    config: Stage1Config,
    train_dataset,
    val_dataset=None,
) -> Stage1Trainer:
    """Factory function to create Stage 1 trainer."""
    # Create models
    biflow = BiFlowODE(config.biflow_config)
    condition_encoder = MultiConditionEncoder(config.condition_config)
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor,
    )
    
    val_dataloader = None
    if val_dataset:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
        )
    
    return Stage1Trainer(
        biflow=biflow,
        condition_encoder=condition_encoder,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
    )
