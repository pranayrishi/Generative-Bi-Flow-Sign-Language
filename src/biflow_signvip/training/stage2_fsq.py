"""
Stage 2 Trainer: FSQ Autoencoder

Trains the FSQ Autoencoder to compress multi-condition embeddings
into discrete tokens. Maintains original SignViP architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

from biflow_signvip.training.base_trainer import BaseTrainer, BaseTrainerConfig
from biflow_signvip.models.fsq_autoencoder import FSQAutoencoder, FSQConfig
from biflow_signvip.models.multi_condition_encoder import MultiConditionEncoder


@dataclass
class Stage2Config(BaseTrainerConfig):
    """Configuration for Stage 2 training."""
    # Model config
    fsq_config: FSQConfig = field(default_factory=FSQConfig)
    
    # Loss weights
    reconstruction_weight: float = 1.0
    
    # Training specifics
    freeze_condition_encoder: bool = True
    condition_encoder_path: Optional[str] = None
    
    # Evaluation
    compute_codebook_usage: bool = True
    usage_eval_steps: int = 1000


class Stage2Trainer(BaseTrainer):
    """
    Stage 2 Trainer for FSQ Autoencoder.
    """
    
    def __init__(
        self,
        fsq: FSQAutoencoder,
        condition_encoder: Optional[MultiConditionEncoder],
        config: Stage2Config,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
    ):
        self.fsq = fsq
        self.condition_encoder = condition_encoder
        
        # Freeze condition encoder if provided
        if condition_encoder and config.freeze_condition_encoder:
            for param in condition_encoder.parameters():
                param.requires_grad = False
        
        super().__init__(
            model=fsq,
            config=config,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )
        
        # Track codebook usage
        self.codebook_usage = torch.zeros(fsq.codebook_size)
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step for Stage 2.
        
        Expected batch keys:
        - conditions: (B, T, condition_dim) - pre-computed conditions
        OR
        - body_keypoints, left_hand, right_hand, face_keypoints for on-the-fly encoding
        """
        # Get condition embeddings
        if 'conditions' in batch:
            conditions = batch['conditions']
        elif self.condition_encoder is not None:
            with torch.no_grad():
                conditions = self.condition_encoder(
                    body_keypoints=batch['body_keypoints'],
                    left_hand=batch['left_hand'],
                    right_hand=batch['right_hand'],
                    face_keypoints=batch['face_keypoints'],
                )
        else:
            raise ValueError("Either 'conditions' in batch or condition_encoder required")
        
        # FSQ forward
        recon_conditions, indices = self.fsq(conditions, return_indices=True)
        
        # Compute loss
        total_loss, losses = self.fsq.compute_loss(conditions, recon_conditions)
        
        # Track codebook usage
        if self.config.compute_codebook_usage:
            self._update_codebook_usage(indices)
        
        return losses
    
    def _update_codebook_usage(self, indices: Tensor):
        """Track which codebook entries are being used."""
        indices_flat = indices.view(-1).cpu()
        for idx in indices_flat:
            self.codebook_usage[idx] += 1
    
    def get_codebook_usage_stats(self) -> Dict[str, float]:
        """Compute codebook usage statistics."""
        total_usage = self.codebook_usage.sum().item()
        if total_usage == 0:
            return {'usage_rate': 0.0, 'perplexity': 0.0}
        
        # Usage rate: fraction of codes used at least once
        used_codes = (self.codebook_usage > 0).sum().item()
        usage_rate = used_codes / len(self.codebook_usage)
        
        # Perplexity: exp(entropy)
        probs = self.codebook_usage / total_usage
        probs = probs[probs > 0]  # Remove zeros for log
        entropy = -(probs * torch.log(probs)).sum().item()
        perplexity = torch.exp(torch.tensor(entropy)).item()
        
        return {
            'usage_rate': usage_rate,
            'perplexity': perplexity,
            'used_codes': used_codes,
            'total_codes': len(self.codebook_usage),
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation loop for Stage 2."""
        self.model.eval()
        
        total_losses = {}
        num_batches = 0
        
        for batch in self.val_dataloader:
            batch = self._to_device(batch)
            
            if 'conditions' in batch:
                conditions = batch['conditions']
            elif self.condition_encoder is not None:
                conditions = self.condition_encoder(
                    body_keypoints=batch['body_keypoints'],
                    left_hand=batch['left_hand'],
                    right_hand=batch['right_hand'],
                    face_keypoints=batch['face_keypoints'],
                )
            else:
                continue
            
            recon_conditions = self.fsq(conditions)
            _, losses = self.fsq.compute_loss(conditions, recon_conditions)
            
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        # Add codebook usage stats
        if self.config.compute_codebook_usage:
            avg_losses.update(self.get_codebook_usage_stats())
        
        return avg_losses
    
    def train(self):
        """Main training loop with codebook usage logging."""
        self.model.train()
        
        for epoch in range(self.epoch, self.config.num_epochs):
            self.epoch = epoch
            
            for step, batch in enumerate(self.train_dataloader):
                batch = self._to_device(batch)
                
                with torch.cuda.amp.autocast(enabled=self.config.use_amp, dtype=self.amp_dtype):
                    losses = self.train_step(batch)
                
                loss = losses['total'] / self.config.gradient_accumulation_steps
                
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                    
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    
                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.optimizer.zero_grad()
                    
                    if self.scheduler:
                        self.scheduler.step()
                    
                    self.global_step += 1
                
                # Logging
                if self.global_step % self.config.log_every_n_steps == 0:
                    metrics = {
                        'train/loss': losses['total'].item(),
                        'train/lr': self.optimizer.param_groups[0]['lr'],
                    }
                    self.log(metrics)
                
                # Codebook usage logging
                if self.global_step % self.config.usage_eval_steps == 0:
                    usage_stats = self.get_codebook_usage_stats()
                    self.log({f'codebook/{k}': v for k, v in usage_stats.items()})
                
                # Validation and checkpointing
                if self.val_dataloader and self.global_step % self.config.eval_every_n_steps == 0:
                    val_metrics = self.validate()
                    self.log({f'val/{k}': v for k, v in val_metrics.items()})
                    self.model.train()
                
                if self.global_step % self.config.save_every_n_steps == 0:
                    self.save_checkpoint()
            
            self.logger.info(f'Epoch {epoch} completed')
        
        if self.wandb_run:
            import wandb
            wandb.finish()


def create_stage2_trainer(
    config: Stage2Config,
    train_dataset,
    val_dataset=None,
    condition_encoder: Optional[MultiConditionEncoder] = None,
) -> Stage2Trainer:
    """Factory function to create Stage 2 trainer."""
    fsq = FSQAutoencoder(config.fsq_config)
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    
    val_dataloader = None
    if val_dataset:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )
    
    return Stage2Trainer(
        fsq=fsq,
        condition_encoder=condition_encoder,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
    )
