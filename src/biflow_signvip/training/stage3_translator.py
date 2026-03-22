"""
Stage 3 Trainer: Token Translator

Trains the Multi-Condition Token Translator to translate text
to discrete tokens that can be decoded by FSQ.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

from biflow_signvip.training.base_trainer import BaseTrainer, BaseTrainerConfig
from biflow_signvip.models.token_translator import TokenTranslator, TokenTranslatorConfig
from biflow_signvip.models.fsq_autoencoder import FSQAutoencoder


@dataclass
class Stage3Config(BaseTrainerConfig):
    """Configuration for Stage 3 training."""
    # Model config
    translator_config: TokenTranslatorConfig = field(default_factory=TokenTranslatorConfig)
    
    # Pretrained encoder
    use_pretrained_encoder: bool = False
    pretrained_encoder_name: str = "bert-base-uncased"
    freeze_encoder: bool = False
    
    # Loss
    label_smoothing: float = 0.1
    
    # Teacher forcing
    teacher_forcing_ratio: float = 1.0
    teacher_forcing_decay: float = 0.0  # Decay per epoch
    
    # Frozen components
    fsq_path: Optional[str] = None
    freeze_fsq: bool = True
    
    # Generation evaluation
    eval_generation: bool = True
    generation_max_length: int = 256
    generation_temperature: float = 1.0
    generation_num_beams: int = 1


class Stage3Trainer(BaseTrainer):
    """
    Stage 3 Trainer for Token Translator.
    """
    
    def __init__(
        self,
        translator: TokenTranslator,
        config: Stage3Config,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
        fsq: Optional[FSQAutoencoder] = None,
    ):
        self.translator = translator
        self.fsq = fsq
        
        # Freeze FSQ if provided
        if fsq and config.freeze_fsq:
            for param in fsq.parameters():
                param.requires_grad = False
        
        super().__init__(
            model=translator,
            config=config,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )
        
        self.teacher_forcing_ratio = config.teacher_forcing_ratio
    
    def get_teacher_forcing_ratio(self) -> float:
        """Get current teacher forcing ratio with decay."""
        decay = self.config.teacher_forcing_decay * self.epoch
        return max(0.0, self.config.teacher_forcing_ratio - decay)
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step for Stage 3.
        
        Expected batch keys:
        - input_ids: Text token IDs (B, S)
        - target_ids: Target condition token IDs (B, T)
        - input_attention_mask: Optional (B, S)
        - target_attention_mask: Optional (B, T)
        """
        input_ids = batch['input_ids']
        target_ids = batch['target_ids']
        input_mask = batch.get('input_attention_mask')
        target_mask = batch.get('target_attention_mask')
        
        # Teacher forcing: use ground truth as input
        # Shift target for decoder input (remove last token)
        decoder_input = target_ids[:, :-1]
        decoder_target = target_ids[:, 1:]
        
        if target_mask is not None:
            target_mask = target_mask[:, :-1]
        
        # Forward pass
        logits = self.translator(
            input_ids=input_ids,
            target_ids=decoder_input,
            input_attention_mask=input_mask,
            target_attention_mask=target_mask,
        )
        
        # Compute loss
        loss, losses = self.translator.compute_loss(
            logits=logits,
            targets=decoder_target,
            mask=target_mask,
        )
        
        return losses
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation loop for Stage 3."""
        self.model.eval()
        
        total_losses = {}
        total_accuracy = 0
        num_batches = 0
        
        for batch in self.val_dataloader:
            batch = self._to_device(batch)
            
            input_ids = batch['input_ids']
            target_ids = batch['target_ids']
            input_mask = batch.get('input_attention_mask')
            target_mask = batch.get('target_attention_mask')
            
            decoder_input = target_ids[:, :-1]
            decoder_target = target_ids[:, 1:]
            
            logits = self.translator(
                input_ids=input_ids,
                target_ids=decoder_input,
                input_attention_mask=input_mask,
            )
            
            _, losses = self.translator.compute_loss(logits, decoder_target)
            
            for k, v in losses.items():
                if torch.is_tensor(v):
                    total_losses[k] = total_losses.get(k, 0) + v.item()
                else:
                    total_losses[k] = total_losses.get(k, 0) + v
            num_batches += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        # Generation evaluation on subset
        if self.config.eval_generation and num_batches > 0:
            gen_metrics = self._evaluate_generation(batch)
            avg_losses.update(gen_metrics)
        
        return avg_losses
    
    @torch.no_grad()
    def _evaluate_generation(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Evaluate generation quality on a batch."""
        input_ids = batch['input_ids']
        target_ids = batch['target_ids']
        input_mask = batch.get('input_attention_mask')
        
        # Generate
        generated = self.translator.generate(
            input_ids=input_ids,
            input_attention_mask=input_mask,
            max_length=self.config.generation_max_length,
            temperature=self.config.generation_temperature,
            num_beams=self.config.generation_num_beams,
        )
        
        # Compute metrics
        # Exact match accuracy
        min_len = min(generated.shape[1], target_ids.shape[1])
        exact_match = (generated[:, :min_len] == target_ids[:, :min_len]).float().mean()
        
        # Token-level accuracy (ignoring padding)
        pad_id = self.config.translator_config.pad_token_id
        valid_mask = target_ids[:, :min_len] != pad_id
        token_accuracy = (
            (generated[:, :min_len] == target_ids[:, :min_len]) & valid_mask
        ).sum() / valid_mask.sum()
        
        return {
            'gen_exact_match': exact_match.item(),
            'gen_token_accuracy': token_accuracy.item(),
            'gen_length': generated.shape[1],
        }


def create_stage3_trainer(
    config: Stage3Config,
    train_dataset,
    val_dataset=None,
    fsq: Optional[FSQAutoencoder] = None,
) -> Stage3Trainer:
    """Factory function to create Stage 3 trainer."""
    # Create translator
    if config.use_pretrained_encoder:
        from biflow_signvip.models.token_translator import TokenTranslatorWithPretrained
        translator = TokenTranslatorWithPretrained(
            config=config.translator_config,
            pretrained_encoder=config.pretrained_encoder_name,
            freeze_encoder=config.freeze_encoder,
        )
    else:
        translator = TokenTranslator(config.translator_config)
    
    # Load FSQ if path provided
    if fsq is None and config.fsq_path:
        checkpoint = torch.load(config.fsq_path)
        from biflow_signvip.models.fsq_autoencoder import FSQConfig
        fsq_config = checkpoint.get('config', FSQConfig())
        fsq = FSQAutoencoder(fsq_config)
        fsq.load_state_dict(checkpoint['model_state_dict'])
    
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
    
    return Stage3Trainer(
        translator=translator,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        fsq=fsq,
    )
