"""
Base Trainer Class

Provides common training infrastructure for all stages.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import GradScaler, autocast
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass, field
from pathlib import Path
import os
import json
import time
import logging
from datetime import datetime

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class BaseTrainerConfig:
    """Base configuration for all trainers."""
    # Training
    batch_size: int = 16
    num_epochs: int = 100
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Optimizer
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # Scheduler
    scheduler_type: str = "cosine"  # "cosine", "linear", "constant"
    warmup_steps: int = 1000
    warmup_ratio: float = 0.0  # Alternative to warmup_steps
    
    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "float16"  # "float16" or "bfloat16"
    
    # Distributed training
    use_distributed: bool = False
    local_rank: int = -1
    world_size: int = 1
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_steps: int = 1000
    save_every_n_epochs: int = 1
    keep_last_n_checkpoints: int = 5
    
    # Logging
    log_every_n_steps: int = 100
    eval_every_n_steps: int = 500
    use_wandb: bool = True
    wandb_project: str = "biflow-signvip"
    wandb_run_name: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = False
    
    # Data
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2


class BaseTrainer:
    """
    Base trainer class with common training infrastructure.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: BaseTrainerConfig,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # Setup
        self._setup_seed()
        self._setup_device()
        self._setup_distributed()
        self._setup_amp()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_logging()
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf')
    
    def _setup_seed(self):
        """Set random seeds for reproducibility."""
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        
        if self.config.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def _setup_device(self):
        """Setup compute device."""
        if torch.cuda.is_available():
            if self.config.local_rank >= 0:
                self.device = torch.device(f'cuda:{self.config.local_rank}')
            else:
                self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        self.model = self.model.to(self.device)
    
    def _setup_distributed(self):
        """Setup distributed training if enabled."""
        self.is_main_process = True
        
        if self.config.use_distributed:
            if self.config.local_rank >= 0:
                dist.init_process_group(backend='nccl')
                self.config.world_size = dist.get_world_size()
                self.is_main_process = self.config.local_rank == 0
                
                self.model = DDP(
                    self.model,
                    device_ids=[self.config.local_rank],
                    output_device=self.config.local_rank,
                    find_unused_parameters=True,
                )
    
    def _setup_amp(self):
        """Setup automatic mixed precision."""
        self.scaler = None
        self.amp_dtype = torch.float32
        
        if self.config.use_amp and torch.cuda.is_available():
            self.scaler = GradScaler()
            if self.config.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
            else:
                self.amp_dtype = torch.float16
    
    def _setup_optimizer(self):
        """Setup optimizer."""
        # Separate weight decay for different parameter types
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'norm' in name or 'embed' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {'params': decay_params, 'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ]
        
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon,
        )
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        if self.train_dataloader is None:
            self.scheduler = None
            return
        
        total_steps = len(self.train_dataloader) * self.config.num_epochs
        total_steps = total_steps // self.config.gradient_accumulation_steps
        
        if self.config.warmup_ratio > 0:
            warmup_steps = int(total_steps * self.config.warmup_ratio)
        else:
            warmup_steps = self.config.warmup_steps
        
        if self.config.scheduler_type == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
            
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=self.config.learning_rate * 0.01,
            )
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )
        elif self.config.scheduler_type == "linear":
            from torch.optim.lr_scheduler import LinearLR
            self.scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=total_steps,
            )
        else:
            self.scheduler = None
    
    def _setup_logging(self):
        """Setup logging and experiment tracking."""
        # Create checkpoint directory
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
        )
        self.logger = logging.getLogger(__name__)
        
        # Setup wandb
        self.wandb_run = None
        if self.config.use_wandb and WANDB_AVAILABLE and self.is_main_process:
            self.wandb_run = wandb.init(
                project=self.config.wandb_project,
                name=self.config.wandb_run_name,
                tags=self.config.wandb_tags,
                config=vars(self.config),
            )
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log metrics to console and wandb."""
        step = step or self.global_step
        
        if self.is_main_process:
            # Console logging
            metrics_str = ' | '.join(f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}'
                                     for k, v in metrics.items())
            self.logger.info(f'Step {step} | {metrics_str}')
            
            # Wandb logging
            if self.wandb_run is not None:
                wandb.log(metrics, step=step)
    
    def save_checkpoint(
        self,
        path: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
    ):
        """Save training checkpoint."""
        if not self.is_main_process:
            return
        
        if path is None:
            path = self.checkpoint_dir / f'checkpoint_step_{self.global_step}.pt'
        
        # Get model state dict (handle DDP)
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        
        checkpoint = {
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'global_step': self.global_step,
            'epoch': self.epoch,
            'config': vars(self.config),
            'metrics': metrics,
        }
        
        torch.save(checkpoint, path)
        self.logger.info(f'Saved checkpoint to {path}')
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Remove old checkpoints, keeping only the most recent."""
        checkpoints = sorted(
            self.checkpoint_dir.glob('checkpoint_step_*.pt'),
            key=lambda x: int(x.stem.split('_')[-1]),
        )
        
        while len(checkpoints) > self.config.keep_last_n_checkpoints:
            oldest = checkpoints.pop(0)
            oldest.unlink()
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        # Load model state
        model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load scaler state
        if self.scaler and checkpoint['scaler_state_dict']:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # Restore training state
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        
        self.logger.info(f'Loaded checkpoint from {path} (step {self.global_step})')
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step. Override in subclasses.
        
        Args:
            batch: Training batch
        
        Returns:
            Dict of loss values
        """
        raise NotImplementedError
    
    def validate(self) -> Dict[str, float]:
        """
        Validation loop. Override in subclasses.
        
        Returns:
            Dict of validation metrics
        """
        raise NotImplementedError
    
    def train(self):
        """Main training loop."""
        self.model.train()
        
        start_time = time.time()
        
        for epoch in range(self.epoch, self.config.num_epochs):
            self.epoch = epoch
            
            if self.config.use_distributed and hasattr(self.train_dataloader.sampler, 'set_epoch'):
                self.train_dataloader.sampler.set_epoch(epoch)
            
            epoch_losses = []
            
            for step, batch in enumerate(self.train_dataloader):
                # Move batch to device
                batch = self._to_device(batch)
                
                # Forward pass with AMP
                with autocast(enabled=self.config.use_amp, dtype=self.amp_dtype):
                    losses = self.train_step(batch)
                
                loss = losses['total'] / self.config.gradient_accumulation_steps
                
                # Backward pass
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                # Gradient accumulation
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                    
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    
                    # Optimizer step
                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.optimizer.zero_grad()
                    
                    if self.scheduler:
                        self.scheduler.step()
                    
                    self.global_step += 1
                
                epoch_losses.append(losses['total'].item())
                
                # Logging
                if self.global_step % self.config.log_every_n_steps == 0:
                    metrics = {
                        'train/loss': sum(epoch_losses[-100:]) / len(epoch_losses[-100:]),
                        'train/lr': self.optimizer.param_groups[0]['lr'],
                        'train/epoch': epoch,
                    }
                    metrics.update({f'train/{k}': v.item() if torch.is_tensor(v) else v 
                                   for k, v in losses.items()})
                    self.log(metrics)
                
                # Validation
                if self.val_dataloader and self.global_step % self.config.eval_every_n_steps == 0:
                    val_metrics = self.validate()
                    self.log({f'val/{k}': v for k, v in val_metrics.items()})
                    self.model.train()
                
                # Checkpointing
                if self.global_step % self.config.save_every_n_steps == 0:
                    self.save_checkpoint()
            
            # End of epoch
            self.logger.info(f'Epoch {epoch} completed. Avg loss: {sum(epoch_losses) / len(epoch_losses):.4f}')
            
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint()
        
        # Training complete
        total_time = time.time() - start_time
        self.logger.info(f'Training completed in {total_time / 3600:.2f} hours')
        
        if self.wandb_run:
            wandb.finish()
    
    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch tensors to device."""
        return {
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
