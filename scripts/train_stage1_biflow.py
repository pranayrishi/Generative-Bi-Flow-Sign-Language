#!/usr/bin/env python3
"""
Stage 1 Training Script: Bi-Flow Generator + Multi-Condition Encoder

Usage:
    python scripts/train_stage1_biflow.py --config configs/stage1_biflow.yaml
    
    # With distributed training
    torchrun --nproc_per_node=4 scripts/train_stage1_biflow.py \
        --config configs/stage1_biflow.yaml \
        --distributed
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from omegaconf import OmegaConf

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from biflow_signvip.models.biflow_ode import BiFlowODE, BiFlowConfig
from biflow_signvip.models.multi_condition_encoder import (
    MultiConditionEncoder, MultiConditionConfig
)
from biflow_signvip.training.stage1_biflow import Stage1Trainer, Stage1Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 1: Bi-Flow Generator")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--distributed", action="store_true",
        help="Enable distributed training"
    )
    parser.add_argument(
        "--local_rank", type=int, default=-1,
        help="Local rank for distributed training"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed (overrides config)"
    )
    return parser.parse_args()


def load_config(config_path: str) -> Stage1Config:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Create BiFlowConfig
    biflow_config = BiFlowConfig(**config_dict.get('biflow_config', {}))
    
    # Create MultiConditionConfig
    condition_config = MultiConditionConfig(**config_dict.get('condition_config', {}))
    
    # Create Stage1Config
    training_config = config_dict.get('training', {})
    distributed_config = config_dict.get('distributed', {})
    checkpoint_config = config_dict.get('checkpointing', {})
    logging_config = config_dict.get('logging', {})
    data_config = config_dict.get('data', {})
    
    stage1_config = Stage1Config(
        biflow_config=biflow_config,
        condition_config=condition_config,
        # Training params
        batch_size=training_config.get('batch_size', 16),
        num_epochs=training_config.get('num_epochs', 100),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 1),
        max_grad_norm=training_config.get('max_grad_norm', 1.0),
        learning_rate=training_config.get('learning_rate', 1e-4),
        weight_decay=training_config.get('weight_decay', 0.01),
        scheduler_type=training_config.get('scheduler_type', 'cosine'),
        warmup_steps=training_config.get('warmup_steps', 1000),
        use_amp=training_config.get('use_amp', True),
        # Loss weights
        reconstruction_weight=training_config.get('reconstruction_weight', 1.0),
        temporal_weight=training_config.get('temporal_weight', 0.5),
        velocity_weight=training_config.get('velocity_weight', 0.1),
        perceptual_weight=training_config.get('perceptual_weight', 0.1),
        # Bi-flow specific
        noise_injection_schedule=training_config.get('noise_injection_schedule', 'cosine'),
        initial_noise_level=training_config.get('initial_noise_level', 0.3),
        final_noise_level=training_config.get('final_noise_level', 0.1),
        # Distributed
        use_distributed=distributed_config.get('use_distributed', False),
        # Checkpointing
        checkpoint_dir=checkpoint_config.get('checkpoint_dir', 'checkpoints/stage1'),
        save_every_n_steps=checkpoint_config.get('save_every_n_steps', 2000),
        save_every_n_epochs=checkpoint_config.get('save_every_n_epochs', 1),
        keep_last_n_checkpoints=checkpoint_config.get('keep_last_n_checkpoints', 5),
        # Logging
        log_every_n_steps=logging_config.get('log_every_n_steps', 100),
        eval_every_n_steps=logging_config.get('eval_every_n_steps', 500),
        use_wandb=logging_config.get('use_wandb', True),
        wandb_project=logging_config.get('wandb_project', 'biflow-signvip'),
        wandb_run_name=logging_config.get('wandb_run_name', 'stage1-biflow'),
        wandb_tags=logging_config.get('wandb_tags', []),
        # Data
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True),
        # Reproducibility
        seed=config_dict.get('seed', 42),
    )
    
    return stage1_config, data_config


def create_dataloaders(data_config: dict, config: Stage1Config):
    """Create train and validation dataloaders."""
    from torch.utils.data import DataLoader
    
    # Import dataset class based on config
    dataset_name = data_config.get('dataset', 'phoenix')
    
    # Placeholder dataset - replace with actual dataset implementation
    class SignLanguageDataset(torch.utils.data.Dataset):
        def __init__(self, root, split, **kwargs):
            self.root = root
            self.split = split
            self.length = 1000 if split == 'train' else 100
            
        def __len__(self):
            return self.length
        
        def __getitem__(self, idx):
            # Placeholder data - replace with actual data loading
            return {
                'frames': torch.randn(64, 3, 256, 256),
                'body_keypoints': torch.randn(64, 25, 3),
                'left_hand': torch.randn(64, 21, 3),
                'right_hand': torch.randn(64, 21, 3),
                'face_keypoints': torch.randn(64, 70, 3),
            }
    
    train_dataset = SignLanguageDataset(
        root=data_config.get('data_root', 'data'),
        split=data_config.get('train_split', 'train'),
    )
    
    val_dataset = SignLanguageDataset(
        root=data_config.get('data_root', 'data'),
        split=data_config.get('val_split', 'val'),
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    
    return train_dataloader, val_dataloader


def main():
    args = parse_args()
    
    # Load configuration
    config, data_config = load_config(args.config)
    
    # Override with command line arguments
    if args.seed is not None:
        config.seed = args.seed
    if args.distributed:
        config.use_distributed = True
    if args.local_rank >= 0:
        config.local_rank = args.local_rank
    
    # Print configuration
    print("=" * 60)
    print("STAGE 1: BI-FLOW GENERATOR TRAINING")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Distributed: {config.use_distributed}")
    print(f"Batch size: {config.batch_size}")
    print(f"Epochs: {config.num_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print("=" * 60)
    
    # Create models
    print("Creating models...")
    biflow = BiFlowODE(config.biflow_config)
    condition_encoder = MultiConditionEncoder(config.condition_config)
    
    # Print model sizes
    biflow_params = sum(p.numel() for p in biflow.parameters())
    encoder_params = sum(p.numel() for p in condition_encoder.parameters())
    print(f"Bi-Flow parameters: {biflow_params:,}")
    print(f"Condition encoder parameters: {encoder_params:,}")
    print(f"Total parameters: {biflow_params + encoder_params:,}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_dataloader, val_dataloader = create_dataloaders(data_config, config)
    print(f"Training samples: {len(train_dataloader.dataset)}")
    print(f"Validation samples: {len(val_dataloader.dataset)}")
    
    # Create trainer
    print("Initializing trainer...")
    trainer = Stage1Trainer(
        biflow=biflow,
        condition_encoder=condition_encoder,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    print("\nStarting training...")
    trainer.train()
    
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
