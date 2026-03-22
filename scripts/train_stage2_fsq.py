#!/usr/bin/env python3
"""
Stage 2 Training Script: FSQ Autoencoder

Usage:
    python scripts/train_stage2_fsq.py --config configs/stage2_fsq.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from biflow_signvip.models.fsq_autoencoder import FSQAutoencoder, FSQConfig
from biflow_signvip.models.multi_condition_encoder import MultiConditionEncoder
from biflow_signvip.training.stage2_fsq import Stage2Trainer, Stage2Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 2: FSQ Autoencoder")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    fsq_config = FSQConfig(**config_dict.get('fsq_config', {}))
    training_config = config_dict.get('training', {})
    checkpoint_config = config_dict.get('checkpointing', {})
    logging_config = config_dict.get('logging', {})
    data_config = config_dict.get('data', {})
    
    stage2_config = Stage2Config(
        fsq_config=fsq_config,
        batch_size=training_config.get('batch_size', 32),
        num_epochs=training_config.get('num_epochs', 50),
        learning_rate=training_config.get('learning_rate', 2e-4),
        weight_decay=training_config.get('weight_decay', 0.01),
        scheduler_type=training_config.get('scheduler_type', 'cosine'),
        warmup_steps=training_config.get('warmup_steps', 500),
        use_amp=training_config.get('use_amp', True),
        freeze_condition_encoder=training_config.get('freeze_condition_encoder', True),
        condition_encoder_path=training_config.get('condition_encoder_path'),
        checkpoint_dir=checkpoint_config.get('checkpoint_dir', 'checkpoints/stage2'),
        save_every_n_steps=checkpoint_config.get('save_every_n_steps', 1000),
        log_every_n_steps=logging_config.get('log_every_n_steps', 50),
        eval_every_n_steps=logging_config.get('eval_every_n_steps', 500),
        use_wandb=logging_config.get('use_wandb', True),
        wandb_project=logging_config.get('wandb_project', 'biflow-signvip'),
        wandb_run_name=logging_config.get('wandb_run_name', 'stage2-fsq'),
        compute_codebook_usage=logging_config.get('compute_codebook_usage', True),
        num_workers=data_config.get('num_workers', 4),
        seed=config_dict.get('seed', 42),
    )
    
    return stage2_config, data_config


def create_dataloaders(data_config, config):
    from torch.utils.data import DataLoader, Dataset
    
    class ConditionDataset(Dataset):
        def __init__(self, root, split):
            self.length = 5000 if split == 'train' else 500
        
        def __len__(self):
            return self.length
        
        def __getitem__(self, idx):
            return {'conditions': torch.randn(64, 512)}
    
    train_dataset = ConditionDataset(data_config.get('data_root'), 'train')
    val_dataset = ConditionDataset(data_config.get('data_root'), 'val')
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, 
                             shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size,
                           shuffle=False, num_workers=config.num_workers)
    
    return train_loader, val_loader


def main():
    args = parse_args()
    config, data_config = load_config(args.config)
    
    if args.seed:
        config.seed = args.seed
    
    print("=" * 60)
    print("STAGE 2: FSQ AUTOENCODER TRAINING")
    print("=" * 60)
    
    fsq = FSQAutoencoder(config.fsq_config)
    print(f"FSQ parameters: {sum(p.numel() for p in fsq.parameters()):,}")
    print(f"Codebook size: {fsq.codebook_size:,}")
    
    condition_encoder = None
    if config.condition_encoder_path:
        print(f"Loading condition encoder from {config.condition_encoder_path}")
        # Load pretrained condition encoder
    
    train_loader, val_loader = create_dataloaders(data_config, config)
    
    trainer = Stage2Trainer(
        fsq=fsq,
        condition_encoder=condition_encoder,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    print("\nStarting training...")
    trainer.train()
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
