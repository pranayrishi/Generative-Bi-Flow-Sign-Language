#!/usr/bin/env python3
"""
Stage 3 Training Script: Token Translator

Usage:
    python scripts/train_stage3_translator.py --config configs/stage3_translator.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from biflow_signvip.models.token_translator import TokenTranslator, TokenTranslatorConfig
from biflow_signvip.models.fsq_autoencoder import FSQAutoencoder
from biflow_signvip.training.stage3_translator import Stage3Trainer, Stage3Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 3: Token Translator")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    translator_config = TokenTranslatorConfig(**config_dict.get('translator_config', {}))
    pretrained_config = config_dict.get('pretrained', {})
    training_config = config_dict.get('training', {})
    generation_config = config_dict.get('generation', {})
    checkpoint_config = config_dict.get('checkpointing', {})
    logging_config = config_dict.get('logging', {})
    data_config = config_dict.get('data', {})
    
    stage3_config = Stage3Config(
        translator_config=translator_config,
        use_pretrained_encoder=pretrained_config.get('use_pretrained_encoder', True),
        pretrained_encoder_name=pretrained_config.get('pretrained_encoder_name', 'bert-base-multilingual-cased'),
        freeze_encoder=pretrained_config.get('freeze_encoder', False),
        batch_size=training_config.get('batch_size', 32),
        num_epochs=training_config.get('num_epochs', 100),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 2),
        learning_rate=training_config.get('learning_rate', 1e-4),
        weight_decay=training_config.get('weight_decay', 0.01),
        scheduler_type=training_config.get('scheduler_type', 'cosine'),
        warmup_ratio=training_config.get('warmup_ratio', 0.1),
        use_amp=training_config.get('use_amp', True),
        label_smoothing=training_config.get('label_smoothing', 0.1),
        fsq_path=training_config.get('fsq_path'),
        freeze_fsq=training_config.get('freeze_fsq', True),
        eval_generation=generation_config.get('eval_generation', True),
        generation_max_length=generation_config.get('generation_max_length', 256),
        generation_temperature=generation_config.get('generation_temperature', 1.0),
        generation_num_beams=generation_config.get('generation_num_beams', 4),
        checkpoint_dir=checkpoint_config.get('checkpoint_dir', 'checkpoints/stage3'),
        save_every_n_steps=checkpoint_config.get('save_every_n_steps', 1000),
        log_every_n_steps=logging_config.get('log_every_n_steps', 50),
        eval_every_n_steps=logging_config.get('eval_every_n_steps', 500),
        use_wandb=logging_config.get('use_wandb', True),
        wandb_project=logging_config.get('wandb_project', 'biflow-signvip'),
        wandb_run_name=logging_config.get('wandb_run_name', 'stage3-translator'),
        num_workers=data_config.get('num_workers', 4),
        seed=config_dict.get('seed', 42),
    )
    
    return stage3_config, data_config


def create_dataloaders(data_config, config):
    from torch.utils.data import DataLoader, Dataset
    
    class TextTokenDataset(Dataset):
        def __init__(self, root, split):
            self.length = 10000 if split == 'train' else 1000
            self.max_text_len = 128
            self.max_token_len = 256
        
        def __len__(self):
            return self.length
        
        def __getitem__(self, idx):
            return {
                'input_ids': torch.randint(0, 32000, (self.max_text_len,)),
                'input_attention_mask': torch.ones(self.max_text_len),
                'target_ids': torch.randint(0, 64000, (self.max_token_len,)),
                'target_attention_mask': torch.ones(self.max_token_len),
            }
    
    train_dataset = TextTokenDataset(data_config.get('data_root'), 'train')
    val_dataset = TextTokenDataset(data_config.get('data_root'), 'val')
    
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
    print("STAGE 3: TOKEN TRANSLATOR TRAINING")
    print("=" * 60)
    
    if config.use_pretrained_encoder:
        from biflow_signvip.models.token_translator import TokenTranslatorWithPretrained
        translator = TokenTranslatorWithPretrained(
            config=config.translator_config,
            pretrained_encoder=config.pretrained_encoder_name,
            freeze_encoder=config.freeze_encoder,
        )
    else:
        translator = TokenTranslator(config.translator_config)
    
    print(f"Translator parameters: {sum(p.numel() for p in translator.parameters()):,}")
    
    fsq = None
    if config.fsq_path:
        print(f"Loading FSQ from {config.fsq_path}")
        checkpoint = torch.load(config.fsq_path, map_location='cpu')
        from biflow_signvip.models.fsq_autoencoder import FSQConfig
        fsq_cfg = checkpoint.get('config', FSQConfig())
        fsq = FSQAutoencoder(fsq_cfg if isinstance(fsq_cfg, FSQConfig) else FSQConfig())
        fsq.load_state_dict(checkpoint['model_state_dict'])
    
    train_loader, val_loader = create_dataloaders(data_config, config)
    
    trainer = Stage3Trainer(
        translator=translator,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        fsq=fsq,
    )
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    print("\nStarting training...")
    trainer.train()
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
