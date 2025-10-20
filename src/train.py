"""
Unified training script for street sign OCR models.

Supports both detection and recognition models with config-driven training.
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config, merge_args_with_config
from utils.logger import setup_logger
from utils.metrics import MetricTracker

# Optional wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(description='Train street sign OCR models')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--task', type=str, choices=['detection', 'recognition'],
                        required=True, help='Training task')
    parser.add_argument('--model', type=str, help='Model type')
    parser.add_argument('--data_dir', type=str, help='Data directory')
    parser.add_argument('--output_dir', type=str, help='Output directory')
    parser.add_argument('--checkpoint', type=str, help='Checkpoint to resume from')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--wandb_project', type=str, help='W&B project name')
    parser.add_argument('--wandb_name', type=str, help='W&B run name')
    parser.add_argument('--save_interval', type=int, help='Checkpoint save interval')
    parser.add_argument('--eval_interval', type=int, help='Evaluation interval')
    parser.add_argument('--log_interval', type=int, help='Logging interval')
    parser.add_argument('--use_amp', action='store_true', help='Use mixed precision')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--num_workers', type=int, help='Number of data workers')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'cpu'], help='Device to use')
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(config: Dict[str, Any], task: str):
    """Build model based on configuration."""
    if task == 'detection':
        model_type = config['model']['type']
        if model_type == 'dbnet':
            from detection.dbnet_cli import DBNet
            model = DBNet(config)
        elif model_type == 'craft':
            from detection.craft_wrapper import CRAFT
            model = CRAFT(config)
        else:
            raise ValueError(f"Unknown detection model: {model_type}")
    
    elif task == 'recognition':
        model_type = config['model']['type']
        if model_type == 'trocr':
            from recognition.trocr_finetune import TrOCRModel
            model = TrOCRModel(config)
        elif model_type == 'crnn':
            from recognition.crnn_train import CRNN
            model = CRNN(config)
        else:
            raise ValueError(f"Unknown recognition model: {model_type}")
    
    return model


def build_dataloaders(config: Dict[str, Any], task: str):
    """Build data loaders based on configuration."""
    # This would import actual dataset classes
    # For now, return placeholder
    raise NotImplementedError("Data loaders not yet implemented")


def train_epoch(model, dataloader, optimizer, criterion, device, use_amp, logger):
    """Train for one epoch."""
    model.train()
    losses = []
    
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    for batch_idx, batch in enumerate(dataloader):
        # Move data to device
        images = batch['image'].to(device)
        targets = batch['target'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
        
        # Backward pass
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        losses.append(loss.item())
        
        if batch_idx % config.get('log_interval', 50) == 0:
            logger.info(f"Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")
    
    return sum(losses) / len(losses)


def validate(model, dataloader, criterion, device, logger):
    """Validate model."""
    model.eval()
    losses = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            targets = batch['target'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            losses.append(loss.item())
    
    avg_loss = sum(losses) / len(losses)
    logger.info(f"Validation Loss: {avg_loss:.4f}")
    
    return avg_loss


def main():
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config = merge_args_with_config(args, config)
    
    # Create output directory
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Setup logging
    logger = setup_logger(
        'train',
        log_file=output_dir / 'logs' / f'train_{datetime.now():%Y%m%d_%H%M%S}.log'
    )
    
    logger.info(f"Training configuration:\n{yaml.dump(config, default_flow_style=False)}")
    
    # Set random seed
    set_seed(config.get('seed', 42))
    
    # Initialize W&B
    if WANDB_AVAILABLE and config.get('wandb', {}).get('enabled', False):
        wandb.init(
            project=config['wandb']['project'],
            name=config['wandb'].get('name'),
            config=config,
            tags=config['wandb'].get('tags', [])
        )
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Build model
    logger.info("Building model...")
    model = build_model(config, args.task)
    model = model.to(device)
    
    # Build dataloaders
    logger.info("Building dataloaders...")
    # train_loader, val_loader = build_dataloaders(config, args.task)
    
    # Setup optimizer and scheduler
    optimizer_config = config['train']['optimizer']
    if optimizer_config['type'] == 'AdamW':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=optimizer_config['lr'],
            weight_decay=optimizer_config.get('weight_decay', 0),
            betas=optimizer_config.get('betas', [0.9, 0.999])
        )
    elif optimizer_config['type'] == 'Adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=optimizer_config['lr'],
            weight_decay=optimizer_config.get('weight_decay', 0)
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_config['type']}")
    
    # Setup loss function
    criterion = nn.CrossEntropyLoss()  # Placeholder
    
    # Training loop
    logger.info("Starting training...")
    epochs = config['train']['epochs']
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        logger.info(f"\nEpoch {epoch+1}/{epochs}")
        
        # Train
        # train_loss = train_epoch(
        #     model, train_loader, optimizer, criterion,
        #     device, config['train'].get('use_amp', False), logger
        # )
        
        # Validate
        # if (epoch + 1) % config['train']['eval_interval'] == 0:
        #     val_loss = validate(model, val_loader, criterion, device, logger)
        #     
        #     # Save best model
        #     if val_loss < best_val_loss:
        #         best_val_loss = val_loss
        #         torch.save({
        #             'epoch': epoch,
        #             'model_state_dict': model.state_dict(),
        #             'optimizer_state_dict': optimizer.state_dict(),
        #             'val_loss': val_loss,
        #         }, checkpoint_dir / 'best_model.pth')
        #         logger.info(f"Saved best model (val_loss: {val_loss:.4f})")
        
        # Save checkpoint
        # if (epoch + 1) % config['train']['save_interval'] == 0:
        #     torch.save({
        #         'epoch': epoch,
        #         'model_state_dict': model.state_dict(),
        #         'optimizer_state_dict': optimizer.state_dict(),
        #     }, checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        pass  # Placeholder until dataloaders are implemented
    
    logger.info("Training completed!")
    
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.finish()


if __name__ == '__main__':
    main()
