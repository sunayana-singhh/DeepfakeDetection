#!/usr/bin/env python3
"""
Model Training Script for Deepfake Detection
============================================

This script provides a simple interface for training deepfake detection models
on your datasets.
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from pathlib import Path
import logging
from datetime import datetime

# Add src to path
src_path = str(Path(__file__).parent.parent / 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

try:
    from models.model_factory import ModelFactory
    from data.data_loader import DataLoader
    from training.trainer import Trainer
    from training.metrics import MetricsCalculator
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Note: Using simplified training for demo purposes")
    ModelFactory = None

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleTrainer:
    """Simplified trainer for getting started quickly."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
    def create_model(self):
        """Create model based on configuration."""
        model_config = self.config.get('model', {})
        model_name = model_config.get('name', 'resnet_deepfake')
        
        logger.info(f"Creating model: {model_name}")
        model = ModelFactory.create_model(model_name, model_config, self.device)
        
        return model
    
    def create_data_loaders(self):
        """Create data loaders for training."""
        data_config = self.config.get('data', {})
        data_path = data_config.get('data_path', 'data/demo_dataset')
        batch_size = data_config.get('batch_size', 16)
        
        logger.info(f"Loading data from: {data_path}")
        
        # Check if data path exists
        if not Path(data_path).exists():
            logger.error(f"Data path not found: {data_path}")
            logger.info("Run: python scripts/download_datasets.py --dataset demo")
            sys.exit(1)
        
        try:
            # Create data loaders
            train_loader = DataLoader.create_dataloader(
                data_type='image',
                data_path=data_path,
                split='train',
                batch_size=batch_size,
                shuffle=True
            )
            
            val_loader = DataLoader.create_dataloader(
                data_type='image', 
                data_path=data_path,
                split='val',
                batch_size=batch_size,
                shuffle=False
            )
            
            logger.info(f"Training samples: {len(train_loader.dataset)}")
            logger.info(f"Validation samples: {len(val_loader.dataset)}")
            
            return train_loader, val_loader
            
        except Exception as e:
            logger.error(f"Error creating data loaders: {e}")
            logger.info("Make sure your data is organized as:")
            logger.info("  data_path/train/real/ and data_path/train/fake/")
            logger.info("  data_path/val/real/ and data_path/val/fake/")
            sys.exit(1)
    
    def create_optimizer_and_scheduler(self, model):
        """Create optimizer and learning rate scheduler."""
        training_config = self.config.get('training', {})
        
        # Optimizer
        lr = training_config.get('learning_rate', 0.001)
        weight_decay = training_config.get('weight_decay', 1e-4)
        
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
        
        return optimizer, scheduler
    
    def train(self):
        """Main training function."""
        logger.info("Starting training...")
        
        # Create model
        model = self.create_model()
        
        # Create data loaders
        train_loader, val_loader = self.create_data_loaders()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_and_scheduler(model)
        
        # Create loss function
        criterion = nn.CrossEntropyLoss()
        
        # Create trainer
        trainer_config = {
            'log_dir': 'logs',
            'checkpoint_dir': 'checkpoints',
            'save_every_n_epochs': 5,
            'use_tensorboard': True,
            'use_wandb': False
        }
        
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=self.device,
            config=trainer_config
        )
        
        # Train the model
        num_epochs = self.config.get('training', {}).get('num_epochs', 20)
        history = trainer.train(num_epochs)
        
        logger.info("Training completed!")
        return history

def load_config(config_path):
    """Load configuration from YAML file."""
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    else:
        # Return default configuration
        return {
            'model': {
                'name': 'resnet_deepfake',
                'variant': 'resnet18',  # Start with smaller model
                'num_classes': 2,
                'pretrained': True,
                'dropout_rate': 0.5
            },
            'training': {
                'batch_size': 16,  # Smaller batch size for demo
                'num_epochs': 10,  # Fewer epochs for quick training
                'learning_rate': 0.001,
                'weight_decay': 1e-4
            },
            'data': {
                'data_path': 'data/demo_dataset',
                'image_size': [224, 224]
            }
        }

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train deepfake detection model")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--data-path", type=str, help="Path to dataset")
    parser.add_argument("--model", type=str, default="resnet_deepfake", 
                       help="Model name")
    parser.add_argument("--epochs", type=int, default=10, 
                       help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    print("🚀 Deepfake Detection Model Training")
    print("=" * 40)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.data_path:
        config['data']['data_path'] = args.data_path
    if args.model:
        config['model']['name'] = args.model
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    print(f"📊 Configuration:")
    print(f"  Model: {config['model']['name']}")
    print(f"  Data: {config['data']['data_path']}")
    print(f"  Epochs: {config['training']['num_epochs']}")
    print(f"  Batch size: {config['training']['batch_size']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    
    # Check for CUDA
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name()}")
    else:
        print(f"  Device: CPU (consider using GPU for faster training)")
    
    print()
    
    # Create trainer and start training
    try:
        trainer = SimpleTrainer(config)
        history = trainer.train()
        
        print("\n🎉 Training completed successfully!")
        print("📁 Checkpoints saved in: checkpoints/")
        print("📈 Logs saved in: logs/")
        print("\n🔍 To test your model:")
        print("  python scripts/test_model.py --model checkpoints/best_model.pth")
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("\n💡 Troubleshooting tips:")
        print("  1. Check data path and structure")
        print("  2. Ensure sufficient GPU memory")
        print("  3. Try smaller batch size: --batch-size 8")
        print("  4. Use CPU: export CUDA_VISIBLE_DEVICES=''")
        sys.exit(1)

if __name__ == "__main__":
    main()
