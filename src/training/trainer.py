"""
Training Classes for Deepfake Detection
=======================================

Main trainer classes with support for distributed training, logging,
checkpointing, and various training strategies.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import time
import logging
from typing import Dict, List, Optional, Any, Callable, Union
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm
import wandb

from .metrics import MetricsCalculator
from .callbacks import Callback, CallbackList
from .losses import DeepfakeLoss

logger = logging.getLogger(__name__)


class Trainer:
    """Main trainer class for deepfake detection models."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, 
                 val_loader: Optional[DataLoader] = None,
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 criterion: Optional[nn.Module] = None,
                 device: Optional[torch.device] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            criterion: Loss function
            device: Training device
            config: Training configuration
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config or {}
        
        # Move model to device
        self.model.to(self.device)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_score = float('-inf')
        self.train_history = []
        self.val_history = []
        
        # Metrics calculator
        self.metrics = MetricsCalculator()
        
        # Callbacks
        self.callbacks = CallbackList()
        
        # Logging
        self.use_tensorboard = self.config.get('use_tensorboard', True)
        self.use_wandb = self.config.get('use_wandb', False)
        self.log_dir = Path(self.config.get('log_dir', 'logs'))
        self.checkpoint_dir = Path(self.config.get('checkpoint_dir', 'checkpoints'))
        
        # Create directories
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize loggers
        if self.use_tensorboard:
            self.writer = SummaryWriter(log_dir=self.log_dir)
        
        if self.use_wandb and self.config.get('wandb_project'):
            wandb.init(
                project=self.config['wandb_project'],
                config=self.config,
                name=self.config.get('experiment_name', 'deepfake_detection')
            )
    
    def add_callback(self, callback: Callback):
        """Add a callback to the trainer."""
        self.callbacks.append(callback)
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_loss = 0.0
        all_predictions = []
        all_targets = []
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                inputs, targets = batch
            else:
                inputs, targets = batch['inputs'], batch['targets']
            
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('gradient_clip_val', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['gradient_clip_val']
                )
            
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            predictions = torch.softmax(outputs, dim=1)
            all_predictions.append(predictions.detach().cpu())
            all_targets.append(targets.detach().cpu())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
            
            # Log batch metrics
            if self.global_step % self.config.get('log_every_n_steps', 100) == 0:
                self._log_batch_metrics(loss.item(), batch_idx)
            
            self.global_step += 1
        
        # Calculate epoch metrics
        avg_loss = epoch_loss / len(self.train_loader)
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        epoch_metrics = self.metrics.calculate_metrics(all_predictions, all_targets)
        epoch_metrics['loss'] = avg_loss
        
        return epoch_metrics
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        epoch_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets = batch['inputs'], batch['targets']
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                epoch_loss += loss.item()
                predictions = torch.softmax(outputs, dim=1)
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
        
        # Calculate validation metrics
        avg_loss = epoch_loss / len(self.val_loader)
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        val_metrics = self.metrics.calculate_metrics(all_predictions, all_targets)
        val_metrics['loss'] = avg_loss
        
        return val_metrics
    
    def train(self, num_epochs: int) -> Dict[str, List[Dict[str, float]]]:
        """
        Train the model for specified number of epochs.
        
        Args:
            num_epochs: Number of epochs to train
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        
        # Call on_train_begin callbacks
        self.callbacks.on_train_begin()
        
        try:
            for epoch in range(num_epochs):
                self.current_epoch = epoch
                
                # Call on_epoch_begin callbacks
                self.callbacks.on_epoch_begin(epoch)
                
                # Train epoch
                train_metrics = self.train_epoch()
                self.train_history.append(train_metrics)
                
                # Validate epoch
                val_metrics = self.validate_epoch()
                if val_metrics:
                    self.val_history.append(val_metrics)
                
                # Update learning rate scheduler
                if self.scheduler:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics.get('loss', train_metrics['loss']))
                    else:
                        self.scheduler.step()
                
                # Log epoch metrics
                self._log_epoch_metrics(train_metrics, val_metrics, epoch)
                
                # Check for best model
                current_score = val_metrics.get('auc', val_metrics.get('accuracy', -train_metrics['loss']))
                if current_score > self.best_val_score:
                    self.best_val_score = current_score
                    self._save_checkpoint(epoch, is_best=True)
                
                # Regular checkpoint
                if (epoch + 1) % self.config.get('save_every_n_epochs', 10) == 0:
                    self._save_checkpoint(epoch)
                
                # Call on_epoch_end callbacks
                self.callbacks.on_epoch_end(epoch, {'train': train_metrics, 'val': val_metrics})
                
                # Early stopping check
                if self.callbacks.should_stop_training():
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
        
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        
        finally:
            # Call on_train_end callbacks
            self.callbacks.on_train_end()
            
            # Close loggers
            if self.use_tensorboard:
                self.writer.close()
            
            if self.use_wandb:
                wandb.finish()
        
        return {
            'train_history': self.train_history,
            'val_history': self.val_history
        }
    
    def _log_batch_metrics(self, loss: float, batch_idx: int):
        """Log batch-level metrics."""
        if self.use_tensorboard:
            self.writer.add_scalar('train/batch_loss', loss, self.global_step)
            self.writer.add_scalar('train/learning_rate', 
                                 self.optimizer.param_groups[0]['lr'], self.global_step)
        
        if self.use_wandb:
            wandb.log({
                'train/batch_loss': loss,
                'train/learning_rate': self.optimizer.param_groups[0]['lr'],
                'global_step': self.global_step
            })
    
    def _log_epoch_metrics(self, train_metrics: Dict[str, float], 
                          val_metrics: Dict[str, float], epoch: int):
        """Log epoch-level metrics."""
        # Console logging
        train_log = ', '.join([f'{k}: {v:.4f}' for k, v in train_metrics.items()])
        logger.info(f"Epoch {epoch} - Train: {train_log}")
        
        if val_metrics:
            val_log = ', '.join([f'{k}: {v:.4f}' for k, v in val_metrics.items()])
            logger.info(f"Epoch {epoch} - Val: {val_log}")
        
        # TensorBoard logging
        if self.use_tensorboard:
            for metric, value in train_metrics.items():
                self.writer.add_scalar(f'train/{metric}', value, epoch)
            
            for metric, value in val_metrics.items():
                self.writer.add_scalar(f'val/{metric}', value, epoch)
        
        # Weights & Biases logging
        if self.use_wandb:
            log_dict = {f'train/{k}': v for k, v in train_metrics.items()}
            log_dict.update({f'val/{k}': v for k, v in val_metrics.items()})
            log_dict['epoch'] = epoch
            wandb.log(log_dict)
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_score': self.best_val_score,
            'train_history': self.train_history,
            'val_history': self.val_history,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model with score: {self.best_val_score:.4f}")
        
        # Keep only last N checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Clean up old checkpoints."""
        max_checkpoints = self.config.get('max_checkpoints', 5)
        
        # Get all checkpoint files
        checkpoint_files = list(self.checkpoint_dir.glob('checkpoint_epoch_*.pth'))
        
        # Sort by epoch number
        checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        
        # Remove old checkpoints
        while len(checkpoint_files) > max_checkpoints:
            old_checkpoint = checkpoint_files.pop(0)
            old_checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path: str, resume_training: bool = True):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if resume_training:
            # Load optimizer state
            if self.optimizer and 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load scheduler state
            if self.scheduler and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            # Load training state
            self.current_epoch = checkpoint.get('epoch', 0) + 1
            self.best_val_score = checkpoint.get('best_val_score', float('-inf'))
            self.train_history = checkpoint.get('train_history', [])
            self.val_history = checkpoint.get('val_history', [])
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on test set."""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Testing'):
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets = batch['inputs'], batch['targets']
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                predictions = torch.softmax(outputs, dim=1)
                
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
        
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        test_metrics = self.metrics.calculate_metrics(all_predictions, all_targets)
        
        logger.info("Test Results:")
        for metric, value in test_metrics.items():
            logger.info(f"{metric}: {value:.4f}")
        
        return test_metrics


class DistributedTrainer(Trainer):
    """Distributed training version of the main trainer."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 criterion: Optional[nn.Module] = None,
                 device: Optional[torch.device] = None,
                 config: Optional[Dict[str, Any]] = None,
                 local_rank: int = 0):
        """
        Initialize distributed trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            criterion: Loss function
            device: Training device
            config: Training configuration
            local_rank: Local rank for distributed training
        """
        super().__init__(model, train_loader, val_loader, optimizer, 
                        scheduler, criterion, device, config)
        
        self.local_rank = local_rank
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        
        # Wrap model with DDP
        self.model = DDP(self.model, device_ids=[local_rank])
        
        # Only log on rank 0
        self.is_main_process = local_rank == 0
        
        if not self.is_main_process:
            # Disable logging for non-main processes
            self.use_tensorboard = False
            self.use_wandb = False
    
    def _log_batch_metrics(self, loss: float, batch_idx: int):
        """Log batch-level metrics (only on main process)."""
        if self.is_main_process:
            super()._log_batch_metrics(loss, batch_idx)
    
    def _log_epoch_metrics(self, train_metrics: Dict[str, float], 
                          val_metrics: Dict[str, float], epoch: int):
        """Log epoch-level metrics (only on main process)."""
        if self.is_main_process:
            super()._log_epoch_metrics(train_metrics, val_metrics, epoch)
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint (only on main process)."""
        if self.is_main_process:
            # Save the underlying model (not the DDP wrapper)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.module.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'best_val_score': self.best_val_score,
                'train_history': self.train_history,
                'val_history': self.val_history,
                'config': self.config
            }
            
            # Save regular checkpoint
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
            torch.save(checkpoint, checkpoint_path)
            
            # Save best model
            if is_best:
                best_path = self.checkpoint_dir / 'best_model.pth'
                torch.save(checkpoint, best_path)
                logger.info(f"Saved best model with score: {self.best_val_score:.4f}")
            
            # Keep only last N checkpoints
            self._cleanup_checkpoints()
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch with distributed support."""
        # Set epoch for distributed sampler
        if hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(self.current_epoch)
        
        return super().train_epoch()
    
    @staticmethod
    def cleanup():
        """Clean up distributed training."""
        if dist.is_initialized():
            dist.destroy_process_group()





