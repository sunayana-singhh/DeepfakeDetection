"""
Training Module for Deepfake Detection
======================================

This module provides comprehensive training utilities including trainers,
optimizers, schedulers, and training strategies for deepfake detection models.

Components:
    - Trainer: Main training class with logging and checkpointing
    - Optimizers: Various optimization strategies
    - Schedulers: Learning rate scheduling
    - Loss functions: Specialized losses for deepfake detection
    - Metrics: Training and validation metrics
    - Callbacks: Training callbacks for monitoring and control
"""

from .trainer import Trainer, DistributedTrainer
from .optimizers import OptimizerFactory, get_optimizer
from .schedulers import SchedulerFactory, get_scheduler
from .losses import FocalLoss, ContrastiveLoss, TripletLoss, DeepfakeLoss
from .metrics import MetricsCalculator, AUCMetric, AccuracyMetric
from .callbacks import EarlyStopping, ModelCheckpoint, LearningRateLogger

__all__ = [
    # Main trainer
    'Trainer',
    'DistributedTrainer',
    
    # Optimizers
    'OptimizerFactory',
    'get_optimizer',
    
    # Schedulers
    'SchedulerFactory', 
    'get_scheduler',
    
    # Loss functions
    'FocalLoss',
    'ContrastiveLoss',
    'TripletLoss',
    'DeepfakeLoss',
    
    # Metrics
    'MetricsCalculator',
    'AUCMetric',
    'AccuracyMetric',
    
    # Callbacks
    'EarlyStopping',
    'ModelCheckpoint',
    'LearningRateLogger'
]





