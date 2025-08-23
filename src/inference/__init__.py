"""
Inference Module for Deepfake Detection
=======================================

This module provides inference capabilities for deepfake detection models,
including real-time detection, batch processing, and model serving utilities.

Components:
    - Predictor: Main inference class for model predictions
    - RealTimeDetector: Real-time video detection
    - BatchProcessor: Batch processing for large datasets
    - ModelServer: Serving utilities for deployment
    - PostProcessor: Post-processing and result interpretation
"""

from .predictor import DeepfakePredictor, EnsemblePredictor
from .real_time import RealTimeDetector, WebcamDetector
from .batch_processor import BatchProcessor, VideoProcessor
from .model_server import ModelServer, FastAPIServer
from .post_processor import PostProcessor, ResultInterpreter

__all__ = [
    # Core inference
    'DeepfakePredictor',
    'EnsemblePredictor',
    
    # Real-time detection
    'RealTimeDetector',
    'WebcamDetector',
    
    # Batch processing
    'BatchProcessor',
    'VideoProcessor',
    
    # Model serving
    'ModelServer',
    'FastAPIServer',
    
    # Post-processing
    'PostProcessor',
    'ResultInterpreter'
]





