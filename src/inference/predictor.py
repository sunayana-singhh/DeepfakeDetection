"""
Prediction Classes for Deepfake Detection
=========================================

Main prediction classes for inference on images and videos.
Supports single model and ensemble predictions with confidence scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Dict, List, Union, Optional, Tuple, Any
from pathlib import Path
import logging
import time

from ..data.preprocessor import ImagePreprocessor, VideoPreprocessor
from ..models.model_factory import ModelFactory

logger = logging.getLogger(__name__)


class DeepfakePredictor:
    """Main predictor class for deepfake detection."""
    
    def __init__(self, model: nn.Module, preprocessor: Optional[Any] = None,
                 device: Optional[torch.device] = None, 
                 confidence_threshold: float = 0.5):
        """
        Initialize predictor.
        
        Args:
            model: Trained model for prediction
            preprocessor: Data preprocessor
            device: Device for inference
            confidence_threshold: Threshold for binary classification
        """
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Move model to device and set to eval mode
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize preprocessor
        if preprocessor is None:
            self.preprocessor = ImagePreprocessor()
        else:
            self.preprocessor = preprocessor
        
        # Warm up model
        self._warmup()
    
    def _warmup(self):
        """Warm up the model with dummy input."""
        try:
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            with torch.no_grad():
                _ = self.model(dummy_input)
            logger.info("Model warmed up successfully")
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
    
    def predict_image(self, image: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Predict deepfake probability for a single image.
        
        Args:
            image: Image path or numpy array
            
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Preprocess image
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        processed_image = self.preprocessor.preprocess(image)
        
        # Convert to tensor and add batch dimension
        if not isinstance(processed_image, torch.Tensor):
            processed_image = torch.from_numpy(processed_image).float()
        
        if len(processed_image.shape) == 3:
            processed_image = processed_image.unsqueeze(0)
        
        processed_image = processed_image.to(self.device)
        
        # Prediction
        with torch.no_grad():
            logits = self.model(processed_image)
            probabilities = F.softmax(logits, dim=1)
            
            fake_prob = probabilities[0, 1].item()
            real_prob = probabilities[0, 0].item()
            
            prediction = 'fake' if fake_prob > self.confidence_threshold else 'real'
            confidence = max(fake_prob, real_prob)
        
        inference_time = time.time() - start_time
        
        return {
            'prediction': prediction,
            'fake_probability': fake_prob,
            'real_probability': real_prob,
            'confidence': confidence,
            'inference_time': inference_time,
            'binary_prediction': int(fake_prob > self.confidence_threshold)
        }
    
    def predict_video(self, video_path: str, frame_sampling: str = 'uniform',
                     max_frames: int = 16) -> Dict[str, Any]:
        """
        Predict deepfake probability for a video.
        
        Args:
            video_path: Path to video file
            frame_sampling: Frame sampling strategy ('uniform', 'random', 'keyframes')
            max_frames: Maximum number of frames to process
            
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Initialize video preprocessor if needed
        if not hasattr(self.preprocessor, 'extract_frames'):
            video_preprocessor = VideoPreprocessor(
                frame_count=max_frames,
                sampling_strategy=frame_sampling
            )
        else:
            video_preprocessor = self.preprocessor
        
        # Extract and preprocess frames
        try:
            frames = video_preprocessor.extract_frames(video_path)
            
            frame_predictions = []
            frame_confidences = []
            
            for frame in frames:
                result = self.predict_image(frame)
                frame_predictions.append(result['fake_probability'])
                frame_confidences.append(result['confidence'])
            
            # Aggregate predictions
            avg_fake_prob = np.mean(frame_predictions)
            max_fake_prob = np.max(frame_predictions)
            avg_confidence = np.mean(frame_confidences)
            
            # Final prediction based on average
            final_prediction = 'fake' if avg_fake_prob > self.confidence_threshold else 'real'
            
            inference_time = time.time() - start_time
            
            return {
                'prediction': final_prediction,
                'average_fake_probability': avg_fake_prob,
                'maximum_fake_probability': max_fake_prob,
                'average_confidence': avg_confidence,
                'frame_predictions': frame_predictions,
                'frame_confidences': frame_confidences,
                'num_frames_processed': len(frames),
                'inference_time': inference_time,
                'binary_prediction': int(avg_fake_prob > self.confidence_threshold)
            }
            
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {e}")
            return {
                'prediction': 'error',
                'error_message': str(e),
                'inference_time': time.time() - start_time
            }
    
    def predict_batch(self, inputs: List[Union[str, np.ndarray]], 
                     batch_size: int = 32) -> List[Dict[str, Any]]:
        """
        Predict on a batch of images.
        
        Args:
            inputs: List of image paths or numpy arrays
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        results = []
        
        for i in range(0, len(inputs), batch_size):
            batch_inputs = inputs[i:i + batch_size]
            batch_results = self._predict_batch_internal(batch_inputs)
            results.extend(batch_results)
        
        return results
    
    def _predict_batch_internal(self, batch_inputs: List[Union[str, np.ndarray]]) -> List[Dict[str, Any]]:
        """Internal batch prediction method."""
        start_time = time.time()
        
        # Preprocess batch
        processed_batch = []
        valid_indices = []
        
        for idx, inp in enumerate(batch_inputs):
            try:
                if isinstance(inp, str):
                    image = cv2.imread(inp)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    image = inp
                
                processed_image = self.preprocessor.preprocess(image)
                
                if not isinstance(processed_image, torch.Tensor):
                    processed_image = torch.from_numpy(processed_image).float()
                
                processed_batch.append(processed_image)
                valid_indices.append(idx)
                
            except Exception as e:
                logger.error(f"Error preprocessing input {idx}: {e}")
                continue
        
        if not processed_batch:
            return [{'prediction': 'error', 'error_message': 'No valid inputs'} 
                   for _ in batch_inputs]
        
        # Stack batch
        batch_tensor = torch.stack(processed_batch).to(self.device)
        
        # Prediction
        with torch.no_grad():
            logits = self.model(batch_tensor)
            probabilities = F.softmax(logits, dim=1)
        
        # Process results
        results = []
        prob_idx = 0
        
        for idx in range(len(batch_inputs)):
            if idx in valid_indices:
                fake_prob = probabilities[prob_idx, 1].item()
                real_prob = probabilities[prob_idx, 0].item()
                prediction = 'fake' if fake_prob > self.confidence_threshold else 'real'
                confidence = max(fake_prob, real_prob)
                
                results.append({
                    'prediction': prediction,
                    'fake_probability': fake_prob,
                    'real_probability': real_prob,
                    'confidence': confidence,
                    'binary_prediction': int(fake_prob > self.confidence_threshold)
                })
                prob_idx += 1
            else:
                results.append({
                    'prediction': 'error',
                    'error_message': 'Preprocessing failed'
                })
        
        # Add timing info
        inference_time = time.time() - start_time
        for result in results:
            if 'error_message' not in result:
                result['inference_time'] = inference_time / len([r for r in results if 'error_message' not in r])
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'model_type': self.model.__class__.__name__,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'device': str(self.device),
            'confidence_threshold': self.confidence_threshold
        }


class EnsemblePredictor:
    """Ensemble predictor that combines multiple models."""
    
    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None,
                 preprocessors: Optional[List[Any]] = None,
                 device: Optional[torch.device] = None,
                 confidence_threshold: float = 0.5):
        """
        Initialize ensemble predictor.
        
        Args:
            models: List of trained models
            weights: Weights for each model (if None, equal weights)
            preprocessors: Preprocessors for each model
            device: Device for inference
            confidence_threshold: Threshold for binary classification
        """
        self.models = models
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Initialize weights
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            self.weights = weights
            # Normalize weights
            total = sum(self.weights)
            self.weights = [w / total for w in self.weights]
        
        # Initialize preprocessors
        if preprocessors is None:
            self.preprocessors = [ImagePreprocessor() for _ in models]
        else:
            self.preprocessors = preprocessors
        
        # Create individual predictors
        self.predictors = []
        for model, preprocessor in zip(self.models, self.preprocessors):
            predictor = DeepfakePredictor(
                model=model,
                preprocessor=preprocessor,
                device=self.device,
                confidence_threshold=confidence_threshold
            )
            self.predictors.append(predictor)
    
    def predict_image(self, image: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Predict using ensemble of models.
        
        Args:
            image: Image path or numpy array
            
        Returns:
            Dictionary with ensemble prediction results
        """
        start_time = time.time()
        
        # Get predictions from all models
        individual_predictions = []
        fake_probs = []
        confidences = []
        
        for predictor in self.predictors:
            result = predictor.predict_image(image)
            individual_predictions.append(result)
            fake_probs.append(result['fake_probability'])
            confidences.append(result['confidence'])
        
        # Weighted ensemble
        weighted_fake_prob = sum(prob * weight for prob, weight in zip(fake_probs, self.weights))
        weighted_real_prob = 1.0 - weighted_fake_prob
        
        # Final prediction
        ensemble_prediction = 'fake' if weighted_fake_prob > self.confidence_threshold else 'real'
        ensemble_confidence = max(weighted_fake_prob, weighted_real_prob)
        
        # Uncertainty estimation
        uncertainty = np.std(fake_probs)  # Standard deviation as uncertainty measure
        
        inference_time = time.time() - start_time
        
        return {
            'prediction': ensemble_prediction,
            'fake_probability': weighted_fake_prob,
            'real_probability': weighted_real_prob,
            'confidence': ensemble_confidence,
            'uncertainty': uncertainty,
            'individual_predictions': individual_predictions,
            'model_weights': self.weights,
            'inference_time': inference_time,
            'binary_prediction': int(weighted_fake_prob > self.confidence_threshold)
        }
    
    def predict_video(self, video_path: str, frame_sampling: str = 'uniform',
                     max_frames: int = 16) -> Dict[str, Any]:
        """
        Predict video using ensemble of models.
        
        Args:
            video_path: Path to video file
            frame_sampling: Frame sampling strategy
            max_frames: Maximum number of frames to process
            
        Returns:
            Dictionary with ensemble prediction results
        """
        start_time = time.time()
        
        # Get predictions from all models
        individual_results = []
        
        for predictor in self.predictors:
            result = predictor.predict_video(video_path, frame_sampling, max_frames)
            individual_results.append(result)
        
        # Ensemble video-level predictions
        if all('average_fake_probability' in result for result in individual_results):
            avg_fake_probs = [result['average_fake_probability'] for result in individual_results]
            weighted_avg_fake_prob = sum(prob * weight for prob, weight in zip(avg_fake_probs, self.weights))
            
            ensemble_prediction = 'fake' if weighted_avg_fake_prob > self.confidence_threshold else 'real'
            ensemble_confidence = max(weighted_avg_fake_prob, 1.0 - weighted_avg_fake_prob)
            uncertainty = np.std(avg_fake_probs)
            
            inference_time = time.time() - start_time
            
            return {
                'prediction': ensemble_prediction,
                'average_fake_probability': weighted_avg_fake_prob,
                'confidence': ensemble_confidence,
                'uncertainty': uncertainty,
                'individual_results': individual_results,
                'model_weights': self.weights,
                'inference_time': inference_time,
                'binary_prediction': int(weighted_avg_fake_prob > self.confidence_threshold)
            }
        else:
            # Handle errors
            return {
                'prediction': 'error',
                'error_message': 'One or more models failed',
                'individual_results': individual_results,
                'inference_time': time.time() - start_time
            }
    
    def get_ensemble_info(self) -> Dict[str, Any]:
        """Get information about the ensemble."""
        model_info = []
        
        for i, predictor in enumerate(self.predictors):
            info = predictor.get_model_info()
            info['weight'] = self.weights[i]
            model_info.append(info)
        
        total_params = sum(info['total_parameters'] for info in model_info)
        
        return {
            'num_models': len(self.models),
            'model_info': model_info,
            'total_parameters': total_params,
            'ensemble_weights': self.weights,
            'device': str(self.device),
            'confidence_threshold': self.confidence_threshold
        }





