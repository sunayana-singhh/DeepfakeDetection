# API Reference - Deepfake Detection System

## Table of Contents
1. [Python API](#python-api)
2. [REST API](#rest-api)
3. [Model Factory](#model-factory)
4. [Data Processing](#data-processing)
5. [Training API](#training-api)
6. [Evaluation API](#evaluation-api)
7. [Advanced Features](#advanced-features)

## Python API

### Core Classes

#### DeepfakePredictor

Main class for deepfake detection inference.

```python
class DeepfakePredictor:
    def __init__(
        self,
        model: nn.Module,
        preprocessor: Optional[Any] = None,
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5
    )
```

**Parameters:**
- `model`: Trained PyTorch model
- `preprocessor`: Data preprocessor instance
- `device`: Device for inference (auto-detected if None)
- `confidence_threshold`: Threshold for binary classification

**Methods:**

##### predict_image()
```python
def predict_image(self, image: Union[str, np.ndarray]) -> Dict[str, Any]
```

Predict deepfake probability for a single image.

**Parameters:**
- `image`: Image path (str) or numpy array

**Returns:**
```python
{
    'prediction': str,           # 'real' or 'fake'
    'fake_probability': float,   # Probability of being fake
    'real_probability': float,   # Probability of being real
    'confidence': float,         # Max probability
    'inference_time': float,     # Processing time in seconds
    'binary_prediction': int     # 0 for real, 1 for fake
}
```

##### predict_video()
```python
def predict_video(
    self,
    video_path: str,
    frame_sampling: str = 'uniform',
    max_frames: int = 16
) -> Dict[str, Any]
```

Predict deepfake probability for a video.

**Parameters:**
- `video_path`: Path to video file
- `frame_sampling`: Sampling strategy ('uniform', 'random', 'keyframes')
- `max_frames`: Maximum number of frames to process

**Returns:**
```python
{
    'prediction': str,                    # Final prediction
    'average_fake_probability': float,    # Average across frames
    'maximum_fake_probability': float,    # Maximum across frames
    'average_confidence': float,          # Average confidence
    'frame_predictions': List[float],     # Per-frame predictions
    'frame_confidences': List[float],     # Per-frame confidences
    'num_frames_processed': int,          # Number of frames analyzed
    'inference_time': float,              # Total processing time
    'binary_prediction': int              # Final binary prediction
}
```

##### predict_batch()
```python
def predict_batch(
    self,
    inputs: List[Union[str, np.ndarray]],
    batch_size: int = 32
) -> List[Dict[str, Any]]
```

Process multiple images in batches.

**Parameters:**
- `inputs`: List of image paths or numpy arrays
- `batch_size`: Batch size for processing

**Returns:** List of prediction dictionaries (same format as `predict_image`)

#### EnsemblePredictor

Ensemble predictor combining multiple models.

```python
class EnsemblePredictor:
    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        preprocessors: Optional[List[Any]] = None,
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5
    )
```

**Additional Methods:**

##### get_ensemble_info()
```python
def get_ensemble_info(self) -> Dict[str, Any]
```

Returns information about the ensemble configuration.

### Data Processing

#### ImagePreprocessor

```python
class ImagePreprocessor:
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        face_detection: bool = True,
        face_margin: float = 0.2
    )
```

**Methods:**

##### preprocess()
```python
def preprocess(self, image: Union[np.ndarray, str]) -> np.ndarray
```

Main preprocessing pipeline for images.

##### get_transforms()
```python
def get_transforms(self, augment: bool = False) -> transforms.Compose
```

Get PyTorch transforms for data loading.

#### VideoPreprocessor

```python
class VideoPreprocessor:
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        frame_count: int = 16,
        sampling_strategy: str = 'uniform'
    )
```

**Methods:**

##### extract_frames()
```python
def extract_frames(self, video_path: str) -> List[np.ndarray]
```

Extract frames from video file.

##### preprocess_video()
```python
def preprocess_video(self, video_path: str) -> np.ndarray
```

Preprocess entire video.

## REST API

### Authentication

The REST API supports optional authentication:

```bash
# API Key authentication
curl -H "X-API-Key: your-api-key" http://localhost:5000/api/predict

# Bearer token authentication
curl -H "Authorization: Bearer your-token" http://localhost:5000/api/predict
```

### Endpoints

#### POST /api/predict

Predict on a single file.

**Request:**
```bash
curl -X POST \
  -F "file=@image.jpg" \
  http://localhost:5000/api/predict
```

**Response:**
```json
{
  "success": true,
  "filename": "image.jpg",
  "result": {
    "prediction": "fake",
    "fake_probability": 0.85,
    "real_probability": 0.15,
    "confidence": 0.85,
    "inference_time": 0.23,
    "binary_prediction": 1
  }
}
```

#### POST /api/batch_predict

Predict on multiple files.

**Request:**
```bash
curl -X POST \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@video.mp4" \
  http://localhost:5000/api/batch_predict
```

**Response:**
```json
{
  "success": true,
  "results": [
    {
      "filename": "image1.jpg",
      "result": { ... }
    },
    {
      "filename": "image2.jpg", 
      "result": { ... }
    },
    {
      "filename": "video.mp4",
      "result": { ... }
    }
  ],
  "total_processed": 3
}
```

#### GET /api/models

List available models.

**Response:**
```json
{
  "models": [
    {
      "name": "resnet_deepfake",
      "description": "ResNet-based deepfake detector",
      "parameters": 25500000,
      "accuracy": 0.95
    },
    {
      "name": "efficientnet_deepfake",
      "description": "EfficientNet-based detector",
      "parameters": 19200000,
      "accuracy": 0.97
    }
  ]
}
```

#### GET /api/health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0",
  "uptime": 3600
}
```

#### GET /api/stats

Get processing statistics.

**Response:**
```json
{
  "total_predictions": 1250,
  "predictions_today": 45,
  "average_confidence": 0.87,
  "model_info": {
    "name": "resnet_deepfake",
    "total_parameters": 25500000
  }
}
```

### Error Responses

All API endpoints return consistent error responses:

```json
{
  "success": false,
  "error": "Error message",
  "error_code": "ERROR_CODE",
  "details": "Detailed error information"
}
```

**Common Error Codes:**
- `INVALID_FILE_TYPE`: Unsupported file format
- `FILE_TOO_LARGE`: File exceeds size limit
- `MODEL_NOT_LOADED`: Model not available
- `PROCESSING_ERROR`: Error during inference
- `RATE_LIMIT_EXCEEDED`: Too many requests

## Model Factory

### ModelFactory

Factory class for creating and managing models.

```python
class ModelFactory:
    @classmethod
    def create_model(
        cls,
        model_name: str,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None
    ) -> nn.Module
```

**Available Models:**
- `resnet_deepfake`: ResNet-based detector
- `efficientnet_deepfake`: EfficientNet-based detector
- `xception_deepfake`: Xception-based detector
- `vit_deepfake`: Vision Transformer detector
- `lstm_deepfake`: LSTM for video detection
- `video_transformer`: Video Transformer

**Methods:**

##### create_ensemble()
```python
@classmethod
def create_ensemble(
    cls,
    model_configs: List[Dict[str, Any]],
    ensemble_type: str = 'simple',
    ensemble_config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None
) -> nn.Module
```

##### get_model_info()
```python
@classmethod
def get_model_info(cls, model_name: str) -> Dict[str, Any]
```

##### load_pretrained_model()
```python
@classmethod
def load_pretrained_model(
    cls,
    model_name: str,
    checkpoint_path: str,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None
) -> nn.Module
```

## Training API

### Trainer

Main training class with comprehensive features.

```python
class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        criterion: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
        config: Optional[Dict[str, Any]] = None
    )
```

**Methods:**

##### train()
```python
def train(self, num_epochs: int) -> Dict[str, List[Dict[str, float]]]
```

Train the model for specified epochs.

##### evaluate()
```python
def evaluate(self, test_loader: DataLoader) -> Dict[str, float]
```

Evaluate model on test dataset.

##### load_checkpoint()
```python
def load_checkpoint(self, checkpoint_path: str, resume_training: bool = True)
```

Load model from checkpoint.

### Callbacks

Training callbacks for monitoring and control.

#### EarlyStopping
```python
class EarlyStopping(Callback):
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
        monitor: str = 'val_loss'
    )
```

#### ModelCheckpoint
```python
class ModelCheckpoint(Callback):
    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True
    )
```

## Evaluation API

### MetricsCalculator

Calculate comprehensive evaluation metrics.

```python
class MetricsCalculator:
    def calculate_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, float]
```

**Returns:**
```python
{
    'accuracy': float,
    'precision': float,
    'recall': float,
    'f1_score': float,
    'auc': float,
    'specificity': float,
    'sensitivity': float
}
```

### Benchmark

Performance benchmarking utilities.

```python
class Benchmark:
    def __init__(self, model: nn.Module, device: torch.device)
    
    def benchmark_inference(
        self,
        input_shapes: List[Tuple[int, ...]],
        num_iterations: int = 100
    ) -> Dict[str, float]
```

## Advanced Features

### Explainable AI

#### LIMEExplainer
```python
class LIMEExplainer:
    def __init__(self, predictor: DeepfakePredictor)
    
    def explain_image(
        self,
        image_path: str,
        num_samples: int = 1000
    ) -> Any
    
    def visualize_explanation(
        self,
        explanation: Any,
        save_path: str
    )
```

#### SHAPExplainer
```python
class SHAPExplainer:
    def __init__(self, predictor: DeepfakePredictor)
    
    def explain_image(
        self,
        image_path: str,
        background_samples: int = 100
    ) -> np.ndarray
    
    def visualize_explanation(
        self,
        shap_values: np.ndarray,
        save_path: str
    )
```

### Adversarial Defense

#### AdversarialDefense
```python
class AdversarialDefense:
    def __init__(self, predictor: DeepfakePredictor)
    
    def evaluate_robustness(
        self,
        image_path: str,
        attack_types: List[str] = None
    ) -> float
    
    def generate_adversarial_examples(
        self,
        images: List[str],
        attack_type: str = 'fgsm'
    ) -> List[np.ndarray]
```

### Blockchain Verification

#### BlockchainVerification
```python
class BlockchainVerification:
    def __init__(self, network: str = 'ethereum')
    
    def store_prediction(
        self,
        result: Dict[str, Any],
        file_hash: str
    ) -> str
    
    def verify_prediction(
        self,
        transaction_hash: str,
        result: Dict[str, Any]
    ) -> bool
```

## Configuration

### Model Configuration

Example configuration for ResNet model:

```yaml
model:
  name: "resnet_deepfake"
  variant: "resnet50"
  num_classes: 2
  pretrained: true
  dropout_rate: 0.5

optimizer:
  name: "adam"
  learning_rate: 0.001
  weight_decay: 0.0001

scheduler:
  name: "cosine"
  min_lr: 1e-6
```

### Training Configuration

Example training configuration:

```yaml
training:
  batch_size: 32
  num_epochs: 100
  gradient_clip_val: 1.0
  use_amp: true

data:
  image_size: [224, 224]
  num_workers: 8
  augmentation:
    enabled: true
    horizontal_flip: 0.5
    rotation: 15

logging:
  log_every_n_steps: 100
  tensorboard:
    enabled: true
  wandb:
    enabled: false
    project: "deepfake-detection"
```

## Error Handling

### Exception Classes

```python
class DeepfakeDetectionError(Exception):
    """Base exception class"""
    pass

class ModelLoadError(DeepfakeDetectionError):
    """Error loading model"""
    pass

class PreprocessingError(DeepfakeDetectionError):
    """Error during preprocessing"""
    pass

class InferenceError(DeepfakeDetectionError):
    """Error during inference"""
    pass
```

### Usage Example

```python
try:
    result = predictor.predict_image('image.jpg')
except ModelLoadError as e:
    print(f"Model loading failed: {e}")
except PreprocessingError as e:
    print(f"Preprocessing failed: {e}")
except InferenceError as e:
    print(f"Inference failed: {e}")
```





