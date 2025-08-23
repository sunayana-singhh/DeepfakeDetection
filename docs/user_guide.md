# User Guide - Deepfake Detection System

## Table of Contents
1. [Getting Started](#getting-started)
2. [Installation](#installation)
3. [Using the Web Interface](#using-the-web-interface)
4. [Python API Usage](#python-api-usage)
5. [Command Line Interface](#command-line-interface)
6. [Model Training](#model-training)
7. [Advanced Features](#advanced-features)
8. [Troubleshooting](#troubleshooting)

## Getting Started

The Deepfake Detection System provides multiple interfaces for detecting manipulated media:

- **Web Interface**: User-friendly web application for uploading and analyzing files
- **Python API**: Programmatic access for integration into other applications
- **Command Line**: Batch processing and automation scripts
- **REST API**: HTTP endpoints for web services

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended for better performance)
- FFmpeg for video processing
- At least 8GB RAM (16GB recommended)

### Quick Installation

```bash
# Clone the repository
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download face landmark predictor (optional, for face detection)
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
```

### Docker Installation

```bash
# Build and run with Docker Compose
docker-compose up -d

# Or build manually
docker build -t deepfake-detection .
docker run -p 5000:5000 -v $(pwd)/models:/app/models deepfake-detection
```

## Using the Web Interface

### Starting the Web Application

```bash
# Start the Flask development server
python web_app/app.py

# Or use Gunicorn for production
gunicorn --bind 0.0.0.0:5000 --workers 4 web_app.app:create_app()
```

Navigate to `http://localhost:5000` to access the web interface.

### Web Interface Features

#### 1. File Upload
- **Supported formats**: JPEG, PNG, GIF (images), MP4, AVI, MOV (videos)
- **Maximum file size**: 500MB
- **Batch upload**: Multiple files can be processed simultaneously

#### 2. Real-time Detection
- Live webcam feed analysis
- Real-time confidence scoring
- Frame-by-frame analysis for videos

#### 3. Results Dashboard
- Prediction confidence scores
- Visual explanations (heatmaps)
- Processing time statistics
- Historical results

#### 4. API Access
- RESTful endpoints for programmatic access
- Batch processing capabilities
- JSON response format

### Using the Upload Interface

1. **Navigate to Upload Page**: Click "Upload File" from the main menu
2. **Select File**: Choose an image or video file from your device
3. **Upload and Process**: Click "Upload" to start the analysis
4. **View Results**: Review the prediction results and confidence scores

### Understanding Results

**Prediction Classes:**
- **Real**: Content appears to be authentic
- **Fake**: Content appears to be manipulated/deepfake

**Confidence Scores:**
- **High Confidence (>0.8)**: Strong prediction
- **Medium Confidence (0.5-0.8)**: Moderate prediction
- **Low Confidence (<0.5)**: Uncertain prediction

## Python API Usage

### Basic Usage

```python
from src.models.model_factory import ModelFactory
from src.inference.predictor import DeepfakePredictor

# Create a model
model = ModelFactory.create_model('resnet_deepfake')
predictor = DeepfakePredictor(model)

# Predict on an image
result = predictor.predict_image('path/to/image.jpg')
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.3f}")
print(f"Fake probability: {result['fake_probability']:.3f}")

# Predict on a video
result = predictor.predict_video('path/to/video.mp4')
print(f"Average fake probability: {result['average_fake_probability']:.3f}")
```

### Using Pre-trained Models

```python
# Load a pre-trained model
model = ModelFactory.load_pretrained_model(
    model_name='resnet_deepfake',
    checkpoint_path='checkpoints/best_model.pth'
)
predictor = DeepfakePredictor(model)
```

### Ensemble Predictions

```python
from src.inference.predictor import EnsemblePredictor

# Create multiple models
models = [
    ModelFactory.create_model('resnet_deepfake'),
    ModelFactory.create_model('efficientnet_deepfake'),
    ModelFactory.create_model('vit_deepfake')
]

# Create ensemble predictor
ensemble = EnsemblePredictor(models, weights=[0.4, 0.4, 0.2])

# Make prediction
result = ensemble.predict_image('path/to/image.jpg')
print(f"Ensemble prediction: {result['prediction']}")
print(f"Uncertainty: {result['uncertainty']:.3f}")
```

### Batch Processing

```python
# Process multiple images
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = predictor.predict_batch(image_paths, batch_size=32)

for path, result in zip(image_paths, results):
    print(f"{path}: {result['prediction']} (conf: {result['confidence']:.3f})")
```

## Command Line Interface

### Basic Commands

```bash
# Train a model
python -m src.cli.train --config configs/training_config.yaml

# Evaluate a model
python -m src.cli.evaluate --model checkpoints/best_model.pth --data data/test/

# Run inference
python -m src.cli.predict --model checkpoints/best_model.pth --input image.jpg

# Batch processing
python -m src.cli.batch_predict --model checkpoints/best_model.pth --input_dir data/images/ --output results.json
```

### Advanced CLI Usage

```bash
# Train with specific GPU
CUDA_VISIBLE_DEVICES=0 python -m src.cli.train --config configs/training_config.yaml

# Evaluate with detailed metrics
python -m src.cli.evaluate --model checkpoints/best_model.pth --data data/test/ --detailed --save_results

# Convert model to ONNX
python -m src.cli.convert_model --model checkpoints/best_model.pth --format onnx --output model.onnx
```

## Model Training

### Preparing Data

Organize your dataset in the following structure:
```
data/
├── train/
│   ├── real/
│   └── fake/
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

### Training Configuration

Edit `configs/training_config.yaml` to customize training parameters:

```yaml
model:
  name: "resnet_deepfake"
  variant: "resnet50"
  num_classes: 2
  pretrained: true

training:
  batch_size: 32
  num_epochs: 100
  learning_rate: 0.001
  
data:
  data_path: "data/"
  image_size: [224, 224]
  augmentation:
    enabled: true
```

### Running Training

```bash
# Start training
python -m src.training.train_model --config configs/training_config.yaml

# Resume from checkpoint
python -m src.training.train_model --config configs/training_config.yaml --resume checkpoints/last.pth

# Distributed training
python -m torch.distributed.launch --nproc_per_node=2 src/training/train_model.py --config configs/training_config.yaml
```

### Monitoring Training

#### TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```

#### Weights & Biases
Set `wandb.enabled: true` in the config file and configure your W&B credentials.

## Advanced Features

### Explainable AI

```python
from src.advanced_features.explainable_ai import LIMEExplainer, SHAPExplainer

# LIME explanations
lime_explainer = LIMEExplainer(predictor)
explanation = lime_explainer.explain_image('image.jpg')
lime_explainer.visualize_explanation(explanation, save_path='lime_explanation.png')

# SHAP explanations
shap_explainer = SHAPExplainer(predictor)
shap_values = shap_explainer.explain_image('image.jpg')
shap_explainer.visualize_explanation(shap_values, save_path='shap_explanation.png')
```

### Adversarial Robustness

```python
from src.advanced_features.adversarial_defense import AdversarialDefense

# Test adversarial robustness
defense = AdversarialDefense(predictor)
robustness_score = defense.evaluate_robustness('image.jpg')
print(f"Robustness score: {robustness_score:.3f}")
```

### Blockchain Verification

```python
from src.advanced_features.blockchain import BlockchainVerification

# Initialize blockchain verifier
verifier = BlockchainVerification()

# Store prediction result on blockchain
tx_hash = verifier.store_prediction(result, 'image.jpg')
print(f"Stored on blockchain: {tx_hash}")

# Verify result
is_valid = verifier.verify_prediction(tx_hash, result)
print(f"Verification status: {is_valid}")
```

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce batch size
export BATCH_SIZE=16

# Use gradient checkpointing
export GRADIENT_CHECKPOINTING=true

# Enable mixed precision
export USE_AMP=true
```

#### 2. Model Loading Errors
```python
# Check model compatibility
model_info = ModelFactory.get_model_info('resnet_deepfake')
print(model_info)

# Load with specific device
device = torch.device('cpu')  # Force CPU if GPU issues
model = ModelFactory.create_model('resnet_deepfake', device=device)
```

#### 3. Web Application Issues
```bash
# Check dependencies
pip install -r requirements.txt

# Clear cache
rm -rf __pycache__/ .cache/

# Check logs
tail -f logs/deepfake_web.log
```

#### 4. Video Processing Issues
```bash
# Install FFmpeg
sudo apt-get install ffmpeg  # Ubuntu/Debian
brew install ffmpeg          # macOS

# Check video codec support
ffmpeg -codecs | grep h264
```

### Performance Optimization

#### 1. Model Optimization
```python
# Use TensorRT for NVIDIA GPUs
from src.advanced_features.optimization import TensorRTOptimizer

optimizer = TensorRTOptimizer()
optimized_model = optimizer.optimize(model)
```

#### 2. Batch Processing
```python
# Optimize batch size for your hardware
optimal_batch_size = predictor.find_optimal_batch_size()
results = predictor.predict_batch(images, batch_size=optimal_batch_size)
```

#### 3. Memory Management
```python
# Enable memory-efficient mode
predictor.enable_memory_efficient_mode()

# Clear cache periodically
torch.cuda.empty_cache()
```

### Getting Help

- **Documentation**: Check the full documentation at `/docs/`
- **GitHub Issues**: Report bugs or request features
- **Community Forum**: Join discussions and ask questions
- **Email Support**: Contact the development team

### Contributing

We welcome contributions! Please see our [Contributing Guidelines](../CONTRIBUTING.md) for details on how to submit pull requests, report issues, and suggest improvements.





