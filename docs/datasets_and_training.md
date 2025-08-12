# Datasets and Training Guide for Deepfake Detection

## 📊 Popular Deepfake Detection Datasets

### 1. **FaceForensics++ (Recommended for Beginners)**
- **Size**: ~1.8M frames from 4,000 videos
- **Quality**: Multiple compression levels (c0, c23, c40)
- **Manipulation Types**: Deepfakes, Face2Face, FaceSwap, NeuralTextures
- **License**: Academic use
- **Download**: [GitHub Repository](https://github.com/ondyari/FaceForensics)

```bash
# Download script
git clone https://github.com/ondyari/FaceForensics.git
cd FaceForensics
python download.py -d deepfakes -c c23 -t videos
```

### 2. **DFDC (Deepfake Detection Challenge)**
- **Size**: 124,000 videos (100GB+)
- **Quality**: High-resolution, diverse demographics
- **Manipulation Types**: Various deepfake techniques
- **License**: Competition license
- **Download**: [Kaggle Competition](https://www.kaggle.com/c/deepfake-detection-challenge)

### 3. **CelebDF**
- **Size**: 5,639 videos
- **Quality**: High-quality celebrity deepfakes
- **Manipulation Types**: Advanced deepfakes
- **License**: Research use
- **Download**: [Official Site](https://github.com/yuezunli/celeb-deepfakeforensics)

### 4. **DeeperForensics-1.0**
- **Size**: 60,000+ videos
- **Quality**: High-resolution (DF-1.0)
- **Manipulation Types**: High-quality face swapping
- **License**: Research use
- **Download**: [Project Page](https://github.com/EndlessSora/DeeperForensics-1.0)

### 5. **DFFD (Diverse Fake Face Dataset)**
- **Size**: 58,703 images
- **Quality**: Various generation methods
- **Manipulation Types**: Multiple GAN-based methods
- **License**: Research use
- **Download**: [GitHub](https://github.com/danmohaha/DFFD)

## 🚀 Quick Start: Download and Setup Datasets

### Option 1: Demo Dataset (Fastest Start)
```bash
# Create demo dataset structure with sample images
python scripts/download_datasets.py --dataset demo --verify

# Start training immediately
python scripts/train_model.py --data-path data/demo_dataset --epochs 5
```

### Option 2: Real Datasets (Production)

#### FaceForensics++ Setup
```bash
# 1. Register and get download script
git clone https://github.com/ondyari/FaceForensics.git
cd FaceForensics

# 2. Download compressed videos (smaller download)
python download.py -d deepfakes -c c23 -t videos

# 3. Extract frames for training
python extract_frames.py --input_dir downloaded_videos --output_dir ../data/faceforensics
```

#### DFDC Setup
```bash
# 1. Register at Kaggle competition
# 2. Download using Kaggle API
pip install kaggle
kaggle competitions download -c deepfake-detection-challenge

# 3. Extract and organize
python scripts/organize_dfdc.py --input dfdc.zip --output data/dfdc
```

## 🎯 Training Your Model

### Quick Training Commands

#### Basic Training (5 minutes)
```bash
# Train ResNet-18 on demo data
python scripts/train_model.py \
    --model resnet_deepfake \
    --data-path data/demo_dataset \
    --epochs 10 \
    --batch-size 16
```

#### GPU Training (30 minutes)
```bash
# Train EfficientNet-B4 with GPU
python scripts/train_model.py \
    --model efficientnet_deepfake \
    --data-path data/faceforensics \
    --epochs 50 \
    --batch-size 32 \
    --lr 0.001
```

#### Production Training (Several hours)
```bash
# Train with full configuration
python scripts/train_model.py \
    --config configs/training_config.yaml \
    --data-path data/faceforensics
```

### Training Configuration Examples

#### Basic Config (`configs/basic_training.yaml`)
```yaml
model:
  name: "resnet_deepfake"
  variant: "resnet18"
  num_classes: 2
  pretrained: true

training:
  batch_size: 16
  num_epochs: 20
  learning_rate: 0.001
  
data:
  data_path: "data/demo_dataset"
  image_size: [224, 224]
```

#### Advanced Config (`configs/advanced_training.yaml`)
```yaml
model:
  name: "efficientnet_deepfake"
  variant: "b4"
  num_classes: 2
  pretrained: true
  dropout_rate: 0.5

training:
  batch_size: 32
  num_epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
  
  optimizer:
    name: "adamw"
    beta1: 0.9
    beta2: 0.999
    
  scheduler:
    name: "cosine"
    min_lr: 1e-6

data:
  data_path: "data/faceforensics"
  image_size: [224, 224]
  augmentation:
    enabled: true
    horizontal_flip: 0.5
    rotation: 15
    brightness: 0.2
```

## 📁 Data Organization

### Required Directory Structure
```
data/
├── your_dataset/
│   ├── train/
│   │   ├── real/           # Real images/videos
│   │   └── fake/           # Fake images/videos  
│   ├── val/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
└── info.json              # Dataset metadata
```

### Supported File Formats
- **Images**: JPG, JPEG, PNG, GIF
- **Videos**: MP4, AVI, MOV, MKV

## 🎮 Training Workflows

### 1. Rapid Prototyping (15 minutes)
```bash
# Setup demo data
python scripts/download_datasets.py --dataset demo

# Quick training
python scripts/train_model.py \
    --data-path data/demo_dataset \
    --model resnet_deepfake \
    --epochs 5 \
    --batch-size 8

# Test the model
python web_app/app_simple.py
# Upload test images at http://localhost:8080
```

### 2. Development Training (2-4 hours)
```bash
# Download sample from real dataset
python scripts/download_datasets.py --dataset faceforensics

# Train with better model
python scripts/train_model.py \
    --data-path data/faceforensics \
    --model efficientnet_deepfake \
    --epochs 30 \
    --batch-size 16

# Evaluate results
python scripts/evaluate_model.py \
    --model checkpoints/best_model.pth \
    --data data/faceforensics/test
```

### 3. Production Training (8+ hours)
```bash
# Use full dataset and advanced config
python scripts/train_model.py \
    --config configs/production_config.yaml

# Multi-GPU training
python -m torch.distributed.launch \
    --nproc_per_node=2 \
    scripts/train_model.py \
    --config configs/distributed_config.yaml
```

## 📊 Model Performance Guidelines

### Expected Results by Dataset Size

| Dataset Size | Model | Training Time | Expected AUC |
|-------------|-------|---------------|--------------|
| Demo (50 images) | ResNet-18 | 5 min | 0.60-0.70 |
| Small (1K images) | ResNet-50 | 30 min | 0.75-0.85 |
| Medium (10K images) | EfficientNet-B4 | 2 hours | 0.85-0.92 |
| Large (100K+ images) | Ensemble | 8+ hours | 0.92-0.98 |

### Hardware Recommendations

| Use Case | CPU | RAM | GPU | Storage |
|----------|-----|-----|-----|---------|
| Demo/Learning | Any | 8GB | Optional | 10GB |
| Development | 4+ cores | 16GB | GTX 1060+ | 100GB |
| Production | 8+ cores | 32GB | RTX 3080+ | 500GB+ |

## 🔧 Troubleshooting Training Issues

### Common Problems and Solutions

#### 1. Out of Memory
```bash
# Reduce batch size
python scripts/train_model.py --batch-size 8

# Use gradient checkpointing
export GRADIENT_CHECKPOINTING=true

# Enable mixed precision
export USE_AMP=true
```

#### 2. Slow Training
```bash
# Use smaller model
python scripts/train_model.py --model resnet_deepfake

# Reduce image size
python scripts/train_model.py --image-size 128

# Use fewer workers
python scripts/train_model.py --num-workers 2
```

#### 3. Poor Performance
```bash
# Increase dataset size
python scripts/download_datasets.py --dataset faceforensics

# Use data augmentation
python scripts/train_model.py --config configs/augmented_training.yaml

# Try ensemble training
python scripts/train_ensemble.py
```

#### 4. Data Loading Errors
```bash
# Verify dataset structure
python scripts/download_datasets.py --verify --data-dir data/your_dataset

# Check file permissions
chmod -R 755 data/

# Validate image files
python scripts/validate_dataset.py --data-path data/your_dataset
```

## 📈 Monitoring Training

### TensorBoard Monitoring
```bash
# Start TensorBoard
tensorboard --logdir logs/

# Open browser to: http://localhost:6006
```

### Weights & Biases (Optional)
```bash
# Install W&B
pip install wandb

# Configure
wandb login

# Enable in config
# wandb:
#   enabled: true
#   project: "deepfake-detection"
```

### Real-time Monitoring
```bash
# Watch training logs
tail -f logs/training.log

# Monitor GPU usage
watch -n 1 nvidia-smi

# Monitor system resources
htop
```

## 🎯 Custom Use Cases

### Face Swap Detection
```yaml
# Focus on face-swap specific features
data:
  preprocessing:
    face_detection: true
    face_alignment: true
    crop_margin: 0.3

model:
  name: "xception_deepfake"  # Good for face manipulation
  
training:
  augmentation:
    face_specific: true
```

### Video Deepfakes
```yaml
# Temporal modeling for videos
model:
  name: "lstm_deepfake"
  input_size: 2048
  sequence_length: 16

data:
  data_type: "video"
  frame_sampling: "uniform"
  max_frames: 16
```

### Real-time Detection
```yaml
# Optimized for speed
model:
  name: "efficientnet_deepfake"
  variant: "b0"  # Fastest variant
  
training:
  optimization:
    quantization: true
    pruning: true
    
deployment:
  format: "onnx"
  batch_size: 1
```

## 🚀 Next Steps

1. **Start with demo**: `python scripts/download_datasets.py --dataset demo`
2. **Quick training**: `python scripts/train_model.py --epochs 5`
3. **Test your model**: Upload images to web interface
4. **Scale up**: Download real datasets and train production models
5. **Deploy**: Use Docker for production deployment

## 📚 Additional Resources

- **Papers**: [FaceForensics++](https://arxiv.org/abs/1901.08971), [DFDC](https://arxiv.org/abs/2006.07397)
- **Competitions**: [DFDC](https://www.kaggle.com/c/deepfake-detection-challenge)
- **Tools**: [DeepFaceLab](https://github.com/iperov/DeepFaceLab), [FaceSwap](https://github.com/deepfakes/faceswap)
- **Benchmarks**: [DeeperForensics](https://github.com/EndlessSora/DeeperForensics-1.0)

