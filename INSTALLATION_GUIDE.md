# Installation Guide - Deepfake Detection System

## Quick Fix for Current Issue

You're encountering a `dlib` installation error because CMake is missing. Here are several solutions:

### Option 1: Install CMake and Build dlib (Recommended)

**For macOS:**
```bash
# Install CMake using Homebrew
brew install cmake

# Verify installation
cmake --version

# Now install dlib
pip install dlib
```

**For Ubuntu/Debian:**
```bash
# Install CMake
sudo apt-get update
sudo apt-get install cmake build-essential

# Install dlib
pip install dlib
```

**For CentOS/RHEL:**
```bash
# Install CMake
sudo yum install cmake gcc-c++

# Install dlib
pip install dlib
```

### Option 2: Use Conda (Easiest)

```bash
# Install dlib via conda (pre-compiled)
conda install -c conda-forge dlib

# Then install remaining requirements
pip install -r requirements.txt --ignore-installed dlib
```

### Option 3: Modified Requirements (No Face Detection)

If you don't need face detection features, you can use this modified requirements file:

```bash
# Create a new requirements file without problematic packages
cp requirements.txt requirements_minimal.txt
```

Then edit `requirements_minimal.txt` and remove or comment out these lines:
```
# face-recognition>=1.3.0
# dlib>=19.24.0
```

Install with:
```bash
pip install -r requirements_minimal.txt
```

## Complete Installation Guide

### Prerequisites

**System Requirements:**
- Python 3.8 or higher
- 8GB RAM minimum (16GB recommended)
- CUDA-capable GPU (optional but recommended)

**System Dependencies:**

**macOS:**
```bash
# Install Xcode command line tools
xcode-select --install

# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install required system packages
brew install cmake ffmpeg pkg-config
```

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    pkg-config \
    libopencv-dev \
    libgtk-3-dev \
    libboost-all-dev \
    ffmpeg \
    python3-dev \
    python3-pip
```

**CentOS/RHEL:**
```bash
sudo yum groupinstall "Development Tools"
sudo yum install -y cmake opencv-devel gtk3-devel boost-devel ffmpeg python3-devel
```

### Step-by-Step Installation

#### 1. Clone and Setup Environment

```bash
# Clone the repository
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate
```

#### 2. Install Dependencies

**Option A: Full Installation (with face detection)**
```bash
# Install CMake first (if not already installed)
# macOS:
brew install cmake
# Ubuntu:
sudo apt-get install cmake

# Install all dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

**Option B: Conda Installation**
```bash
# Create conda environment
conda create -n deepfake python=3.10
conda activate deepfake

# Install conda packages first
conda install -c conda-forge dlib opencv pytorch torchvision torchaudio

# Install remaining packages with pip
pip install -r requirements.txt --ignore-installed dlib opencv-python torch torchvision torchaudio
```

**Option C: Docker Installation (Recommended for Production)**
```bash
# Build and run with Docker
docker-compose up --build
```

#### 3. Download Additional Models (Optional)

```bash
# Download dlib face landmark predictor
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2

# Create models directory
mkdir -p models
```

#### 4. Verify Installation

```bash
# Test basic imports
python -c "
import torch
import cv2
import numpy as np
print('✓ Core dependencies installed successfully')

try:
    import dlib
    print('✓ dlib installed successfully')
except ImportError:
    print('⚠ dlib not installed (face detection disabled)')

try:
    from src.models.model_factory import ModelFactory
    print('✓ Project modules imported successfully')
except ImportError as e:
    print(f'✗ Import error: {e}')
"
```

#### 5. Test Web Application

```bash
# Start the web application
python web_app/app.py

# Open browser and navigate to: http://localhost:5000
```

## Troubleshooting Common Issues

### Issue 1: dlib CMake Error (Current Issue)

**Error:** `CMake is not installed on your system!`

**Solutions:**
1. Install CMake: `brew install cmake` (macOS) or `sudo apt-get install cmake` (Ubuntu)
2. Use conda: `conda install -c conda-forge dlib`
3. Skip face detection features by removing dlib from requirements

### Issue 2: CUDA/GPU Issues

**Error:** CUDA out of memory or GPU not detected

**Solutions:**
```bash
# Check CUDA installation
nvidia-smi

# Force CPU mode if needed
export CUDA_VISIBLE_DEVICES=""

# Or set in Python:
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

### Issue 3: OpenCV Issues

**Error:** OpenCV import errors

**Solutions:**
```bash
# Uninstall conflicting opencv packages
pip uninstall opencv-python opencv-contrib-python opencv-python-headless

# Reinstall specific version
pip install opencv-python==4.8.0.76
```

### Issue 4: PyTorch Issues

**Error:** PyTorch CUDA version mismatch

**Solutions:**
```bash
# Check your CUDA version
nvidia-smi

# Install appropriate PyTorch version
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Issue 5: Memory Issues

**Error:** Out of memory during training/inference

**Solutions:**
```bash
# Reduce batch size
export BATCH_SIZE=8

# Enable gradient checkpointing
export GRADIENT_CHECKPOINTING=true

# Use mixed precision
export USE_AMP=true
```

## Alternative Installation Methods

### Method 1: Minimal Installation (No Face Detection)

Create `requirements_minimal.txt`:
```txt
# Core ML/AI Libraries
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0
transformers>=4.30.0

# Computer Vision (without face detection)
opencv-python>=4.8.0
Pillow>=9.5.0
scikit-image>=0.21.0
albumentations>=1.3.1

# Data Processing
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.3.0

# Web Framework
Flask>=2.3.0
gunicorn>=21.0.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Utilities
PyYAML>=6.0
tqdm>=4.65.0
```

Install with:
```bash
pip install -r requirements_minimal.txt
```

### Method 2: Development Installation

```bash
# Install in development mode
pip install -e .

# Install development dependencies
pip install -e ".[dev]"
```

### Method 3: Docker Development

```bash
# Use development Docker compose
docker-compose -f docker-compose.dev.yml up --build
```

## Environment Variables

Create a `.env` file in the project root:

```bash
# Model configuration
MODEL_PATH=models/best_model.pth
MODEL_NAME=resnet_deepfake

# Flask configuration
FLASK_ENV=development
SECRET_KEY=your-secret-key-here

# Upload configuration
UPLOAD_FOLDER=uploads
RESULTS_FOLDER=results
MAX_CONTENT_LENGTH=500000000

# GPU configuration
CUDA_VISIBLE_DEVICES=0

# Logging
LOG_LEVEL=INFO
```

## Performance Optimization

### For macOS with Apple Silicon

```bash
# Install optimized packages for Apple Silicon
pip install --upgrade pip
pip install torch torchvision torchaudio

# Use Metal Performance Shaders if available
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### For Windows

```bash
# Install Visual Studio Build Tools if needed
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Next Steps

After successful installation:

1. **Test the system**: Run `python web_app/app.py`
2. **Explore examples**: Check the `examples/` directory
3. **Read documentation**: See `docs/user_guide.md`
4. **Train your first model**: Follow the training guide

## Getting Help

If you continue to have installation issues:

1. **Check the logs**: Look for specific error messages
2. **Create an issue**: Report installation problems on GitHub
3. **Join the community**: Ask questions in discussions
4. **Contact support**: Email for direct assistance

Remember: The face detection features (dlib) are optional. The core deepfake detection functionality will work without them!





