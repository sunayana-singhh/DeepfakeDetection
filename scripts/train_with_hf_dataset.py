#!/usr/bin/env python3
"""
Training Script for Deepfake Detection using Hugging Face Dataset
================================================================

This script trains a deepfake detection model using the DeepFakeFace dataset
from Hugging Face.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
import numpy as np
from pathlib import Path
import logging
from datasets import load_dataset
from PIL import Image
import io

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HFDeepfakeDataset:
    """Dataset class for Hugging Face DeepFakeFace dataset."""
    
    def __init__(self, dataset, transform=None, split='train'):
        self.dataset = dataset
        self.transform = transform
        self.split = split
        
        # Get the split
        if split == 'train':
            self.data = dataset['train']
        else:
            # For validation, we'll use a portion of training data
            self.data = dataset['train'].select(range(len(dataset['train']) // 10))
        
        logger.info(f"Loaded {split} split with {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        try:
            # Get image and label from dataset
            sample = self.data[idx]
            
            # Handle different possible formats
            if 'image' in sample:
                image = sample['image']
            elif 'img' in sample:
                image = sample['img']
            else:
                # If no image field, try to find any image-like field
                image_fields = [k for k in sample.keys() if 'image' in k.lower() or 'img' in k.lower()]
                if image_fields:
                    image = sample[image_fields[0]]
                else:
                    raise ValueError(f"No image field found in sample: {sample.keys()}")
            
            # Convert to PIL Image if needed
            if isinstance(image, bytes):
                image = Image.open(io.BytesIO(image)).convert('RGB')
            elif hasattr(image, 'convert'):
                image = image.convert('RGB')
            else:
                raise ValueError(f"Unexpected image format: {type(image)}")
            
            # Get label - try different possible label fields
            if 'label' in sample:
                label = sample['label']
            elif 'class' in sample:
                label = sample['class']
            elif 'category' in sample:
                label = sample['category']
            else:
                # Default to 0 (real) if no label found
                label = 0
            
            # Ensure label is an integer
            if isinstance(label, str):
                # Convert string labels to integers
                label_map = {'real': 0, 'fake': 1, '0': 0, '1': 1}
                label = label_map.get(label.lower(), 0)
            else:
                label = int(label)
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            return image, label
            
        except Exception as e:
            logger.warning(f"Error loading sample {idx}: {e}")
            # Return a placeholder image
            placeholder = torch.zeros(3, 224, 224)
            return placeholder, 0

def create_model():
    """Create a ResNet model for deepfake detection."""
    model = models.resnet50(pretrained=True)
    
    # Modify the final layer for binary classification
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 2)  # 2 classes: real (0) and fake (1)
    )
    
    return model

def train_model(model, train_loader, val_loader, num_epochs=10, device='cpu'):
    """Train the model."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    model.to(device)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Progress update every 100 batches
            if batch_idx % 100 == 0:
                logger.info(f'Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx}/{len(train_loader)}] '
                          f'Loss: {loss.item():.4f}')
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        scheduler.step()
        
        logger.info(f'Epoch [{epoch+1}/{num_epochs}]')
        logger.info(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        logger.info('-' * 50)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = "results/best_deepfake_model.pth"
            os.makedirs("results", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc
            }, best_model_path)
            logger.info(f"✅ New best model saved with {val_acc:.2f}% validation accuracy!")
    
    return model

def main():
    """Main training function."""
    logger.info("🚀 Starting Deepfake Detection Training with Hugging Face Dataset")
    
    # Check if Hugging Face datasets is available
    try:
        import datasets
        logger.info("✅ Hugging Face datasets library found")
    except ImportError:
        logger.error("❌ Hugging Face datasets library not found. Install with:")
        logger.error("   pip install datasets")
        return
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        # Load the dataset
        logger.info("Loading DeepFakeFace dataset from Hugging Face...")
        dataset = load_dataset("OpenRL/DeepFakeFace")
        
        logger.info(f"Dataset loaded successfully!")
        logger.info(f"Available splits: {list(dataset.keys())}")
        logger.info(f"Training samples: {len(dataset['train'])}")
        
        # Create datasets
        train_dataset = HFDeepfakeDataset(dataset, transform=transform, split='train')
        val_dataset = HFDeepfakeDataset(dataset, transform=val_transform, split='val')
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")
        
        # Create model
        logger.info("Creating ResNet-50 model...")
        model = create_model()
        
        # Print model summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        
        # Train model
        logger.info("Starting training...")
        trained_model = train_model(model, train_loader, val_loader, num_epochs=20, device=device)
        
        # Save final model
        final_model_path = "results/final_deepfake_model.pth"
        torch.save(trained_model.state_dict(), final_model_path)
        logger.info(f"✅ Final model saved to: {final_model_path}")
        
        logger.info("🎉 Training completed!")
        logger.info("\n📋 Next steps:")
        logger.info("1. Use the saved model for inference")
        logger.info("2. Test on new images/videos")
        logger.info("3. Fine-tune hyperparameters if needed")
        
    except Exception as e:
        logger.error(f"❌ Error loading dataset: {e}")
        logger.info("Make sure you have the dataset downloaded or internet connection available")
        return

if __name__ == "__main__":
    main()
