#!/usr/bin/env python3
"""
Simple Training Script for Deepfake Detection using Imported Files
================================================================

This script trains a simple deepfake detection model using files imported
from your Downloads folder.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImportedDataset(Dataset):
    """Dataset class for imported files."""
    
    def __init__(self, data_dir, transform=None, is_training=True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.is_training = is_training
        
        # Get all image files
        self.image_files = []
        self.labels = []
        
        # For demo purposes, we'll treat all files as "real" (label 0)
        # In a real scenario, you'd need to label your data
        images_dir = self.data_dir / "images"
        if images_dir.exists():
            for img_file in images_dir.glob("*"):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
                    self.image_files.append(str(img_file))
                    self.labels.append(0)  # Treat as real for now
        
        logger.info(f"Found {len(self.image_files)} images")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            logger.warning(f"Error loading {img_path}: {e}")
            # Return a placeholder image
            placeholder = torch.zeros(3, 224, 224)
            return placeholder, label

def create_model():
    """Create a simple ResNet model for deepfake detection."""
    model = models.resnet18(pretrained=True)
    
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
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    model.to(device)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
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
    
    return model

def main():
    """Main training function."""
    logger.info("🚀 Starting Deepfake Detection Training with Imported Files")
    
    # Check if imported data exists
    imported_dir = Path("data/imported")
    if not imported_dir.exists():
        logger.error("❌ Imported data not found. Run the import script first:")
        logger.error("   python scripts/import_from_downloads.py --create-structure")
        return
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = ImportedDataset(imported_dir, transform=transform, is_training=True)
    val_dataset = ImportedDataset(imported_dir, transform=transform, is_training=False)
    
    if len(train_dataset) == 0:
        logger.error("❌ No images found in imported data")
        return
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    logger.info("Creating model...")
    model = create_model()
    
    # Train model
    logger.info("Starting training...")
    trained_model = train_model(model, train_loader, val_loader, num_epochs=5, device=device)
    
    # Save model
    model_path = "results/imported_model.pth"
    os.makedirs("results", exist_ok=True)
    torch.save(trained_model.state_dict(), model_path)
    logger.info(f"✅ Model saved to: {model_path}")
    
    logger.info("🎉 Training completed!")
    logger.info("\n📋 Next steps:")
    logger.info("1. Label your data as real/fake for better training")
    logger.info("2. Download the WildDeepfake dataset for professional training")
    logger.info("3. Use the saved model for inference")

if __name__ == "__main__":
    main()
