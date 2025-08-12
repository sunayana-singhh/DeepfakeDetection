#!/usr/bin/env python3
"""
Dataset Download Script for Deepfake Detection
==============================================

This script helps download and prepare popular deepfake detection datasets.
"""

import os
import sys
import requests
import zipfile
import tarfile
import argparse
from pathlib import Path
import subprocess
import json
from tqdm import tqdm
import hashlib

class DatasetDownloader:
    """Download and prepare deepfake detection datasets."""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def download_file(self, url, filename, expected_size=None):
        """Download a file with progress bar."""
        filepath = self.data_dir / filename
        
        if filepath.exists():
            print(f"✓ {filename} already exists")
            return filepath
            
        print(f"📥 Downloading {filename}...")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        if expected_size and total_size != expected_size:
            print(f"⚠️  Warning: Expected size {expected_size}, got {total_size}")
        
        with open(filepath, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        print(f"✅ Downloaded {filename}")
        return filepath
    
    def extract_archive(self, filepath, extract_to=None):
        """Extract archive file."""
        if extract_to is None:
            extract_to = filepath.parent / filepath.stem
            
        extract_to.mkdir(exist_ok=True)
        
        print(f"📂 Extracting {filepath.name}...")
        
        if filepath.suffix == '.zip':
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif filepath.suffix in ['.tar', '.gz', '.tgz']:
            with tarfile.open(filepath, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
        else:
            raise ValueError(f"Unsupported archive format: {filepath.suffix}")
        
        print(f"✅ Extracted to {extract_to}")
        return extract_to
    
    def download_faceforensics_sample(self):
        """Download a sample from FaceForensics++ dataset."""
        print("🎭 Downloading FaceForensics++ Sample Dataset")
        print("=" * 50)
        
        # Create directory structure
        ff_dir = self.data_dir / "faceforensics"
        ff_dir.mkdir(exist_ok=True)
        
        # Sample data URLs (you'll need to replace with actual URLs after registration)
        sample_files = {
            "sample_real.zip": "https://example.com/faceforensics/sample_real.zip",
            "sample_fake.zip": "https://example.com/faceforensics/sample_fake.zip"
        }
        
        print("📝 Note: FaceForensics++ requires registration and agreement to terms.")
        print("   Visit: https://github.com/ondyari/FaceForensics")
        print("   Follow the download instructions to get access.")
        
        # Create a demo structure for now
        self.create_demo_structure(ff_dir)
        
        return ff_dir
    
    def create_demo_structure(self, base_dir):
        """Create demo dataset structure with sample files."""
        print("🏗️  Creating demo dataset structure...")
        
        # Create directory structure
        for split in ['train', 'val', 'test']:
            for class_name in ['real', 'fake']:
                dir_path = base_dir / split / class_name
                dir_path.mkdir(parents=True, exist_ok=True)
        
        # Create info file
        info = {
            "dataset": "Demo Dataset",
            "description": "Sample structure for deepfake detection",
            "splits": {
                "train": {"real": 0, "fake": 0},
                "val": {"real": 0, "fake": 0},
                "test": {"real": 0, "fake": 0}
            },
            "instructions": [
                "1. Download real dataset from official sources",
                "2. Place real images/videos in real/ folders",
                "3. Place fake images/videos in fake/ folders",
                "4. Update this info.json with actual counts"
            ]
        }
        
        with open(base_dir / "info.json", 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"✅ Demo structure created at {base_dir}")
        
    def download_sample_images(self):
        """Download some sample images for testing."""
        print("🖼️  Downloading sample images for testing...")
        
        # URLs for sample images (free stock photos)
        sample_urls = [
            "https://picsum.photos/512/512?random=1",
            "https://picsum.photos/512/512?random=2", 
            "https://picsum.photos/512/512?random=3",
            "https://picsum.photos/512/512?random=4",
            "https://picsum.photos/512/512?random=5"
        ]
        
        samples_dir = self.data_dir / "samples"
        samples_dir.mkdir(exist_ok=True)
        
        for i, url in enumerate(sample_urls):
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    filename = f"sample_{i+1}.jpg"
                    with open(samples_dir / filename, 'wb') as f:
                        f.write(response.content)
                    print(f"✅ Downloaded {filename}")
            except Exception as e:
                print(f"❌ Failed to download sample {i+1}: {e}")
        
        return samples_dir
    
    def setup_training_data(self, dataset_name="demo"):
        """Set up training data structure."""
        print(f"⚙️  Setting up training data for {dataset_name}...")
        
        if dataset_name == "demo":
            dataset_dir = self.data_dir / "demo_dataset"
            self.create_demo_structure(dataset_dir)
            sample_dir = self.download_sample_images()
            
            # Copy sample images to demo dataset
            import shutil
            for split in ['train', 'val', 'test']:
                real_dir = dataset_dir / split / 'real'
                for i, sample_file in enumerate(sample_dir.glob("*.jpg")):
                    if i < 2:  # Put 2 samples in each split
                        shutil.copy2(sample_file, real_dir / f"{split}_real_{i}.jpg")
            
            print("✅ Demo dataset ready for training!")
            return dataset_dir
        
        elif dataset_name == "faceforensics":
            return self.download_faceforensics_sample()
    
    def verify_dataset(self, dataset_path):
        """Verify dataset structure and contents."""
        dataset_path = Path(dataset_path)
        
        print(f"🔍 Verifying dataset at {dataset_path}")
        
        required_structure = {
            'train': ['real', 'fake'],
            'val': ['real', 'fake'], 
            'test': ['real', 'fake']
        }
        
        issues = []
        stats = {}
        
        for split, classes in required_structure.items():
            split_path = dataset_path / split
            if not split_path.exists():
                issues.append(f"Missing {split} directory")
                continue
                
            stats[split] = {}
            for class_name in classes:
                class_path = split_path / class_name
                if not class_path.exists():
                    issues.append(f"Missing {split}/{class_name} directory")
                    stats[split][class_name] = 0
                else:
                    file_count = len(list(class_path.glob("*")))
                    stats[split][class_name] = file_count
        
        # Print statistics
        print("\n📊 Dataset Statistics:")
        for split, classes in stats.items():
            print(f"  {split}:")
            for class_name, count in classes.items():
                print(f"    {class_name}: {count} files")
        
        if issues:
            print("\n⚠️  Issues found:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            print("\n✅ Dataset structure is valid!")
            return True

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Download deepfake detection datasets")
    parser.add_argument("--dataset", choices=["demo", "faceforensics", "samples"], 
                       default="demo", help="Dataset to download")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--verify", action="store_true", help="Verify dataset after download")
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.data_dir)
    
    print("🎯 Deepfake Dataset Downloader")
    print("=" * 40)
    
    if args.dataset == "demo":
        dataset_path = downloader.setup_training_data("demo")
    elif args.dataset == "faceforensics":
        dataset_path = downloader.setup_training_data("faceforensics") 
    elif args.dataset == "samples":
        dataset_path = downloader.download_sample_images()
    
    if args.verify and args.dataset in ["demo", "faceforensics"]:
        downloader.verify_dataset(dataset_path)
    
    print(f"\n🎉 Dataset setup complete!")
    print(f"📁 Data location: {dataset_path}")
    print(f"\n🚀 Next steps:")
    print(f"  1. python scripts/train_model.py --data-path {dataset_path}")
    print(f"  2. Check the training guide: docs/datasets_and_training.md")

if __name__ == "__main__":
    main()
