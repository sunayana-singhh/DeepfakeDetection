#!/usr/bin/env python3
"""
Import Datasets from macOS Downloads Folder
==========================================

This script helps you import and organize datasets from your Downloads folder
for use with the deepfake detection system.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
import json
from typing import List, Dict, Tuple
import hashlib

class DownloadsImporter:
    def __init__(self, downloads_path: str = None, target_dir: str = "data"):
        """Initialize the importer."""
        self.downloads_path = Path(downloads_path) if downloads_path else Path.home() / "Downloads"
        self.target_dir = Path(target_dir)
        self.supported_extensions = {
            'images': ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff'],
            'videos': ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'],
            'archives': ['.zip', '.tar', '.gz', '.rar', '.7z']
        }
        
        # Create target directories
        self.target_dir.mkdir(exist_ok=True)
        (self.target_dir / "imported").mkdir(exist_ok=True)
        (self.target_dir / "imported" / "images").mkdir(exist_ok=True)
        (self.target_dir / "imported" / "videos").mkdir(exist_ok=True)
        (self.target_dir / "imported" / "archives").mkdir(exist_ok=True)
        
    def scan_downloads(self) -> Dict[str, List[Path]]:
        """Scan Downloads folder for supported files."""
        print(f"🔍 Scanning Downloads folder: {self.downloads_path}")
        
        files = {
            'images': [],
            'videos': [],
            'archives': [],
            'other': []
        }
        
        if not self.downloads_path.exists():
            print(f"❌ Downloads folder not found: {self.downloads_path}")
            return files
            
        for file_path in self.downloads_path.iterdir():
            if file_path.is_file():
                ext = file_path.suffix.lower()
                
                if ext in self.supported_extensions['images']:
                    files['images'].append(file_path)
                elif ext in self.supported_extensions['videos']:
                    files['videos'].append(file_path)
                elif ext in self.supported_extensions['archives']:
                    files['archives'].append(file_path)
                else:
                    files['other'].append(file_path)
        
        return files
    
    def copy_files(self, files: Dict[str, List[Path]], organize_by_type: bool = True) -> Dict[str, List[Path]]:
        """Copy files to target directory."""
        print("📁 Copying files to target directory...")
        
        copied_files = {
            'images': [],
            'videos': [],
            'archives': []
        }
        
        for file_type, file_list in files.items():
            if file_type == 'other':
                continue
                
            for file_path in file_list:
                try:
                    if organize_by_type:
                        dest_dir = self.target_dir / "imported" / file_type
                    else:
                        dest_dir = self.target_dir / "imported"
                    
                    dest_path = dest_dir / file_path.name
                    
                    # Handle duplicate names
                    counter = 1
                    original_name = dest_path.stem
                    while dest_path.exists():
                        dest_path = dest_dir / f"{original_name}_{counter}{dest_path.suffix}"
                        counter += 1
                    
                    shutil.copy2(file_path, dest_path)
                    copied_files[file_type].append(dest_path)
                    print(f"✅ Copied: {file_path.name}")
                    
                except Exception as e:
                    print(f"❌ Error copying {file_path.name}: {e}")
        
        return copied_files
    
    def create_dataset_structure(self, files: Dict[str, List[Path]], 
                                split_ratio: Tuple[float, float, float] = (0.7, 0.2, 0.1)) -> None:
        """Create train/val/test split structure."""
        print("📊 Creating dataset structure...")
        
        train_ratio, val_ratio, test_ratio = split_ratio
        
        # Create dataset structure
        dataset_dir = self.target_dir / "imported_dataset"
        for split in ['train', 'val', 'test']:
            for category in ['real', 'fake']:
                (dataset_dir / split / category).mkdir(parents=True, exist_ok=True)
        
        # For now, we'll put all images in 'real' category (you can manually sort later)
        # In a real scenario, you'd have labeled data
        all_images = files['images'] + files['videos']
        
        if not all_images:
            print("⚠️  No files to organize")
            return
        
        # Shuffle and split
        import random
        random.shuffle(all_images)
        
        total_files = len(all_images)
        train_end = int(total_files * train_ratio)
        val_end = train_end + int(total_files * val_ratio)
        
        # Split files
        train_files = all_images[:train_end]
        val_files = all_images[train_end:val_end]
        test_files = all_images[val_end:]
        
        # Copy to appropriate directories (all as 'real' for now)
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        for split_name, split_files in splits.items():
            for file_path in split_files:
                dest_path = dataset_dir / split_name / 'real' / file_path.name
                shutil.copy2(file_path, dest_path)
        
        print(f"📊 Dataset structure created:")
        print(f"   Train: {len(train_files)} files")
        print(f"   Val: {len(val_files)} files")
        print(f"   Test: {len(test_files)} files")
        print(f"   Location: {dataset_dir}")
    
    def create_metadata(self, files: Dict[str, List[Path]]) -> None:
        """Create metadata file for imported files."""
        print("📝 Creating metadata...")
        
        metadata = {
            'import_timestamp': str(Path().cwd()),
            'source_directory': str(self.downloads_path),
            'target_directory': str(self.target_dir),
            'file_counts': {k: len(v) for k, v in files.items()},
            'files': {}
        }
        
        for file_type, file_list in files.items():
            if file_type == 'other':
                continue
                
            for file_path in file_list:
                try:
                    stat = file_path.stat()
                    file_info = {
                        'original_path': str(file_path),
                        'size_bytes': stat.st_size,
                        'size_mb': round(stat.st_size / (1024 * 1024), 2),
                        'modified_time': str(stat.st_mtime),
                        'file_type': file_type
                    }
                    
                    # Calculate hash for deduplication
                    with open(file_path, 'rb') as f:
                        file_hash = hashlib.md5(f.read()).hexdigest()
                    file_info['md5_hash'] = file_hash
                    
                    metadata['files'][file_path.name] = file_info
                    
                except Exception as e:
                    print(f"⚠️  Could not get info for {file_path.name}: {e}")
        
        # Save metadata
        metadata_path = self.target_dir / "imported" / "import_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"📝 Metadata saved to: {metadata_path}")
    
    def interactive_import(self) -> None:
        """Interactive import with user choices."""
        print("🎯 Interactive Dataset Import")
        print("=" * 40)
        
        # Scan files
        files = self.scan_downloads()
        
        # Show summary
        print(f"\n📊 Found in Downloads folder:")
        for file_type, file_list in files.items():
            if file_list:
                print(f"   {file_type.capitalize()}: {len(file_list)} files")
        
        if not any(files.values()):
            print("❌ No supported files found in Downloads folder")
            return
        
        # Ask user what to do
        print(f"\n🔧 Options:")
        print("1. Copy all supported files to project")
        print("2. Copy only images and videos")
        print("3. Copy only specific file types")
        print("4. Create organized dataset structure")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            copied_files = self.copy_files(files)
            self.create_metadata(files)
            
        elif choice == '2':
            images_videos = {k: v for k, v in files.items() if k in ['images', 'videos']}
            copied_files = self.copy_files(images_videos)
            self.create_metadata(images_videos)
            
        elif choice == '3':
            print(f"\n📁 Available types: {', '.join(files.keys())}")
            file_type = input("Enter file type to copy: ").strip().lower()
            if file_type in files and files[file_type]:
                copied_files = self.copy_files({file_type: files[file_type]})
                self.create_metadata({file_type: files[file_type]})
            else:
                print(f"❌ No files found for type: {file_type}")
                
        elif choice == '4':
            copied_files = self.copy_files(files)
            self.create_dataset_structure(copied_files)
            self.create_metadata(files)
            
        elif choice == '5':
            print("👋 Goodbye!")
            return
            
        else:
            print("❌ Invalid choice")
            return
        
        print(f"\n🎉 Import completed!")
        print(f"📁 Files copied to: {self.target_dir}/imported/")
        
        # Show next steps
        print(f"\n📋 Next steps:")
        print(f"1. Review imported files in: {self.target_dir}/imported/")
        print(f"2. Organize into real/fake categories manually")
        print(f"3. Update dataset paths in your training scripts")
        print(f"4. Run training: python scripts/simple_train.py")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Import datasets from Downloads folder")
    parser.add_argument("--downloads", help="Path to Downloads folder (default: ~/Downloads)")
    parser.add_argument("--target", default="data", help="Target directory (default: data)")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--scan-only", action="store_true", help="Only scan, don't copy")
    parser.add_argument("--create-structure", action="store_true", help="Create dataset structure")
    
    args = parser.parse_args()
    
    # Create importer
    importer = DownloadsImporter(args.downloads, args.target)
    
    if args.scan_only:
        # Just scan and show what's available
        files = importer.scan_downloads()
        print("🔍 Downloads Folder Scan Results:")
        print("=" * 40)
        for file_type, file_list in files.items():
            if file_list:
                print(f"\n📁 {file_type.upper()}: {len(file_list)} files")
                for file_path in file_list[:5]:  # Show first 5
                    size_mb = file_path.stat().st_size / (1024 * 1024)
                    print(f"   {file_path.name} ({size_mb:.1f} MB)")
                if len(file_list) > 5:
                    print(f"   ... and {len(file_list) - 5} more files")
        
        return
    
    if args.interactive:
        importer.interactive_import()
        return
    
    # Default behavior: scan and copy
    print("🚀 Starting Downloads Import...")
    files = importer.scan_downloads()
    
    if not any(files.values()):
        print("❌ No supported files found")
        return
    
    # Copy files
    copied_files = importer.copy_files(files)
    
    # Create metadata
    importer.create_metadata(files)
    
    # Create dataset structure if requested
    if args.create_structure:
        importer.create_dataset_structure(copied_files)
    
    print(f"\n🎉 Import completed!")
    print(f"📁 Files copied to: {importer.target_dir}/imported/")
    print(f"📝 Metadata saved to: {importer.target_dir}/imported/import_metadata.json")

if __name__ == "__main__":
    main()


