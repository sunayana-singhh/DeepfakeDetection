#!/usr/bin/env python3
"""
System Testing Script for Deepfake Detection
============================================

This script tests all components of your deepfake detection system.
"""

import os
import sys
import time
import requests
import subprocess
from pathlib import Path
import json

def test_web_server(port=8080, timeout=30):
    """Test if web server is running and responsive."""
    print(f"🌐 Testing web server at http://localhost:{port}")
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"http://localhost:{port}", timeout=5)
            if response.status_code == 200:
                print("✅ Web server is running and responsive")
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(2)
    
    print("❌ Web server is not responding")
    return False

def test_api_endpoint(port=8080):
    """Test API endpoints."""
    print("🔌 Testing API endpoints...")
    
    # Test models endpoint
    try:
        response = requests.get(f"http://localhost:{port}/api/models", timeout=10)
        if response.status_code == 200:
            print("✅ /api/models endpoint working")
            data = response.json()
            print(f"   Model info: {data.get('model_info', {}).get('model_type', 'Unknown')}")
        else:
            print(f"❌ /api/models returned status {response.status_code}")
    except Exception as e:
        print(f"❌ Error testing /api/models: {e}")
    
    # Test prediction endpoint with sample image
    sample_images = list(Path("data/samples").glob("*.jpg"))
    if sample_images:
        sample_image = sample_images[0]
        print(f"📷 Testing prediction with {sample_image.name}")
        
        try:
            with open(sample_image, 'rb') as f:
                files = {'file': f}
                response = requests.post(f"http://localhost:{port}/api/predict", 
                                       files=files, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    pred = result['result']['prediction']
                    conf = result['result']['confidence']
                    print(f"✅ Prediction API working: {pred} (confidence: {conf:.2f})")
                else:
                    print(f"❌ Prediction failed: {result}")
            else:
                print(f"❌ Prediction API returned status {response.status_code}")
                
        except Exception as e:
            print(f"❌ Error testing prediction API: {e}")
    else:
        print("⚠️  No sample images found for API testing")

def test_trained_model():
    """Test if trained model exists and works."""
    print("🧠 Testing trained model...")
    
    model_path = Path("simple_model.pth")
    if model_path.exists():
        print(f"✅ Trained model found: {model_path}")
        print(f"   Model size: {model_path.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Try to load and test the model
        try:
            import torch
            checkpoint = torch.load(model_path, map_location='cpu')
            epoch = checkpoint.get('epoch', 'Unknown')
            train_acc = checkpoint.get('train_acc', 'Unknown')
            val_acc = checkpoint.get('val_acc', 'Unknown')
            
            print(f"   Training info:")
            print(f"     Epoch: {epoch}")
            print(f"     Train accuracy: {train_acc}%")
            print(f"     Validation accuracy: {val_acc}%")
            
        except Exception as e:
            print(f"⚠️  Could not load model details: {e}")
    else:
        print("❌ No trained model found")
        print("💡 Run: python scripts/simple_train.py --epochs 2")

def test_data_setup():
    """Test data setup."""
    print("📁 Testing data setup...")
    
    # Check demo dataset
    demo_path = Path("data/demo_dataset")
    if demo_path.exists():
        print("✅ Demo dataset found")
        
        for split in ['train', 'val', 'test']:
            split_path = demo_path / split
            if split_path.exists():
                real_count = len(list((split_path / 'real').glob('*'))) if (split_path / 'real').exists() else 0
                fake_count = len(list((split_path / 'fake').glob('*'))) if (split_path / 'fake').exists() else 0
                print(f"   {split}: {real_count} real, {fake_count} fake")
            else:
                print(f"   ❌ Missing {split} split")
    else:
        print("❌ Demo dataset not found")
        print("💡 Run: python scripts/download_datasets.py --dataset demo")
    
    # Check sample images
    samples_path = Path("data/samples")
    if samples_path.exists():
        sample_count = len(list(samples_path.glob("*.jpg")))
        print(f"✅ Sample images: {sample_count} files")
    else:
        print("❌ Sample images not found")

def start_web_server():
    """Start the web server."""
    print("🚀 Starting web server...")
    
    try:
        # Start the server in the background
        process = subprocess.Popen([
            sys.executable, "web_app/app_simple.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        print("⏰ Waiting for server to start...")
        time.sleep(5)
        
        # Check if it's running
        if test_web_server(timeout=10):
            return process
        else:
            process.terminate()
            return None
            
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return None

def main():
    """Main testing function."""
    print("🧪 Deepfake Detection System Test")
    print("=" * 40)
    
    # Test data setup
    test_data_setup()
    print()
    
    # Test trained model
    test_trained_model()
    print()
    
    # Check if web server is running
    if not test_web_server(timeout=5):
        print("🔄 Web server not running, attempting to start...")
        server_process = start_web_server()
        
        if server_process is None:
            print("❌ Could not start web server")
            print("\n💡 Manual start:")
            print("   python web_app/app_simple.py")
            return
    
    print()
    
    # Test web server and API
    test_web_server()
    print()
    test_api_endpoint()
    
    print("\n🎉 Testing completed!")
    print("\n📱 Next steps:")
    print("1. Open your browser: http://localhost:8080")
    print("2. Upload test images from data/samples/")
    print("3. Check the prediction results")
    print("\n🛠️  Troubleshooting:")
    print("- If server won't start: python web_app/app_simple.py")
    print("- If no model: python scripts/simple_train.py --epochs 2")
    print("- If no data: python scripts/download_datasets.py --dataset demo")

if __name__ == "__main__":
    main()




