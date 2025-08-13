#!/usr/bin/env python3
"""
Quick Start Script for Deepfake Detection Demo
==============================================

This script provides an easy way to start the demo application with
automatic port detection and dependency checking.
"""

import os
import sys
import subprocess
import socket
from pathlib import Path

def check_port(port):
    """Check if a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        result = sock.connect_ex(('localhost', port))
        return result != 0

def find_available_port(start_port=8080):
    """Find an available port starting from start_port."""
    port = start_port
    while port < start_port + 100:
        if check_port(port):
            return port
        port += 1
    return None

def check_dependencies():
    """Check if basic dependencies are available."""
    try:
        import flask
        print("✅ Flask is available")
        return True
    except ImportError:
        print("❌ Flask is not installed")
        print("💡 Run: pip install Flask")
        return False

def main():
    """Main function to start the demo."""
    print("🔍 Deepfake Detection System - Quick Start")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Missing dependencies. Please install them first:")
        print("   pip install Flask Pillow opencv-python numpy")
        sys.exit(1)
    
    # Find available port
    port = find_available_port()
    if not port:
        print("❌ Could not find an available port")
        sys.exit(1)
    
    print(f"🚀 Starting server on port {port}...")
    
    # Set environment variable for port
    os.environ['PORT'] = str(port)
    
    # Start the application
    app_path = Path(__file__).parent / "web_app" / "app_simple.py"
    
    try:
        print(f"📱 Open your browser to: http://localhost:{port}")
        print("🔍 Upload images or videos to test the system!")
        print("⏹️  Press Ctrl+C to stop the server")
        print("-" * 50)
        
        # Run the Flask app
        subprocess.run([sys.executable, str(app_path)], check=True)
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()




