"""
Simplified Flask Application for Deepfake Detection
===================================================

A simpler version without Flask-Uploads dependency that works with basic Flask.
"""

import os
import sys
from pathlib import Path
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash
import cv2
import numpy as np
from PIL import Image
import logging
import time
import json
from typing import Dict, Any, Optional

# Handle Werkzeug compatibility
try:
    from werkzeug.utils import secure_filename
except ImportError:
    from werkzeug import secure_filename

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or 'uploads'
    RESULTS_FOLDER = os.environ.get('RESULTS_FOLDER') or 'results'
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'mp4', 'avi', 'mov', 'mkv'}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def create_app():
    """Create and configure Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Create upload directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    
    # Initialize model placeholder
    predictor = None
    
    def load_model():
        """Load a simple demo model."""
        nonlocal predictor
        try:
            # For now, create a dummy predictor for demo
            class DummyPredictor:
                def predict_image(self, image_path):
                    # Simple demo prediction
                    return {
                        'prediction': 'real' if hash(image_path) % 2 == 0 else 'fake',
                        'fake_probability': min(0.9, max(0.1, (hash(image_path) % 100) / 100.0)),
                        'real_probability': 1 - min(0.9, max(0.1, (hash(image_path) % 100) / 100.0)),
                        'confidence': 0.85,
                        'inference_time': 0.1,
                        'binary_prediction': hash(image_path) % 2
                    }
                
                def predict_video(self, video_path):
                    # Simple demo prediction for video
                    fake_prob = min(0.9, max(0.1, (hash(video_path) % 100) / 100.0))
                    return {
                        'prediction': 'real' if fake_prob < 0.5 else 'fake',
                        'average_fake_probability': fake_prob,
                        'maximum_fake_probability': min(0.95, fake_prob + 0.1),
                        'average_confidence': 0.8,
                        'frame_predictions': [fake_prob] * 5,
                        'frame_confidences': [0.8] * 5,
                        'num_frames_processed': 5,
                        'inference_time': 0.5,
                        'binary_prediction': 1 if fake_prob > 0.5 else 0
                    }
                
                def get_model_info(self):
                    return {
                        'model_type': 'DummyModel',
                        'total_parameters': 1000000,
                        'device': 'cpu',
                        'confidence_threshold': 0.5
                    }
            
            predictor = DummyPredictor()
            logger.info("Demo predictor loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            predictor = None
    
    # Load model on startup
    with app.app_context():
        load_model()
    
    @app.route('/')
    def index():
        """Main page."""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Deepfake Detection Demo</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
                .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.1); }
                h1 { color: #333; text-align: center; margin-bottom: 30px; }
                .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; border-radius: 10px; }
                .upload-area:hover { border-color: #007bff; background-color: #f8f9fa; }
                input[type="file"] { margin: 20px 0; }
                button { background-color: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
                button:hover { background-color: #0056b3; }
                .result { margin-top: 20px; padding: 20px; background-color: #f8f9fa; border-radius: 5px; }
                .fake { background-color: #f8d7da; color: #721c24; }
                .real { background-color: #d4edda; color: #155724; }
                .nav { text-align: center; margin-bottom: 30px; }
                .nav a { margin: 0 15px; color: #007bff; text-decoration: none; }
                .nav a:hover { text-decoration: underline; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🔍 Deepfake Detection System</h1>
                <div class="nav">
                    <a href="/">Home</a>
                    <a href="/upload">Upload File</a>
                    <a href="/api/models">API Info</a>
                    <a href="/dashboard">Dashboard</a>
                </div>
                <div class="upload-area">
                    <h3>Upload Image or Video for Analysis</h3>
                    <p>Supported formats: JPG, PNG, GIF, MP4, AVI, MOV</p>
                    <form action="/upload" method="post" enctype="multipart/form-data">
                        <input type="file" name="file" accept=".jpg,.jpeg,.png,.gif,.mp4,.avi,.mov,.mkv" required>
                        <br>
                        <button type="submit">Analyze File</button>
                    </form>
                </div>
                <div style="text-align: center; margin-top: 30px; color: #666;">
                    <p><strong>Note:</strong> This is a demo version. For production use, install the full dependencies.</p>
                    <p>Current model: Demo Predictor (Random predictions for testing)</p>
                </div>
            </div>
        </body>
        </html>
        """
    
    @app.route('/upload', methods=['GET', 'POST'])
    def upload_file():
        """Handle file upload and processing."""
        if request.method == 'POST':
            # Check if file was uploaded
            if 'file' not in request.files:
                flash('No file selected')
                return redirect(request.url)
            
            file = request.files['file']
            if file.filename == '':
                flash('No file selected')
                return redirect(request.url)
            
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Process the file
                if predictor is not None:
                    try:
                        # Determine file type
                        file_ext = filename.rsplit('.', 1)[1].lower()
                        
                        if file_ext in ['jpg', 'jpeg', 'png', 'gif']:
                            result = predictor.predict_image(file_path)
                            file_type = 'image'
                        else:
                            result = predictor.predict_video(file_path)
                            file_type = 'video'
                        
                        # Save result
                        result_id = str(int(time.time()))
                        result_path = os.path.join(app.config['RESULTS_FOLDER'], f'result_{result_id}.json')
                        
                        result_data = {
                            'filename': filename,
                            'file_type': file_type,
                            'file_path': file_path,
                            'result': result,
                            'timestamp': time.time()
                        }
                        
                        with open(result_path, 'w') as f:
                            json.dump(result_data, f, indent=2)
                        
                        return redirect(url_for('show_result', result_id=result_id))
                    
                    except Exception as e:
                        logger.error(f"Error processing file: {e}")
                        return f"Error processing file: {str(e)}", 500
                else:
                    return "Model not loaded. Please check configuration.", 500
            else:
                return "File type not allowed", 400
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Upload File - Deepfake Detection</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
                .container { max-width: 600px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.1); }
                h1 { color: #333; text-align: center; }
                .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; border-radius: 10px; }
                button { background-color: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; }
                a { color: #007bff; text-decoration: none; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Upload File for Analysis</h1>
                <div class="upload-area">
                    <form action="/upload" method="post" enctype="multipart/form-data">
                        <input type="file" name="file" required>
                        <br><br>
                        <button type="submit">Upload and Analyze</button>
                    </form>
                </div>
                <p><a href="/">&larr; Back to Home</a></p>
            </div>
        </body>
        </html>
        """
    
    @app.route('/result/<result_id>')
    def show_result(result_id):
        """Display prediction results."""
        result_path = os.path.join(app.config['RESULTS_FOLDER'], f'result_{result_id}.json')
        
        if not os.path.exists(result_path):
            return "Result not found", 404
        
        with open(result_path, 'r') as f:
            result_data = json.load(f)
        
        result = result_data['result']
        prediction = result['prediction']
        confidence = result['confidence']
        fake_prob = result.get('fake_probability', 0)
        
        status_class = 'fake' if prediction == 'fake' else 'real'
        
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Analysis Result - Deepfake Detection</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }}
                .container {{ max-width: 600px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.1); }}
                h1 {{ color: #333; text-align: center; }}
                .result {{ padding: 20px; border-radius: 10px; margin: 20px 0; text-align: center; }}
                .fake {{ background-color: #f8d7da; color: #721c24; border: 2px solid #f5c6cb; }}
                .real {{ background-color: #d4edda; color: #155724; border: 2px solid #c3e6cb; }}
                .metrics {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .metric {{ margin: 10px 0; }}
                a {{ color: #007bff; text-decoration: none; }}
                .confidence-bar {{ background-color: #e9ecef; border-radius: 10px; height: 20px; margin: 10px 0; }}
                .confidence-fill {{ background-color: #007bff; height: 100%; border-radius: 10px; transition: width 0.5s ease; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Analysis Result</h1>
                
                <div class="result {status_class}">
                    <h2>Prediction: {prediction.upper()}</h2>
                    <p><strong>Confidence:</strong> {confidence:.1%}</p>
                </div>
                
                <div class="metrics">
                    <h3>Detailed Metrics</h3>
                    <div class="metric">
                        <strong>Fake Probability:</strong> {fake_prob:.1%}
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {fake_prob*100:.1f}%"></div>
                        </div>
                    </div>
                    <div class="metric"><strong>Real Probability:</strong> {result.get('real_probability', 1-fake_prob):.1%}</div>
                    <div class="metric"><strong>Processing Time:</strong> {result.get('inference_time', 0):.2f} seconds</div>
                    <div class="metric"><strong>File:</strong> {result_data['filename']}</div>
                    <div class="metric"><strong>Type:</strong> {result_data['file_type']}</div>
                </div>
                
                <p style="text-align: center;">
                    <a href="/upload">Analyze Another File</a> | 
                    <a href="/">Home</a>
                </p>
                
                <div style="text-align: center; margin-top: 30px; color: #666; font-size: 12px;">
                    <p><strong>Note:</strong> This is a demo prediction for testing purposes.</p>
                </div>
            </div>
        </body>
        </html>
        """
    
    @app.route('/api/predict', methods=['POST'])
    def api_predict():
        """API endpoint for predictions."""
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        try:
            # Save temporary file
            filename = secure_filename(file.filename)
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_' + filename)
            file.save(temp_path)
            
            # Determine file type and predict
            file_ext = filename.rsplit('.', 1)[1].lower()
            
            if file_ext in ['jpg', 'jpeg', 'png', 'gif']:
                result = predictor.predict_image(temp_path)
            else:
                result = predictor.predict_video(temp_path)
            
            # Clean up temp file
            os.remove(temp_path)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'result': result
            })
        
        except Exception as e:
            logger.error(f"API prediction error: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/models')
    def api_models():
        """API endpoint for model information."""
        if predictor:
            model_info = predictor.get_model_info()
        else:
            model_info = {'error': 'No model loaded'}
        
        return jsonify({
            'model_info': model_info,
            'available_models': ['demo_model'],
            'status': 'demo_mode'
        })
    
    @app.route('/dashboard')
    def dashboard():
        """Simple dashboard."""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Dashboard - Deepfake Detection</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
                .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.1); }
                h1 { color: #333; text-align: center; }
                .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 30px 0; }
                .stat-card { background: #f8f9fa; padding: 20px; border-radius: 10px; text-align: center; }
                .stat-number { font-size: 2em; font-weight: bold; color: #007bff; }
                a { color: #007bff; text-decoration: none; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Dashboard</h1>
                <div class="stats">
                    <div class="stat-card">
                        <div class="stat-number">DEMO</div>
                        <div>Mode</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-number">✓</div>
                        <div>System Status</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-number">1</div>
                        <div>Models Loaded</div>
                    </div>
                </div>
                
                <h3>System Information</h3>
                <ul>
                    <li><strong>Version:</strong> 1.0.0 (Demo)</li>
                    <li><strong>Model:</strong> Demo Predictor</li>
                    <li><strong>Status:</strong> Running</li>
                    <li><strong>Upload Folder:</strong> uploads/</li>
                </ul>
                
                <p style="text-align: center; margin-top: 30px;">
                    <a href="/">← Back to Home</a>
                </p>
            </div>
        </body>
        </html>
        """
    
    @app.errorhandler(404)
    def not_found_error(error):
        return f"""
        <h1>404 - Page Not Found</h1>
        <p>The page you're looking for doesn't exist.</p>
        <p><a href="/">Go to Home</a></p>
        """, 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return f"""
        <h1>500 - Internal Server Error</h1>
        <p>Something went wrong on our end.</p>
        <p><a href="/">Go to Home</a></p>
        """, 500
    
    return app

if __name__ == '__main__':
    app = create_app()
    port = int(os.environ.get('PORT', 8080))  # Use port 8080 instead of 5000
    print("🚀 Starting Deepfake Detection Demo Server...")
    print(f"📱 Open your browser and go to: http://localhost:{port}")
    print("🔍 Upload images or videos to test the system!")
    print("💡 Note: Using port 8080 to avoid conflicts with macOS AirPlay")
    app.run(debug=True, host='0.0.0.0', port=port)
