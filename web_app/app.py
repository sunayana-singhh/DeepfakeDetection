"""
Main Flask Application for Deepfake Detection
=============================================

Flask application with routes for image/video upload, processing,
and real-time detection interface.
"""

import os
import sys
from pathlib import Path
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, send_file

# Handle Werkzeug compatibility
try:
    from werkzeug.utils import secure_filename
except ImportError:
    from werkzeug import secure_filename

# Handle Flask-Uploads compatibility
try:
    from flask_uploads import UploadSet, configure_uploads, IMAGES, patch_request_class
    FLASK_UPLOADS_AVAILABLE = True
except ImportError:
    FLASK_UPLOADS_AVAILABLE = False
    print("Warning: Flask-Uploads not available. Using basic file handling.")
import cv2
import numpy as np
from PIL import Image
import logging
import time
import json
from typing import Dict, Any, Optional

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from src.inference.predictor import DeepfakePredictor, EnsemblePredictor
from src.models.model_factory import ModelFactory
from .config import Config
from .utils import allowed_file, process_upload, create_result_visualization

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(config_class=Config):
    """Create and configure Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_class)
    
    # File upload configuration
    app.config['UPLOADED_PHOTOS_DEST'] = os.path.join(app.config['UPLOAD_FOLDER'], 'images')
    app.config['UPLOADED_VIDEOS_DEST'] = os.path.join(app.config['UPLOAD_FOLDER'], 'videos')
    
    # Create upload directories
    os.makedirs(app.config['UPLOADED_PHOTOS_DEST'], exist_ok=True)
    os.makedirs(app.config['UPLOADED_VIDEOS_DEST'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    
    # File upload configuration
    if FLASK_UPLOADS_AVAILABLE:
        # Use Flask-Uploads if available
        photos = UploadSet('photos', IMAGES)
        videos = UploadSet('videos', ('mp4', 'avi', 'mov', 'mkv'))
        configure_uploads(app, (photos, videos))
        patch_request_class(app, 16 * 1024 * 1024)  # 16MB max file size
    else:
        # Use basic Flask file handling
        app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
    
    # Initialize model (global variable for the app)
    predictor = None
    
    def load_model():
        """Load the deepfake detection model."""
        nonlocal predictor
        try:
            if app.config.get('MODEL_PATH'):
                # Load specific model
                model = ModelFactory.load_pretrained_model(
                    model_name=app.config['MODEL_NAME'],
                    checkpoint_path=app.config['MODEL_PATH']
                )
                predictor = DeepfakePredictor(model)
                logger.info(f"Loaded model from {app.config['MODEL_PATH']}")
            else:
                # Create default model for demo
                model = ModelFactory.create_model('resnet_deepfake')
                predictor = DeepfakePredictor(model)
                logger.info("Created default model for demo")
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            predictor = None
    
    # Load model on startup
    with app.app_context():
        load_model()
    
    @app.route('/')
    def index():
        """Main page with upload interface."""
        return render_template('index.html')
    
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
                
                # Determine file type and save
                file_ext = filename.rsplit('.', 1)[1].lower()
                
                if file_ext in ['jpg', 'jpeg', 'png', 'gif']:
                    file_path = os.path.join(app.config['UPLOADED_PHOTOS_DEST'], filename)
                    file_type = 'image'
                else:
                    file_path = os.path.join(app.config['UPLOADED_VIDEOS_DEST'], filename)
                    file_type = 'video'
                
                file.save(file_path)
                
                # Process the file
                if predictor is not None:
                    try:
                        if file_type == 'image':
                            result = predictor.predict_image(file_path)
                        else:
                            result = predictor.predict_video(file_path)
                        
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
                        flash(f'Error processing file: {str(e)}')
                        return redirect(request.url)
                else:
                    flash('Model not loaded. Please check configuration.')
                    return redirect(request.url)
            else:
                flash('File type not allowed')
                return redirect(request.url)
        
        return render_template('upload.html')
    
    @app.route('/result/<result_id>')
    def show_result(result_id):
        """Display prediction results."""
        result_path = os.path.join(app.config['RESULTS_FOLDER'], f'result_{result_id}.json')
        
        if not os.path.exists(result_path):
            flash('Result not found')
            return redirect(url_for('index'))
        
        with open(result_path, 'r') as f:
            result_data = json.load(f)
        
        return render_template('result.html', result_data=result_data)
    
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
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp', filename)
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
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
    
    @app.route('/api/batch_predict', methods=['POST'])
    def api_batch_predict():
        """API endpoint for batch predictions."""
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files:
            return jsonify({'error': 'No files selected'}), 400
        
        try:
            results = []
            temp_paths = []
            
            # Save all files temporarily
            for file in files:
                if file.filename != '' and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp', filename)
                    os.makedirs(os.path.dirname(temp_path), exist_ok=True)
                    file.save(temp_path)
                    temp_paths.append((temp_path, filename))
            
            # Process batch
            if temp_paths:
                image_paths = [path for path, filename in temp_paths 
                              if filename.rsplit('.', 1)[1].lower() in ['jpg', 'jpeg', 'png', 'gif']]
                
                if image_paths:
                    batch_results = predictor.predict_batch(image_paths)
                    
                    for (temp_path, filename), result in zip(
                        [(p, f) for p, f in temp_paths if p in image_paths], 
                        batch_results
                    ):
                        results.append({
                            'filename': filename,
                            'result': result
                        })
                
                # Process videos individually
                video_paths = [(path, filename) for path, filename in temp_paths 
                              if filename.rsplit('.', 1)[1].lower() in ['mp4', 'avi', 'mov', 'mkv']]
                
                for temp_path, filename in video_paths:
                    result = predictor.predict_video(temp_path)
                    results.append({
                        'filename': filename,
                        'result': result
                    })
            
            # Clean up temp files
            for temp_path, _ in temp_paths:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            
            return jsonify({
                'success': True,
                'results': results,
                'total_processed': len(results)
            })
        
        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/live')
    def live_detection():
        """Live webcam detection page."""
        return render_template('live.html')
    
    @app.route('/dashboard')
    def dashboard():
        """Dashboard with statistics and recent results."""
        # Get recent results
        results_dir = Path(app.config['RESULTS_FOLDER'])
        recent_results = []
        
        for result_file in sorted(results_dir.glob('result_*.json'), 
                                 key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
            try:
                with open(result_file, 'r') as f:
                    result_data = json.load(f)
                    recent_results.append(result_data)
            except Exception as e:
                logger.error(f"Error loading result {result_file}: {e}")
        
        # Calculate statistics
        total_processed = len(list(results_dir.glob('result_*.json')))
        fake_count = sum(1 for r in recent_results 
                        if r.get('result', {}).get('prediction') == 'fake')
        
        stats = {
            'total_processed': total_processed,
            'recent_fake_count': fake_count,
            'recent_real_count': len(recent_results) - fake_count,
            'model_info': predictor.get_model_info() if predictor else None
        }
        
        return render_template('dashboard.html', stats=stats, recent_results=recent_results)
    
    @app.route('/about')
    def about():
        """About page with model information."""
        model_info = predictor.get_model_info() if predictor else None
        return render_template('about.html', model_info=model_info)
    
    @app.errorhandler(404)
    def not_found_error(error):
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return render_template('500.html'), 500
    
    return app


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)
