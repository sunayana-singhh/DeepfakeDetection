"""
Utility Functions for Web Application
=====================================

Helper functions for file processing, validation, and result visualization.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import json
import base64
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


def allowed_file(filename: str) -> bool:
    """
    Check if file extension is allowed.
    
    Args:
        filename: Name of the file
        
    Returns:
        True if file is allowed, False otherwise
    """
    if '.' not in filename:
        return False
    
    ext = filename.rsplit('.', 1)[1].lower()
    allowed_extensions = {
        'png', 'jpg', 'jpeg', 'gif',  # Images
        'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'  # Videos
    }
    
    return ext in allowed_extensions


def get_file_type(filename: str) -> str:
    """
    Determine file type based on extension.
    
    Args:
        filename: Name of the file
        
    Returns:
        File type ('image', 'video', 'unknown')
    """
    if '.' not in filename:
        return 'unknown'
    
    ext = filename.rsplit('.', 1)[1].lower()
    
    if ext in {'png', 'jpg', 'jpeg', 'gif'}:
        return 'image'
    elif ext in {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}:
        return 'video'
    else:
        return 'unknown'


def process_upload(file_path: str, file_type: str) -> Dict[str, Any]:
    """
    Process uploaded file and extract metadata.
    
    Args:
        file_path: Path to the uploaded file
        file_type: Type of file ('image' or 'video')
        
    Returns:
        Dictionary with file metadata
    """
    metadata = {
        'file_path': file_path,
        'file_type': file_type,
        'file_size': os.path.getsize(file_path)
    }
    
    try:
        if file_type == 'image':
            metadata.update(_process_image_metadata(file_path))
        elif file_type == 'video':
            metadata.update(_process_video_metadata(file_path))
    
    except Exception as e:
        logger.error(f"Error processing file metadata: {e}")
        metadata['error'] = str(e)
    
    return metadata


def _process_image_metadata(file_path: str) -> Dict[str, Any]:
    """Extract metadata from image file."""
    with Image.open(file_path) as img:
        return {
            'width': img.width,
            'height': img.height,
            'format': img.format,
            'mode': img.mode,
            'channels': len(img.getbands()) if img.getbands() else 1
        }


def _process_video_metadata(file_path: str) -> Dict[str, Any]:
    """Extract metadata from video file."""
    cap = cv2.VideoCapture(file_path)
    
    metadata = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return metadata


def create_result_visualization(result: Dict[str, Any], 
                              file_path: Optional[str] = None) -> str:
    """
    Create visualization of prediction results.
    
    Args:
        result: Prediction result dictionary
        file_path: Optional path to original file
        
    Returns:
        Base64 encoded image of the visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Probability visualization
    ax1 = axes[0]
    
    if 'fake_probability' in result and 'real_probability' in result:
        probs = [result['real_probability'], result['fake_probability']]
        labels = ['Real', 'Fake']
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax1.bar(labels, probs, color=colors, alpha=0.7)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel('Probability')
        ax1.set_title('Prediction Probabilities')
        
        # Add value labels on bars
        for bar, prob in zip(bars, probs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{prob:.3f}', ha='center', va='bottom')
    
    # Confidence visualization
    ax2 = axes[1]
    
    if 'confidence' in result:
        confidence = result['confidence']
        
        # Create gauge-like visualization
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)
        
        ax2.plot(theta, r, 'k-', linewidth=2)
        ax2.fill_between(theta, 0, r, alpha=0.1)
        
        # Confidence needle
        conf_angle = np.pi * (1 - confidence)
        needle_x = [0, np.cos(conf_angle)]
        needle_y = [0, np.sin(conf_angle)]
        ax2.plot(needle_x, needle_y, 'r-', linewidth=3)
        
        ax2.set_xlim(-0.1, np.pi + 0.1)
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_aspect('equal')
        ax2.axis('off')
        ax2.set_title(f'Confidence: {confidence:.3f}')
    
    plt.tight_layout()
    
    # Convert to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    
    return plot_data


def create_batch_summary_chart(results: List[Dict[str, Any]]) -> str:
    """
    Create summary chart for batch processing results.
    
    Args:
        results: List of prediction results
        
    Returns:
        Base64 encoded image of the summary chart
    """
    # Extract statistics
    fake_count = sum(1 for r in results if r.get('prediction') == 'fake')
    real_count = len(results) - fake_count
    
    confidences = [r.get('confidence', 0) for r in results if 'confidence' in r]
    fake_probs = [r.get('fake_probability', 0) for r in results if 'fake_probability' in r]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Prediction distribution pie chart
    ax1 = axes[0, 0]
    if fake_count > 0 or real_count > 0:
        sizes = [real_count, fake_count]
        labels = ['Real', 'Fake']
        colors = ['#2ecc71', '#e74c3c']
        
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Prediction Distribution')
    
    # Confidence histogram
    ax2 = axes[0, 1]
    if confidences:
        ax2.hist(confidences, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Confidence Distribution')
    
    # Fake probability distribution
    ax3 = axes[1, 0]
    if fake_probs:
        ax3.hist(fake_probs, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        ax3.set_xlabel('Fake Probability')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Fake Probability Distribution')
    
    # Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = f"""
    Summary Statistics:
    
    Total Files: {len(results)}
    Real: {real_count} ({real_count/len(results)*100:.1f}%)
    Fake: {fake_count} ({fake_count/len(results)*100:.1f}%)
    
    Average Confidence: {np.mean(confidences):.3f}
    Average Fake Prob: {np.mean(fake_probs):.3f}
    """
    
    ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes, fontsize=12,
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightgray'))
    
    plt.tight_layout()
    
    # Convert to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    
    return plot_data


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"


def validate_api_request(request_data: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Validate API request data.
    
    Args:
        request_data: Request data dictionary
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check required fields
    if 'file' not in request_data:
        return False, "No file provided"
    
    # Check file size
    if hasattr(request_data['file'], 'content_length'):
        if request_data['file'].content_length > 500 * 1024 * 1024:  # 500MB
            return False, "File too large"
    
    # Check file type
    if hasattr(request_data['file'], 'filename'):
        if not allowed_file(request_data['file'].filename):
            return False, "File type not allowed"
    
    return True, ""


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename for safe storage.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove or replace dangerous characters
    import re
    
    # Remove non-alphanumeric characters except dots, dashes, and underscores
    sanitized = re.sub(r'[^\w\-_\.]', '', filename)
    
    # Limit length
    if len(sanitized) > 255:
        name, ext = os.path.splitext(sanitized)
        sanitized = name[:255-len(ext)] + ext
    
    return sanitized


def create_thumbnail(image_path: str, thumbnail_path: str, size: Tuple[int, int] = (200, 200)):
    """
    Create thumbnail for image.
    
    Args:
        image_path: Path to original image
        thumbnail_path: Path to save thumbnail
        size: Thumbnail size (width, height)
    """
    try:
        with Image.open(image_path) as img:
            img.thumbnail(size, Image.Resampling.LANCZOS)
            img.save(thumbnail_path, format='JPEG', quality=85)
    except Exception as e:
        logger.error(f"Error creating thumbnail: {e}")


def extract_video_frame(video_path: str, frame_path: str, frame_number: int = 0):
    """
    Extract a frame from video for thumbnail.
    
    Args:
        video_path: Path to video file
        frame_path: Path to save frame
        frame_number: Frame number to extract (0 for first frame)
    """
    try:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(frame_path, frame)
        
        cap.release()
    except Exception as e:
        logger.error(f"Error extracting video frame: {e}")


def log_prediction_result(result: Dict[str, Any], user_info: Optional[Dict[str, Any]] = None):
    """
    Log prediction result for analytics.
    
    Args:
        result: Prediction result
        user_info: Optional user information
    """
    log_entry = {
        'timestamp': result.get('timestamp'),
        'prediction': result.get('prediction'),
        'confidence': result.get('confidence'),
        'file_type': result.get('file_type'),
        'processing_time': result.get('inference_time'),
    }
    
    if user_info:
        log_entry['user_info'] = user_info
    
    # Log to file or database
    logger.info(f"Prediction logged: {json.dumps(log_entry)}")





