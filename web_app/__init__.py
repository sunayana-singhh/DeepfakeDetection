"""
Web Application for Deepfake Detection
======================================

Flask-based web application providing a user interface for deepfake detection.
Supports image and video upload, real-time detection, and result visualization.

Components:
    - Flask app configuration and routes
    - File upload and processing handlers
    - Real-time detection interface
    - Result visualization and dashboard
    - API endpoints for programmatic access
"""

from .app import create_app
from .config import Config, DevelopmentConfig, ProductionConfig

__version__ = "1.0.0"

__all__ = [
    'create_app',
    'Config',
    'DevelopmentConfig', 
    'ProductionConfig'
]





