"""
Configuration for Flask Web Application
=======================================

Configuration classes for different environments (development, production, testing).
"""

import os
from pathlib import Path


class Config:
    """Base configuration class."""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # File upload settings
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or 'uploads'
    RESULTS_FOLDER = os.environ.get('RESULTS_FOLDER') or 'results'
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max file size
    
    # Allowed file extensions
    ALLOWED_EXTENSIONS = {
        'images': {'png', 'jpg', 'jpeg', 'gif'},
        'videos': {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
    }
    
    # Model settings
    MODEL_NAME = os.environ.get('MODEL_NAME') or 'resnet_deepfake'
    MODEL_PATH = os.environ.get('MODEL_PATH')  # Path to trained model weights
    
    # API settings
    API_RATE_LIMIT = os.environ.get('API_RATE_LIMIT') or '100 per hour'
    
    # Logging
    LOG_LEVEL = os.environ.get('LOG_LEVEL') or 'INFO'
    LOG_FILE = os.environ.get('LOG_FILE') or 'deepfake_web.log'
    
    # Database (for future use)
    DATABASE_URL = os.environ.get('DATABASE_URL') or 'sqlite:///deepfake_detection.db'
    
    # Security
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    @staticmethod
    def init_app(app):
        """Initialize application with this config."""
        # Create necessary directories
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)


class DevelopmentConfig(Config):
    """Development configuration."""
    
    DEBUG = True
    
    # Relaxed security for development
    SESSION_COOKIE_SECURE = False
    
    # Local model path for development
    MODEL_PATH = os.environ.get('DEV_MODEL_PATH') or 'models/dev_model.pth'
    
    # Development database
    DATABASE_URL = os.environ.get('DEV_DATABASE_URL') or 'sqlite:///dev_deepfake.db'


class TestingConfig(Config):
    """Testing configuration."""
    
    TESTING = True
    
    # Use temporary directories for testing
    UPLOAD_FOLDER = 'test_uploads'
    RESULTS_FOLDER = 'test_results'
    
    # In-memory database for testing
    DATABASE_URL = 'sqlite:///:memory:'
    
    # Disable CSRF for testing
    WTF_CSRF_ENABLED = False
    
    # Reduced file size limits for testing
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB


class ProductionConfig(Config):
    """Production configuration."""
    
    DEBUG = False
    
    # Enhanced security for production
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    
    # Production logging
    LOG_LEVEL = 'WARNING'
    
    # Production database
    DATABASE_URL = os.environ.get('PROD_DATABASE_URL') or \
                  'postgresql://user:password@localhost/deepfake_prod'
    
    # Rate limiting
    API_RATE_LIMIT = '50 per hour'
    
    @classmethod
    def init_app(cls, app):
        """Initialize production app."""
        Config.init_app(app)
        
        # Log to syslog in production
        import logging
        from logging.handlers import SysLogHandler
        
        syslog_handler = SysLogHandler()
        syslog_handler.setLevel(logging.WARNING)
        app.logger.addHandler(syslog_handler)


class DockerConfig(ProductionConfig):
    """Configuration for Docker deployment."""
    
    @classmethod
    def init_app(cls, app):
        """Initialize Docker app."""
        ProductionConfig.init_app(app)
        
        # Log to stdout in Docker
        import logging
        
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        app.logger.addHandler(stream_handler)


# Configuration mapping
config = {
    'development': DevelopmentConfig,
    'testing': TestingConfig,
    'production': ProductionConfig,
    'docker': DockerConfig,
    'default': DevelopmentConfig
}





