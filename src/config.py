"""
Configuration and Utilities Module

This module provides configuration settings, error handling utilities,
and optimization functions for the Smart Waste Management System.
"""

import os
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional
import psutil
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Config:
    """Configuration class for the Smart Waste Management System."""
    
    def __init__(self):
        """Initialize configuration with default settings."""
        # Project paths
        self.PROJECT_ROOT = Path(__file__).parent.parent
        self.DATA_DIR = self.PROJECT_ROOT / "data"
        self.MODELS_DIR = self.PROJECT_ROOT / "models"
        self.ASSETS_DIR = self.PROJECT_ROOT / "assets"
        
        # Ensure directories exist
        self.DATA_DIR.mkdir(exist_ok=True)
        self.MODELS_DIR.mkdir(exist_ok=True)
        self.ASSETS_DIR.mkdir(exist_ok=True)
        
        # Model configuration
        self.DEFAULT_MODEL = "yolov8n.pt"
        self.CONFIDENCE_THRESHOLD = 0.5
        self.IOU_THRESHOLD = 0.45
        
        # Database configuration
        self.DATABASE_PATH = self.DATA_DIR / "waste_detections.db"
        self.CSV_EXPORT_DIR = self.DATA_DIR
        
        # Webcam configuration
        self.DEFAULT_CAMERA_ID = 0
        self.CAMERA_WIDTH = 640
        self.CAMERA_HEIGHT = 480
        self.CAMERA_FPS = 30
        
        # System limits
        self.MAX_IMAGE_SIZE = 4096  # Maximum image dimension
        self.MAX_DETECTIONS_PER_IMAGE = 100
        self.MAX_DATABASE_SIZE_MB = 500
        self.DATABASE_CLEANUP_DAYS = 30
        
        # Performance settings
        self.DEVICE_AUTO_DETECT = True
        self.USE_HALF_PRECISION = False  # Use FP16 for optimization
        self.BATCH_SIZE = 1
        
        logger.info("Configuration initialized successfully")
    
    def get_device(self) -> str:
        """Get the best available device for inference."""
        if not self.DEVICE_AUTO_DETECT:
            return 'cpu'
        
        if torch.cuda.is_available():
            device = 'cuda'
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info(f"Using CUDA device with {gpu_memory:.1f}GB memory")
            return device
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            logger.info("Using MPS (Apple Silicon) device")
            return 'mps'
        else:
            logger.info("Using CPU device")
            return 'cpu'
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information for diagnostics."""
        try:
            info = {
                'cpu_count': psutil.cpu_count(),
                'cpu_percent': psutil.cpu_percent(interval=1),
                'memory_total_gb': psutil.virtual_memory().total / (1024**3),
                'memory_available_gb': psutil.virtual_memory().available / (1024**3),
                'memory_percent': psutil.virtual_memory().percent,
                'disk_usage_percent': psutil.disk_usage(str(self.PROJECT_ROOT)).percent,
                'python_version': f"{psutil.Process().memory_info().rss / (1024**2):.1f}MB",
            }
            
            # GPU information if available
            if torch.cuda.is_available():
                info['gpu_available'] = True
                info['gpu_count'] = torch.cuda.device_count()
                info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            else:
                info['gpu_available'] = False
            
            return info
            
        except Exception as e:
            logger.error(f"Error getting system info: {e}")
            return {'error': str(e)}
    
    def save_config(self, filepath: Optional[str] = None) -> bool:
        """Save current configuration to a JSON file."""
        if filepath is None:
            filepath = self.PROJECT_ROOT / "config.json"
        
        try:
            config_data = {
                'model_settings': {
                    'default_model': self.DEFAULT_MODEL,
                    'confidence_threshold': self.CONFIDENCE_THRESHOLD,
                    'iou_threshold': self.IOU_THRESHOLD,
                },
                'database_settings': {
                    'database_path': str(self.DATABASE_PATH),
                    'cleanup_days': self.DATABASE_CLEANUP_DAYS,
                },
                'webcam_settings': {
                    'camera_id': self.DEFAULT_CAMERA_ID,
                    'width': self.CAMERA_WIDTH,
                    'height': self.CAMERA_HEIGHT,
                    'fps': self.CAMERA_FPS,
                },
                'performance_settings': {
                    'device_auto_detect': self.DEVICE_AUTO_DETECT,
                    'use_half_precision': self.USE_HALF_PRECISION,
                    'batch_size': self.BATCH_SIZE,
                }
            }
            
            with open(filepath, 'w') as f:
                json.dump(config_data, f, indent=2)
            
            logger.info(f"Configuration saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            return False
    
    def load_config(self, filepath: Optional[str] = None) -> bool:
        """Load configuration from a JSON file."""
        if filepath is None:
            filepath = self.PROJECT_ROOT / "config.json"
        
        try:
            if not Path(filepath).exists():
                logger.warning(f"Configuration file not found: {filepath}")
                return False
            
            with open(filepath, 'r') as f:
                config_data = json.load(f)
            
            # Update configuration
            if 'model_settings' in config_data:
                self.DEFAULT_MODEL = config_data['model_settings'].get('default_model', self.DEFAULT_MODEL)
                self.CONFIDENCE_THRESHOLD = config_data['model_settings'].get('confidence_threshold', self.CONFIDENCE_THRESHOLD)
                self.IOU_THRESHOLD = config_data['model_settings'].get('iou_threshold', self.IOU_THRESHOLD)
            
            if 'database_settings' in config_data:
                self.DATABASE_CLEANUP_DAYS = config_data['database_settings'].get('cleanup_days', self.DATABASE_CLEANUP_DAYS)
            
            if 'webcam_settings' in config_data:
                self.DEFAULT_CAMERA_ID = config_data['webcam_settings'].get('camera_id', self.DEFAULT_CAMERA_ID)
                self.CAMERA_WIDTH = config_data['webcam_settings'].get('width', self.CAMERA_WIDTH)
                self.CAMERA_HEIGHT = config_data['webcam_settings'].get('height', self.CAMERA_HEIGHT)
                self.CAMERA_FPS = config_data['webcam_settings'].get('fps', self.CAMERA_FPS)
            
            if 'performance_settings' in config_data:
                self.DEVICE_AUTO_DETECT = config_data['performance_settings'].get('device_auto_detect', self.DEVICE_AUTO_DETECT)
                self.USE_HALF_PRECISION = config_data['performance_settings'].get('use_half_precision', self.USE_HALF_PRECISION)
                self.BATCH_SIZE = config_data['performance_settings'].get('batch_size', self.BATCH_SIZE)
            
            logger.info(f"Configuration loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            return False


class ErrorHandler:
    """Error handling and logging utilities."""
    
    @staticmethod
    def log_error(error: Exception, context: str = "Unknown") -> None:
        """Log an error with context information."""
        logger.error(f"Error in {context}: {type(error).__name__}: {error}")
    
    @staticmethod
    def handle_model_error(error: Exception) -> str:
        """Handle model loading errors and return user-friendly message."""
        if "No such file or directory" in str(error):
            return "Model file not found. Please check if the model is downloaded."
        elif "CUDA" in str(error):
            return "CUDA/GPU error. Falling back to CPU inference."
        elif "memory" in str(error).lower():
            return "Insufficient memory. Try reducing image size or using CPU."
        else:
            return f"Model error: {error}"
    
    @staticmethod
    def handle_camera_error(error: Exception) -> str:
        """Handle camera access errors and return user-friendly message."""
        if "cannot open camera" in str(error).lower():
            return "Cannot access camera. Please check camera permissions and connections."
        elif "permission denied" in str(error).lower():
            return "Camera permission denied. Please allow camera access in settings."
        else:
            return f"Camera error: {error}"
    
    @staticmethod
    def handle_database_error(error: Exception) -> str:
        """Handle database errors and return user-friendly message."""
        if "database is locked" in str(error).lower():
            return "Database is busy. Please try again in a moment."
        elif "no such table" in str(error).lower():
            return "Database structure error. The database may need to be reinitialized."
        elif "disk" in str(error).lower():
            return "Disk space error. Please free up some storage space."
        else:
            return f"Database error: {error}"


class PerformanceOptimizer:
    """Performance optimization utilities."""
    
    def __init__(self, config: Config):
        """Initialize performance optimizer with configuration."""
        self.config = config
        self.system_info = config.get_system_info()
    
    def optimize_for_device(self) -> Dict[str, Any]:
        """Get optimized settings based on the current device."""
        optimizations = {
            'batch_size': 1,
            'use_half_precision': False,
            'max_image_size': 640,
            'confidence_threshold': 0.5
        }
        
        device = self.config.get_device()
        
        if device == 'cuda':
            # GPU optimizations
            gpu_memory = self.system_info.get('gpu_memory_gb', 0)
            if gpu_memory >= 8:
                optimizations.update({
                    'batch_size': 2,
                    'use_half_precision': True,
                    'max_image_size': 1024
                })
            elif gpu_memory >= 4:
                optimizations.update({
                    'use_half_precision': True,
                    'max_image_size': 832
                })
        
        elif device == 'cpu':
            # CPU optimizations
            cpu_count = self.system_info.get('cpu_count', 1)
            memory_gb = self.system_info.get('memory_available_gb', 4)
            
            if memory_gb < 4:
                optimizations.update({
                    'max_image_size': 416,
                    'confidence_threshold': 0.6  # Higher threshold for faster processing
                })
            elif cpu_count >= 8:
                optimizations.update({
                    'max_image_size': 832
                })
        
        logger.info(f"Applied optimizations for {device}: {optimizations}")
        return optimizations
    
    def check_system_resources(self) -> Dict[str, bool]:
        """Check if system resources are sufficient for operation."""
        checks = {
            'memory_sufficient': self.system_info.get('memory_percent', 100) < 85,
            'disk_space_sufficient': self.system_info.get('disk_usage_percent', 100) < 90,
            'cpu_available': self.system_info.get('cpu_percent', 100) < 80,
        }
        
        if not all(checks.values()):
            logger.warning("System resources are running low")
            for check, status in checks.items():
                if not status:
                    logger.warning(f"Resource issue: {check}")
        
        return checks
    
    def get_performance_recommendations(self) -> list[str]:
        """Get performance improvement recommendations."""
        recommendations = []
        
        # Check GPU availability
        if not self.system_info.get('gpu_available', False):
            recommendations.append("Consider using a GPU for faster inference")
        
        # Check memory
        if self.system_info.get('memory_percent', 0) > 80:
            recommendations.append("Close other applications to free up memory")
        
        # Check CPU usage
        if self.system_info.get('cpu_percent', 0) > 80:
            recommendations.append("Reduce image resolution or confidence threshold")
        
        # Check disk space
        if self.system_info.get('disk_usage_percent', 0) > 85:
            recommendations.append("Clean up old detection records to free disk space")
        
        return recommendations


# Global configuration instance
config = Config()
error_handler = ErrorHandler()