import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Security
    SECRET_KEY = os.getenv('SECRET_KEY', 'default-secret-key-change-in-production')
    
    # Session configuration
    PERMANENT_SESSION_LIFETIME = timedelta(days=30)  # Remember me for 30 days
    SESSION_COOKIE_SECURE = os.getenv('FLASK_ENV', 'development') == 'production'
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    # File handling
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', os.path.join(BASE_DIR, 'static_files', 'uploads'))
    TEMP_FOLDER = os.getenv('TEMP_FOLDER', os.path.join(BASE_DIR, 'static_files', 'temp'))
    PRIVATE_MEDIA_FOLDER = os.getenv('PRIVATE_MEDIA_FOLDER', os.path.join(BASE_DIR, 'instance', 'media'))
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'mp4', 'avi', 'mov', 'webm'}
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 100 * 1024 * 1024))  # 100MB default
    
    # Environment
    DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    ENV = os.getenv('FLASK_ENV', 'development')
    
    # Phase 21 / Requirement 9B: Model Confidence Calibration Parameters
    IMAGE_CANDIDATE_TEMPERATURE = float(os.getenv('FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE', '2.5969'))
    IMAGE_MLP_TEMPERATURE = float(os.getenv('FALSIFYX_IMAGE_MLP_TEMPERATURE', '1.7981'))
    IMAGE_LINEAR_TEMPERATURE = 1.0
    VIDEO_TEMPERATURE = 1.0
    CALIBRATION_ENABLED = os.getenv('FALSIFYX_CALIBRATION_ENABLED', 'True').lower() == 'true'
    
    # Authentication & User Credentials Storage
    USER_CREDENTIALS_FILE = os.getenv('USER_CREDENTIALS_FILE', os.path.join(BASE_DIR, 'instance', 'users.json'))
    USERS = {
        'admin': 'Admin123!',  # Updated: 8 chars, uppercase, lowercase, number, special
        'user': 'Demo123!'     # Updated: 8 chars, uppercase, lowercase, number, special
    }
    
    @staticmethod
    def init_app(app):
        """Initialize application with config"""
        try:
            # Only create directories if not in serverless environment
            if not os.environ.get('VERCEL') and not os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
                # Ensure upload, temp, instance and private media directories exist
                os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
                os.makedirs(Config.TEMP_FOLDER, exist_ok=True)
                os.makedirs(os.path.dirname(Config.USER_CREDENTIALS_FILE), exist_ok=True)
                os.makedirs(os.path.join(Config.PRIVATE_MEDIA_FOLDER, 'images'), exist_ok=True)
                os.makedirs(os.path.join(Config.PRIVATE_MEDIA_FOLDER, 'videos'), exist_ok=True)
        except Exception as e:
            print(f"Directory creation skipped in serverless environment: {e}")
    