import os
from dotenv import load_dotenv

load_dotenv()

# Cloud Provider Configuration
CLOUD_PROVIDER = os.getenv("CLOUD_PROVIDER", "amazon")  # 'amazon' or 'azure'

# AWS Configuration
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Azure Configuration
AZURE_FACE_API_KEY = os.getenv("AZURE_FACE_API_KEY")
AZURE_FACE_ENDPOINT = os.getenv("AZURE_FACE_ENDPOINT")

# Model Paths
HAAR_CASCADE_PATH = os.path.join("models", "haarcascade_frontalface_default.xml")



# Get the current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'data', 'recognition.db')}")
 
# Camera Settings
CAMERA_ID = 0  # Default camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480