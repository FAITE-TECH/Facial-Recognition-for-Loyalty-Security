# Facial Recognition for Loyalty & Security

## Features
- Staff authentication using facial recognition
- VIP customer detection for personalized services
- Real-time face detection and recognition
- Access logging and security monitoring

## File Structure
```
facial-recognition-system/
├── .gitignore
├── README.md
├── requirements.txt
├── config/
│   └── settings.py
├── models/
│   └── haarcascade_frontalface_default.xml
├── src/
│   ├── __init__.py
│   ├── face_detector.py
│   ├── cloud_api.py
│   ├── database.py
│   └── main.py
├── app.py
└── utils/
    ├── __init__.py
    └── helpers.py

```

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Download face detection model (see below)
3. Configure API keys in `config/settings.py`
4. Run application: `streamlit run app.py`

## Model Download
Download the Haar Cascade model from:
https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml

Save it as `models/haarcascade_frontalface_default.xml`

## Configuration
Set environment variables for your cloud provider:
- AWS: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
- Azure: `AZURE_FACE_API_KEY`, `AZURE_FACE_ENDPOINT`