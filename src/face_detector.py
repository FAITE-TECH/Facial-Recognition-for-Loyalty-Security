import cv2
import numpy as np
from config.settings import HAAR_CASCADE_PATH

class FaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        if self.face_cascade.empty():
            raise IOError(f"Failed to load Haar Cascade model from {HAAR_CASCADE_PATH}")
    
    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces
    
    def preprocess_face(self, frame, face_coords):
        x, y, w, h = face_coords
        face_img = frame[y:y+h, x:x+w]
        return cv2.resize(face_img, (160, 160))