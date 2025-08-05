import cv2
import time
from datetime import datetime
from src.face_detector import FaceDetector
from src.cloud_api import CloudFaceAPI
from src.database import EventLogger
from config.settings import *

class FacialRecognitionApp:
    def __init__(self):
        self.detector = FaceDetector()
        self.cloud_api = CloudFaceAPI()
        self.logger = EventLogger()
        self.cap = cv2.VideoCapture(CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self._running = False
        self._cloud_available = self._check_cloud_availability()
    
    def _check_cloud_availability(self):
        # Try to initialize a test image to check if cloud API is available
        test_img = cv2.imread("models/test_face.jpg") if cv2.imread("models/test_face.jpg") is not None else None
        if test_img is None:
            # Create a dummy test image
            import numpy as np
            test_img = np.zeros((100, 100, 3), dtype=np.uint8)

        
        # Test cloud API
        result = self.cloud_api.recognize_face(test_img)
        return result is not None or self.cloud_api.client is not None
    
    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None
        
        faces = self.detector.detect_faces(frame)
        results = []
        
        for (x, y, w, h) in faces:
            face_img = self.detector.preprocess_face(frame, (x, y, w, h))
            person_id = None
            
            if self._cloud_available:
                person_id = self.cloud_api.recognize_face(face_img)
            
            if person_id:
                event_type = "staff_login" if person_id.startswith("STAFF") else "vip_detected"
                self.logger.log_event(person_id, event_type)
                results.append({
                    "person_id": person_id,
                    "coords": (x, y, w, h),
                    "event_type": event_type
                })
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if person_id:
                cv2.putText(frame, person_id, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            elif not self._cloud_available:
                cv2.putText(frame, "Cloud API unavailable", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        
        return frame, results
    
    def run(self):
        self._running = True
        while self._running:
            frame, results = self.process_frame()
            if frame is None:
                break
            
            cv2.imshow('Facial Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()
        self.logger.close()
    
    def get_recent_events(self):
        return self.logger.get_recent_events()
    
    def stop(self):
        self._running = False