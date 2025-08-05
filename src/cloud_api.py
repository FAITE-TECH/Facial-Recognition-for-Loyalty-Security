import io
import cv2  # Add this import
import boto3
from azure.cognitiveservices.vision.face import FaceClient
from msrest.authentication import CognitiveServicesCredentials
from config.settings import *

class CloudFaceAPI:
    def __init__(self):
        if CLOUD_PROVIDER == "amazon":
            self.client = boto3.client(
                'rekognition',
                aws_access_key_id=AWS_ACCESS_KEY_ID,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
                region_name=AWS_REGION
            )
        elif CLOUD_PROVIDER == "azure":
            credentials = CognitiveServicesCredentials(AZURE_FACE_API_KEY)
            self.client = FaceClient(AZURE_FACE_ENDPOINT, credentials)
    
    def recognize_face(self, face_image):
        if CLOUD_PROVIDER == "amazon":
            return self._recognize_with_aws(face_image)
        elif CLOUD_PROVIDER == "azure":
            return self._recognize_with_azure(face_image)
    
    def _recognize_with_aws(self, face_image):
        _, img_encoded = cv2.imencode('.jpg', face_image)
        img_bytes = img_encoded.tobytes()
        
        try:
            response = self.client.search_faces_by_image(
                CollectionId='staff_vip_collection',
                Image={'Bytes': img_bytes},
                MaxFaces=1,
                FaceMatchThreshold=85
            )
            if response['FaceMatches']:
                return response['FaceMatches'][0]['Face']['ExternalImageId']
            return None
        except Exception as e:
            print(f"AWS Recognition Error: {e}")
            return None
    
    def _recognize_with_azure(self, face_image):
        _, img_encoded = cv2.imencode('.jpg', face_image)
        img_bytes = img_encoded.tobytes()
        
        try:
            detected_faces = self.client.face.detect_with_stream(
                image=img_bytes,
                return_face_id=True
            )
            
            if not detected_faces:
                return None
                
            face_ids = [face.face_id for face in detected_faces]
            results = self.client.face.identify(
                face_ids=face_ids,
                person_group_id='staff_vip_group'
            )
            
            if results and results[0].candidates:
                return results[0].candidates[0].person_id
            return None
        except Exception as e:
            print(f"Azure Recognition Error: {e}")
            return None