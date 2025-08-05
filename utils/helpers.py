import cv2
import numpy as np

def draw_detections(frame, results):
    for result in results:
        x, y, w, h = result["coords"]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, result["person_id"], (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    return frame

def bytes_to_image(bytes_data):
    nparr = np.frombuffer(bytes_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)