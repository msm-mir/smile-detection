import cv2
import numpy as np
from config import PreprocessConfig
import mediapipe as mp

class MediaPipeFaceDetector:
    """
    Lightweight face detector using Google MediaPipe.
    Extracts face bounding box and keypoints (eyes, nose, mouth).
    """
    def __init__(self, min_detection_confidence=0.5):
        self.mp_face_detection = mp.solutions.face_detection # Module
        self.detector = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence
        )
    
    def detect_faces(self, image_np):
        """
        Detects faces in BGR image.
        Returns bounding boxes and landmarks for alignment.
        """
        h, w, _ = image_np.shape
        rgb_img = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_img)
        
        detections = []
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                
                x1 = int(bboxC.xmin * w)
                y1 = int(bboxC.ymin * h)
                
                box_w = int(bboxC.width * w)
                box_h = int(bboxC.height * h)
                
                # Keypoints (Index 0: Right Eye, Index 1: Left Eye)
                keypoints = detection.location_data.relative_keypoints
                landmarks = {
                    'right_eye': (int(keypoints[0].x * w), int(keypoints[0].y * h)),
                    'left_eye': (int(keypoints[1].x * w), int(keypoints[1].y * h))
                }
                
                detections.append({
                    "bbox": [x1, y1, x1 + box_w, y1 + box_h],
                    "landmarks": landmarks,
                    "score": detection.score[0]
                })
        
        return detections
    
