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
    
