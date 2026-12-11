import os
import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp

from config import PreprocessConfig, PathConfig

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
    
def align_face_landmarks(image_np, landmarks):
    """
    Aligns the face image horizontally based on MediaPipe eye keypoints.
    """
    # Verify that eye landmarks exist in the dictionary
    if not landmarks or 'left_eye' not in landmarks or 'right_eye' not in landmarks:
        return image_np
    
    left_eye = np.array(landmarks['left_eye'], dtype=np.float32)
    right_eye = np.array(landmarks['right_eye'], dtype=np.float32)

    # Calculate angle between the two eyes
    dX = right_eye[0] - left_eye[0]
    dY = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dY, dX))
    
    # Calculate center point between the eyes
    eye_center = (
        float((left_eye[0] + right_eye[0]) / 2.0),
        float((left_eye[1] + right_eye[1]) / 2.0)
    )
    
    # Get 2D affine rotation matrix around the eye center
    h, w = image_np.shape[:2]
    M = cv2.getRotationMatrix2D(eye_center, angle, scale=1.0)
    
    # Apply warp affine transformation
    aligned_img = cv2.warpAffine(
        image_np, M, (w, h), flags=cv2.INTER_CUBIC
    )
    
    return aligned_img

def crop_face_with_margin(image_np, bbox):
    """
    Crops the detected face bounding box with an extra margin/padding.
    """
    h, w = image_np.shape[:2]
    x1, y1, x2, y2 = bbox
    
    box_w = x2 - x1
    box_h = y2 - y1
    
    # Calculate padding amounts
    margin_percent = PreprocessConfig.MARGIN_PERCENT
    dw = int(box_w * margin_percent)
    dh = int(box_h * margin_percent)
    
    # Apply padding while ensuring coordinates stay inside image boundaries
    crop_x1 = max(0, int(x1 - dw))
    crop_y1 = max(0, int(y1 - dh))
    crop_x2 = min(w, int(x2 + dw))
    crop_y2 = min(h, int(y2 + dh))
    
    cropped_face = image_np[crop_y1:crop_y2, crop_x1:crop_x2]
    
    return cropped_face

def process_single_image(image_path, face_detector=None, align=True):
    """
    Complete pipeline for a single image:
    1. Read Image
    2. Detect Face & Keypoints
    3. Perform Face Alignment (if enabled)
    4. Crop face with Margin and Resize
    """
    image_np = cv2.imread(image_path)
    if image_np is None:
        return None
    
    if face_detector is None:
        face_detector = MediaPipeFaceDetector()
    
    detections = face_detector.detect_faces(image_np)
    
    # Fallback if no face is detected: center crop
    if len(detections) == 0:
        h, w = image_np.shape[:2]
        crop_size = min(h, w)
        start_x = (w - crop_size) // 2
        start_y = (h - crop_size) // 2
        face_crop = image_np[start_y:start_y+crop_size, start_x:start_x+crop_size]
    else:
        primary_face = detections[0] # Largest detected face
        bbox = primary_face["bbox"]
        landmarks = primary_face.get("landmarks", {})

        # Step 1: Perform Face Alignment based on eye landmarks
        if align and landmarks:
            image_np = align_face_landmarks(image_np, landmarks)
        
        # Step 2: Crop face box with extra padding margin
        face_crop = crop_face_with_margin(image_np, bbox)
    
    # Step 3: Resize to 224x224 for MobileNetV2 input
    face_crop = cv2.resize(face_crop, PreprocessConfig.IMAGE_SIZE)
    face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    
    return face_crop_rgb

def run_offline_preprocessing():
    """
    Preprocess all images in the raw dataset directory and save the
    detected, aligned, cropped, and resized faces to the processed directory.
    """
    raw_dir = PathConfig.DATASET_DIR
    processed_dir = PathConfig.PROCESSED_DATASET_DIR
    image_files = sorted([f for f in os.listdir(raw_dir)])

    print(f"--> Preprocessing {len(image_files)} images (Detect + Align + Crop)...")
    for image_name in tqdm(image_files):
        image_path = os.path.join(raw_dir, image_name)
        face_crop_rgb = process_single_image(image_path)
        cv2.imwrite(os.path.join(processed_dir, image_name), face_crop_rgb)
    
    print("--> Offline preprocessing complete! Saved all faces to:", processed_dir)

if __name__ == "__main__":
    run_offline_preprocessing()