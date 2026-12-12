import os
import cv2
import shutil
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
    
def crop_face_with_margin(image_np, bbox):
    """
    Crops the detected face bounding box with an extra margin/padding.
    """
    h, w = image_np.shape[:2]
    x1, y1, x2, y2 = bbox
    
    box_w = x2 - x1
    box_h = y2 - y1

    if box_w <= 0 or box_h <= 0:
        return None, None
    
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
    if cropped_face.size == 0:
        return None, None
    
    return cropped_face, (crop_x1, crop_y1)

def align_face_landmarks(cropped_face, landmarks, crop_origin):
    """
    Aligns the face image horizontally based on MediaPipe eye keypoints.
    """
    # Verify that eye landmarks exist in the dictionary
    if not landmarks or 'left_eye' not in landmarks or 'right_eye' not in landmarks:
        return cropped_face

    crop_x, crop_y = crop_origin
    
    left_eye = np.array(landmarks['left_eye'], dtype=np.float32)
    right_eye = np.array(landmarks['right_eye'], dtype=np.float32)

    # Convert global coordinates to local crop coordinates
    left_eye -= np.array([crop_x, crop_y], dtype=np.float32)
    right_eye -= np.array([crop_x, crop_y], dtype=np.float32)

    h, w = cropped_face.shape[:2]

    # Validate landmark coordinates
    for point in (left_eye, right_eye):
        if not (0 <= point[0] < w and 0 <= point[1] < h):
            return cropped_face

    # Calculate angle between the two eyes
    dX = left_eye[0] - right_eye[0]
    dY = left_eye[1] - right_eye[1]
    angle = np.degrees(np.arctan2(dY, dX))
    
    # Calculate center point between the eyes
    eye_center = (
        float((left_eye[0] + right_eye[0]) / 2.0),
        float((left_eye[1] + right_eye[1]) / 2.0)
    )
    
    # Get 2D affine rotation matrix around the eye center
    M = cv2.getRotationMatrix2D(eye_center, angle, scale=1.0)
    
    # Apply warp affine transformation
    aligned_img = cv2.warpAffine(
        cropped_face, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )
    
    return aligned_img

def process_single_image(image_np, primary_face):
    """
    Complete pipeline for a single image:
    1. Detect Face & Keypoints
    2. Crop face with Margin
    3. Perform Face Alignment
    4. Resize
    """
    bbox = primary_face["bbox"]
    landmarks = primary_face.get("landmarks", {})

    # Step 1: Crop face box with extra padding margin
    cropped_face, crop_origin = crop_face_with_margin(image_np, bbox)
    if cropped_face is None:
        return None
    
    # Step 2: Perform Face Alignment based on eye landmarks
    if landmarks:
        aligned_face = align_face_landmarks(cropped_face, landmarks, crop_origin)
    else:
        aligned_face = cropped_face
    
    # Step 3: Resize to 224x224 for model input
    preprocessed_face = cv2.resize(aligned_face, PreprocessConfig.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    
    return preprocessed_face

def run_offline_preprocessing():
    """
    Preprocess all images in the raw dataset directory and save the
    detected, aligned, cropped, and resized faces to the processed directory.
    """
    raw_dir = PathConfig.DATASET_DIR
    processed_dir = PathConfig.PROCESSED_DATASET_DIR
    image_files = sorted([f for f in os.listdir(raw_dir)])

    # Remove the previous processed dataset directory
    if os.path.exists(processed_dir):
        shutil.rmtree(processed_dir)

    # Create a fresh directory
    os.makedirs(processed_dir, exist_ok=True)

    print(f"--> Preprocessing {len(image_files)} images (Detect + Align + Crop)...")
    face_detector = MediaPipeFaceDetector()
    for image_name in tqdm(image_files):
        image_np = cv2.imread(os.path.join(raw_dir, image_name))
        if image_np is None or image_np.size == 0:
            continue

        detections = face_detector.detect_faces(image_np)
        if len(detections) != 0:
            primary_face = max(detections, key=lambda face: (
                    (face["bbox"][2] - face["bbox"][0]) * (face["bbox"][3] - face["bbox"][1])
            )) # Largest detected face
        else:
            continue # If no face is detected
        
        face_crop = process_single_image(image_np, primary_face)
        cv2.imwrite(os.path.join(processed_dir, image_name), face_crop)
    
    print("--> Offline preprocessing complete! Saved all faces to:", processed_dir)

if __name__ == "__main__":
    run_offline_preprocessing()