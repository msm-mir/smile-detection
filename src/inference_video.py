import os
import cv2
import torch
import numpy as np
from PIL import Image
from collections import deque
from torchvision import transforms

from config import PathConfig, TrainConfig, PreprocessConfig, InferenceConfig
from utils import MediaPipeFaceDetector, process_single_image
from models import EfficientNetB2SmileDetector

class TemporalSmoother:
    """
    Applies moving average temporal smoothing to prediction probabilities across consecutive frames.
    """
    def __init__(self, window_size=5):
        self.buffer = deque(maxlen=window_size)
    
    def update(self, val):
        self.buffer.append(val)
        return sum(self.buffer) / len(self.buffer)

class SmileVideoInference:
    """
    Main real-time inference class for webcam and video smile detection.
    """
    def __init__(self, model_path=PathConfig.BEST_MODEL_PATH):
        self.device = torch.device(TrainConfig.DEVICE)
        
        # Load pre-trained model
        self.model = EfficientNetB2SmileDetector(pretrained=False, freeze_backbone=False)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"--> Loaded model weights successfully from: {model_path}")
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize detector and temporal smoothers
        self.face_detector = MediaPipeFaceDetector()
        self.smoothers = {} # Dictionary to store smoothers for active face slots

        self.transform = transforms.Compose([
            transforms.Resize(PreprocessConfig.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def preprocess_crop(self, face_crop_bgr):
            """
            Preprocesses a cropped face image to PyTorch tensor matching ImageNet normalization.
            """
            rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self.transform(pil_img).unsqueeze(0)
            return tensor.to(self.device)
        
    def run(self, source=0):
        """
        Runs live inference on video stream or webcam.
        Args:
        source: 0 for default webcam, or path string to video file.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open video source: {source}")
            return
        
        print("\n" + "="*50)
        print("Live Smile Detection Running...")
        print("Press 'q' to Quit | Press 's' to Save Screenshot")
        print("="*50 + "\n")
        
        screenshot_counter = 1
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect faces in frame
            detections = self.face_detector.detect_faces(frame)
            if len(detections) != 0:
                for idx, face_info in enumerate(detections):
                    x1, y1, x2, y2 = face_info["bbox"]
                    
                    preprocessed_face = process_single_image(frame, face_info)
                    
                    # Run PyTorch Model Inference
                    tensor_input = self.preprocess_crop(preprocessed_face)
                    with torch.no_grad():
                        logit = self.model(tensor_input)
                        raw_prob = torch.sigmoid(logit).item()
                    
                    # Apply Temporal Smoothing across consecutive frames
                    if idx not in self.smoothers:
                        self.smoothers[idx] = TemporalSmoother(window_size=InferenceConfig.SMOOTHING_WINDOW_SIZE)
                    smooth_prob = self.smoothers[idx].update(raw_prob)
                    
                    # Determine Label and Color Code
                    is_smiling = smooth_prob >= InferenceConfig.SMILE_THRESHOLD
                    color = (0, 255, 0) if is_smiling else (0, 0, 255) # Green if smiling, Red otherwise
                    status_text = "Smiling" if is_smiling else "Neutral"
                    
                    # 1. Draw Bounding Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # 2. Draw Smile Intensity Progress Bar
                    bar_x = x1
                    bar_y = y2 + 10
                    bar_w = x2 - x1
                    bar_h = 12
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
                    
                    fill_w = int(bar_w * smooth_prob)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
                    
                    # 3. Draw Text Label with Percentage
                    label = f"{status_text} ({smooth_prob * 100:.1f}%)"
                    cv2.putText(
                        frame, label, (x1, max(y1 - 12, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
                    )
                
            # Display Output Frame
            cv2.imshow("Smile Detection System - Deep Learning Project", frame)
            
            # Key press actions
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_path = f"screenshot_{screenshot_counter}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"--> Saved screenshot to {save_path}")
                screenshot_counter += 1
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Path to trained checkpoint
    model_checkpoint = PathConfig.BEST_MODEL_PATH
    
    inference_system = SmileVideoInference(model_path=model_checkpoint)
    
    # Run on default live webcam (index 0)
    inference_system.run(source=0)