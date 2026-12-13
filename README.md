# smile-detection

A deep learning-based smile detection system that classifies facial expressions as **smiling** or **non-smiling** in static images and real-time video streams. The project uses **EfficientNet-B2** with transfer learning and fine-tuning, along with MediaPipe for face detection and preprocessing.

## Overview

This project implements an end-to-end smile detection pipeline using the GENKI-4K dataset. Facial regions are detected, cropped, aligned, and resized before being passed to a convolutional neural network for classification.

The system supports both model training and real-time smile detection through a webcam or a video file.

## Features

- Face detection using MediaPipe.
- Face cropping with additional margins.
- Facial alignment using eye landmarks.
- Image resizing and normalization.
- Data augmentation during training.
- Transfer learning with a pretrained EfficientNet-B2 model.
- Two-phase training: classifier head training and backbone fine-tuning.
- Model evaluation using Accuracy, Precision, Recall, and F1-score.
- Real-time smile detection from webcam or video input.
- Temporal smoothing to reduce frame-to-frame prediction fluctuations.
- Visual feedback using bounding boxes and confidence scores.

## Model Architecture

The project uses **EfficientNet-B2**, a convolutional neural network pretrained on ImageNet.

The original classification head is replaced with a custom binary classification head consisting of:

- Dropout
- Fully connected layer (128 units)
- ReLU activation
- Dropout
- Output layer (1 unit)

The model produces a logit for binary classification. `BCEWithLogitsLoss` is used during training, and the sigmoid function converts logits into smile probabilities during inference.

### Training Strategy

Training is performed in two phases:

1. **Classifier Head Training:** The pretrained backbone is frozen, and only the newly added classification head is trained.
2. **Fine-Tuning:** The backbone is unfrozen, allowing the model to adapt its pretrained features to the smile detection task.

## Dataset

This project uses the **GENKI-4K** dataset, which contains facial images labeled according to whether the person is smiling.

The dataset is divided into three subsets using stratified sampling: 70% for training, 15% for validation, and 15% for testing.

Data augmentation is applied to training images using random horizontal flipping, rotation, and brightness/contrast adjustments.

## Preprocessing Pipeline

Before training, the following preprocessing steps are applied:

1. Detect faces in the original images using MediaPipe.
2. Select the largest detected face in each image.
3. Crop the face region with an additional margin.
4. Align the face using eye landmarks.
5. Resize the resulting face image to 224 × 224 pixels.

The processed images are saved and used by the training pipeline.

## Project Structure

```text
smile-detection/
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── utils.py
│   └── inference_video.py
├── README.md
└── .gitignore
```

The `data/` and `weights/` directories are created under `src/` by the project configuration and preprocessing/training scripts.

Expected data layout:

```text
src/
├── data/
│   ├── files/             # Original GENKI-4K images
│   ├── labels.txt         # Dataset labels
│   └── processed_faces/   # Preprocessed face images
└── results/
|   └── training_log.txt   # Training and Test results with evaluation metrics
└── weights/
    └── best_model.pth     # Trained model checkpoint
```

## Dataset Setup

1. Obtain the GENKI-4K dataset.
2. Place the original dataset images in:

```text
src/data/files/
```

3. Place the dataset label file at:

```text
src/data/labels.txt
```

Make sure the image filenames and label-file ordering follow the GENKI-4K format expected by the dataset loader.

## Usage

Run the following commands from the `src/` directory.

### 1. Face Preprocessing

Run the preprocessing script to detect, crop, align, and resize faces:

```bash
python utils.py
```

The processed images will be saved in:

```text
src/data/processed_faces/
```

**Note:** Running this script recreates the processed face directory, replacing its previous contents.

### 2. Model Training

Start the training process:

```bash
python train.py
```

The training script performs both training phases and evaluates the model using the validation and test datasets.

The best model checkpoint is saved at:

```text
src/weights/best_model.pth
```

### 3. Real-Time Smile Detection

After training, run:

```bash
python inference_video.py
```

The system uses the default webcam (`source=0`) to detect faces and classify their expressions in real time.

To use a video file instead, change the inference source:

```python
inference_system.run(source="path/to/video.mp4")
```

During inference:

- Green bounding boxes indicate detected smiling faces.
- Red bounding boxes indicate non-smiling faces.
- The predicted smile probability is displayed on the video.
- Temporal smoothing helps stabilize predictions across consecutive frames.

**Keyboard Controls:**

| Key | Action |
|---|---|
| `q` | Quit the application |
| `s` | Save a screenshot of the current frame |

## Evaluation Metrics

The model is evaluated using the following metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score**.

### Results

| Metric | Test Result |
|---|---:|
| Accuracy | 95.15% |
| Precision | 0.9594 |
| Recall | 0.9505 |
| F1-Score | 0.9549 |

## Technologies Used

- Python >= 3.10, <= 3.12
- PyTorch
- Torchvision
- EfficientNet-B2
- OpenCV
- MediaPipe
- NumPy
- scikit-learn
- Pillow
