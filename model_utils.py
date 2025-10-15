import torch
import torchvision
from torchvision.models.video import r3d_18, R3D_18_Weights
import cv2
import numpy as np

# Load pretrained model
weights = R3D_18_Weights.KINETICS400_V1  # Use explicit enum
model = r3d_18(weights=weights)
model.eval()

# Load Kinetics-400 labels
LABELS_URL = "https://raw.githubusercontent.com/deepmind/kinetics-i3d/master/data/label_map.txt"
try:
    import urllib.request
    labels = urllib.request.urlopen(LABELS_URL).read().decode().splitlines()
except:
    labels = [f"Action {i}" for i in range(400)]

# Target input size for R3D-18
INPUT_SIZE = 112
NUM_FRAMES = 16

def read_video_frames(video_path, num_frames=NUM_FRAMES):
    """Read and sample frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return frames

    frame_indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    for idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if idx in frame_indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
            frames.append(frame)
    cap.release()

    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames

def predict_action(video_path):
    frames = read_video_frames(video_path)
    if len(frames) == 0:
        return "No frames extracted from video."

    # Convert frames to tensor [T, H, W, C] -> [C, T, H, W]
    frames_np = np.stack(frames)  # shape [T, H, W, C]
    video_tensor = torch.from_numpy(frames_np).permute(3, 0, 1, 2).float() / 255.0  # [C, T, H, W]

    # Normalize manually with standard ImageNet mean/std
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3,1,1,1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3,1,1,1)
    video_tensor = (video_tensor - mean) / std
    video_tensor = video_tensor.unsqueeze(0)  # add batch dimension [1, 3, T, H, W]

    # Predict
    with torch.no_grad():
        outputs = model(video_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        top_prob, top_class = probs.topk(1, dim=1)

    action_label = labels[top_class.item()] if top_class.item() < len(labels) else f"Action {top_class.item()}"
    confidence = top_prob.item() * 100
    return f"{action_label} ({confidence:.2f}%)"
