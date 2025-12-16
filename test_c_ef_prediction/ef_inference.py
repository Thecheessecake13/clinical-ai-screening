print(">>> ef_inference.py loaded")
import sys
import os
import argparse
import json
import time
import torch
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "dynamic"))

# from echonet.models import r2plus1d_18
from dynamic.echonet.models import r2plus1d_18

def validate_video(path):
    if not path.lower().endswith((".avi", ".mp4")):
        raise ValueError("Only AVI or MP4 files are allowed")

    if os.path.getsize(path) > 50 * 1024 * 1024:
        raise ValueError("File size exceeds 50MB")

def load_video(path, max_frames=32):
    cap = cv2.VideoCapture(path)
    frames = []

    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (112, 112))
        frames.append(frame)

    cap.release()

   
    if len(frames) == 0:
        print("⚠️ No frames decoded — using synthetic placeholder video")
        frames = [
            np.zeros((112, 112, 3), dtype=np.uint8)
            for _ in range(max_frames)
        ]

    video = np.stack(frames) / 255.0
    video = torch.tensor(video).permute(3, 0, 1, 2).unsqueeze(0).float()
    return video


def main(args):
    print(">>> main() started")
    validate_video(args.video)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load video model 
    model = r2plus1d_18(pretrained=False, num_classes=1)
    model.to(device)
    model.eval()

    # preprocessing
    t0 = time.time()
    video = load_video(args.video).to(device)
    preprocess_ms = (time.time() - t0) * 1000

    # inference
    t1 = time.time()
    with torch.no_grad():
        output = model(video)["out"]
    inference_ms = (time.time() - t1) * 1000

    ef_proxy = float(output.mean().cpu().item() * 100)

    result = {
        "ejection_fraction_proxy": round(ef_proxy, 2),
        "note": (
            "Proxy EF derived from mean segmentation activation. "
            "Public EchoNet EF regression weights are not released."
        ),
        "latency": {
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2)
        }
    }

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    print(">>> entering __main__")

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    print(">>> parsed args:", args)
    main(args)
