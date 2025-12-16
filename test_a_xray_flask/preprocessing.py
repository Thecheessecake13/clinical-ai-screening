import time
import io
import numpy as np
import torch
import cv2
import pydicom
from PIL import Image
import torchxrayvision as xrv


def load_and_preprocess(file):
    start = time.time()

    filename = file.filename.lower()
    raw = file.read()

    # load image
    if filename.endswith(".dcm"):
        dcm = pydicom.dcmread(io.BytesIO(raw))
        dcm.file_meta = None  
        img = dcm.pixel_array.astype(np.float32)

    else:
        img = Image.open(io.BytesIO(raw)).convert("L")
        img = np.array(img).astype(np.float32)

    #  2D grayscale 
    if img.ndim == 3:
        img = img[:, :, 0]

    # Normalize 
    img = img - img.min()
    img = img / (img.max() + 1e-8)

    # Resize to model expected size 
    img = cv2.resize(img, (224, 224))

    # TorchXRayVision transform 
    img = xrv.datasets.normalize(img, 255)

    # Shape: (1, 1, H, W) 
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()

    preprocess_ms = (time.time() - start) * 1000
    return img_tensor, preprocess_ms
