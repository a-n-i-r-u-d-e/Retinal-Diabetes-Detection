import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import io
from models.multitask_model import DiabetesModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ define same transform as training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# load model
model = DiabetesModel(num_classes=5)   # 5 classes for multiclass
model.load_state_dict(torch.load("weights/diabetes_model.pth", map_location=device),strict=False)
model.to(device)
model.eval()

def predict(img, metadata=None):
    """
    Predict diabetes class from retinal image.
    img: can be bytes, str (file path), PIL.Image.Image, or numpy.ndarray
    """

    # Case 1: raw bytes (from uploaded file)
    if isinstance(img, bytes):
        img = Image.open(io.BytesIO(img)).convert("RGB")

    # Case 2: file path (string)
    elif isinstance(img, str):
        img = Image.open(img).convert("RGB")

    # Case 3: numpy array (cv2)
    elif isinstance(img, np.ndarray):
        if img.shape[-1] == 3:  # BGR → RGB
            img = img[..., ::-1]
        img = Image.fromarray(img)

    # Case 4: already PIL
    elif isinstance(img, Image.Image):
        img = img.convert("RGB")

    else:
        raise TypeError(f"Unsupported input type: {type(img)}")

    # Apply transform
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        pred_class = output.argmax(dim=1).item()

    # Optional: remove metadata logic if you want simple multiclass
    return pred_class
