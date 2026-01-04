import torch
import cv2
from torchvision import transforms
from models.multitask_model import HeartModel

device = "cuda" if torch.cuda.is_available() else "cpu"

def predict(image_path):
    model = HeartModel().to(device)
    model.load_state_dict(torch.load("weights/heart_model.pth", map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    img = cv2.imread(image_path)[:,:,::-1]
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img).item()

    return "Heart Disease Risk" if pred > 0.5 else "No Heart Disease Risk"
