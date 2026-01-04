import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd


class FundusDataset(Dataset):
    def __init__(self, csv_file, task="diabetes", transform=None):
        """
        Args:
            csv_file: CSV with columns: [img_path, diabetes_label, heart_label]
            task: "diabetes" or "heart"
            transform: torchvision transforms
        """
        self.df = pd.read_csv(csv_file)
        self.task = task
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                     [0.229, 0.224, 0.225])

        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["img_path"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = transforms.ToPILImage()(img)
        img = self.transform(img)

        if self.task == "diabetes":
            label = torch.tensor(int(row["diabetes_label"]), dtype=torch.long)  # <-- long
        elif self.task == "heart":
            label = torch.tensor(int(row["heart_label"]), dtype=torch.long)     # <-- long
        else:
            raise ValueError("Task must be 'diabetes' or 'heart'")

        return img, label

