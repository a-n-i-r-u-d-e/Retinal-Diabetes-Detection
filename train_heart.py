import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from utils.dataset import FundusDataset
from models.multitask_model import HeartModel

device = "cuda" if torch.cuda.is_available() else "cpu"

train_dataset = FundusDataset("data/train_heart.csv", task="heart")
val_dataset   = FundusDataset("data/val_heart.csv", task="heart")

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16)

model = HeartModel().to(device)
criterion = nn.BCELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device).float()
        preds = model(imgs).squeeze(1)
        loss = criterion(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} - Loss: {loss.item()}")

torch.save(model.state_dict(), "weights/heart_model.pth")
