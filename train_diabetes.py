import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from utils.dataset import FundusDataset
from models.multitask_model import DiabetesModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
train_dataset = FundusDataset("data/train_diabetes.csv", task="diabetes")
val_dataset   = FundusDataset("data/val_diabetes.csv", task="diabetes")

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16)

# Model
model = DiabetesModel(num_classes=5).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device).long()

        preds = model(imgs)  # [batch, 5]
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(preds, 1)   # get class index
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    print(f"Epoch {epoch+1} - Loss: {total_loss/len(train_loader):.4f}, Acc: {train_acc:.4f}")

# Save model
torch.save(model.state_dict(), "weights/diabetes_model.pth")
