from segmenty.UNet.model.model import UNETBasedModel, DocLayNetDataset
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from segmenty.UNet.consts import (
    COCO_VAL, COCO_TRAIN, epochs, lr, patience, batch_size, workers)
from utils.augment import (
    randomNoise, randomBrightness, randomSharpen, randomBlur, randomContrast)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bestLoss = float("inf")
counter = 0
# Dataset
trainDataset = DocLayNetDataset(
    COCO_TRAIN,
    _transforms=[
        randomBrightness,
        randomContrast,
        randomNoise,
        randomBlur,
        randomSharpen
        ])
valDataset = DocLayNetDataset(COCO_VAL)

train_loader = DataLoader(trainDataset,
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=workers,
                          pin_memory=True)
val_loader = DataLoader(valDataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=0,
                        pin_memory=False)

model = UNETBasedModel()
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(),
                              lr=lr,
                              weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                                                       optimizer,
                                                       factor=0.5,
                                                       patience=patience // 3
                                                      )
scaler = GradScaler("cuda")
criterion = torch.nn.CrossEntropyLoss()
last = 0
print("Rozpoczecie trenowania...")
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    batch = 0
    for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()
        batch += 1
    print(f"EPOCH {epoch+1}: {epoch_loss} AVG: {epoch_loss/batch}")
    model.eval()
    val_loss = 0
    batch = 0
    with torch.no_grad():
        iterator = tqdm(val_loader, desc=f"Epoch {epoch+1} validation")
        for images, targets in iterator:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            val_loss += loss
            batch += 1
    val_avg = val_loss/batch
    print(f"LOSS: {val_loss}, AVG: {val_loss/batch}")
    if val_loss < bestLoss:
        bestLoss = val_loss
        last = epoch
        counter = 0
        torch.save(model.state_dict(), "model.pt")
        print("Saved best model")
    else:
        counter += 1
        print(f"No improvement from previous epochs, last: {last+1}")
    print(f"LR: {optimizer.param_groups[0]['lr']}")
    if counter >= patience:
        print("EARLY STOPPING!")
        break
    scheduler.step(val_loss)
