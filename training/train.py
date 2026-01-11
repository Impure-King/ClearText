import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torch.amp import GradScaler, autocast
from datasets import load_dataset

# Import Hack to see sibling directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model import SimpleUNet
from dataset import RealisticBlurDataset

# CONFIG
DATA_DIR = "data"
CSV_PATH = f"{DATA_DIR}/train_labels.csv"
CHECKPOINT_DIR = "../backend/checkpoints"
MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "cleartext_vgg.pth")
BATCH_SIZE = 16
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. SETUP DATA (If missing)
if not os.path.exists(CSV_PATH):
    print("Downloading Data...")
    os.makedirs(DATA_DIR, exist_ok=True)
    dataset = load_dataset("chainyo/rvl-cdip", split="train", streaming=True)
    rows = []
    count = 0
    for item in dataset:
        if count >= 2000: break
        path = f"{DATA_DIR}/{count}.jpg"
        if item['image'].mode != 'RGB': item['image'] = item['image'].convert('RGB')
        item['image'].save(path)
        rows.append({"file_path": path})
        count += 1
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)

# 2. LOSS (VGG Perceptual)
class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.vgg_layers = nn.Sequential(*list(vgg.children())[:35]).eval()
        for p in self.vgg_layers.parameters(): p.requires_grad = False
    def forward(self, x, y):
        return nn.functional.l1_loss(self.vgg_layers(x), self.vgg_layers(y))

# 3. TRAIN LOOP
def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    tx = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    ds = RealisticBlurDataset(CSV_PATH, transform=tx)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    
    model = SimpleUNet().to(DEVICE)
    l1 = nn.L1Loss().to(DEVICE)
    vgg = VGGLoss().to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-4)
    scaler = GradScaler('cuda')
    
    print("Starting Training...")
    for epoch in range(EPOCHS):
        model.train()
        for i, (blur, sharp) in enumerate(loader):
            blur, sharp = blur.to(DEVICE), sharp.to(DEVICE)
            opt.zero_grad()
            
            with autocast(device_type='cuda', dtype=torch.float16):
                out = model(blur)
                loss = l1(out, sharp) + 0.2 * vgg(out, sharp)
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            
            if i % 50 == 0: print(f"Ep {epoch+1} | Loss: {loss.item():.4f}")
            
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Saved Checkpoint: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()