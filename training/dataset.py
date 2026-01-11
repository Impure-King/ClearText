import pandas as pd
import numpy as np
import cv2
from PIL import Image
from torch.utils.data import Dataset
import os

class RealisticBlurDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def generate_blur(self, image_np):
        # Random kernel size (5 to 18)
        k_size = np.random.randint(5, 18) 
        kernel = np.zeros((k_size, k_size))
        
        # Random Motion Blur Angle
        x1, y1 = np.random.randint(0, k_size), np.random.randint(0, k_size)
        x2, y2 = np.random.randint(0, k_size), np.random.randint(0, k_size)
        cv2.line(kernel, (x1, y1), (x2, y2), 1, thickness=1)
        
        kernel /= np.sum(kernel) if np.sum(kernel) > 0 else 1
        return cv2.filter2D(image_np, -1, kernel)

    def __getitem__(self, idx):
        path = self.data.iloc[idx]['file_path']
        image = Image.open(path).convert("RGB")
        image_np = np.array(image)
        
        blur_np = self.generate_blur(image_np)
        
        blur_pil = Image.fromarray(blur_np)
        sharp_pil = Image.fromarray(image_np)
        
        if self.transform:
            blur_t = self.transform(blur_pil)
            sharp_t = self.transform(sharp_pil)
            
        return blur_t, sharp_t