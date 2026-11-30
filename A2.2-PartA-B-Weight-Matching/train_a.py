%%writefile train_a.py
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_images", type=Path, required=True)
    parser.add_argument("--train_masks", type=Path, required=True)
    parser.add_argument("--output_weight", type=Path, required=True)
    return parser.parse_args()

y_train = np.load("/kaggle/input/datasets/rudradityasinghnegi/2-2-assignment/masks.npy")
x_train = np.load("/kaggle/input/datasets/rudradityasinghnegi/2-2-assignment/images.npy")

dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
dataloader = DataLoader(dataset, batch_size=10, shuffle=False)

def main() -> None:
    args = parse_args()
    seed_everything(42)
    class Toynut(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Sequential(
                nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1, stride=1, bias=True),
                nn.ReLU()
            )
            self.layer2 = nn.Sequential(
                nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1, stride=2, bias=True),
                nn.ReLU()
            )
            self.layer3 = nn.MaxPool2d(kernel_size=2, stride=None)
            
            self.layer4 = nn.Sequential(
                nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=2, stride=2, padding=0, bias=True),
                nn.ReLU()
            )
            self.layer5 = nn.Sequential(
                nn.ConvTranspose2d(in_channels=8, out_channels=8, kernel_size=2, stride=2, padding=0, bias=True),
                nn.ReLU()
            )
            self.layer6 = nn.Conv2d(in_channels=8, out_channels=2, kernel_size=1, stride=1, padding=0, bias=True)
    
        def forward(self, x):
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.layer5(x)
            x = self.layer6(x)
            return x

    model = Toynut()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    
    args.output_weight.mkdir(parents=True, exist_ok=True)
    
    for epochs in range(2):
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if i == 0 and epochs == 0:
                torch.save(model.state_dict(), args.output_weight / "output_weight_a_b1.pt")
            elif i==1 and epochs == 0:
                torch.save(model.state_dict(), args.output_weight / "output_weight_a_b2.pt")
        if epochs==0:
            torch.save(model.state_dict(), args.output_weight / "output_weight_a_e1.pt")
        elif epochs==1:
            torch.save(model.state_dict(), args.output_weight / "output_weight_a_e2.pt")

if __name__ == "__main__":
    main()