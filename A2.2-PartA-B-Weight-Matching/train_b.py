%%writefile train_b.py
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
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


def main() -> None:
    args = parse_args()
    seed_everything(42)

    y_train = np.load(args.train_masks)
    x_train = np.load(args.train_images)
    dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))  
    dataloader = DataLoader(dataset, batch_size=10, shuffle=False)

    class unet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder1 = nn.Sequential(
                nn.Conv2d(1, 64, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
            )
            self.encoder2 = nn.Sequential(
                nn.Conv2d(64, 128, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
            )
            self.encoder3 = nn.Sequential(
                nn.Conv2d(128, 256, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
            )
            self.encoder4 = nn.Sequential(
                nn.Conv2d(256, 512, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
            )
            self.encoder5 = nn.Sequential(
                nn.Conv2d(512, 1024, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(1024, 1024, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(1024, 512, 2, stride=2, bias=False)
            )
            self.encoder6 = nn.Sequential(
                nn.Conv2d(1024, 512, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(512, 256, 2, stride=2, bias=False)
            )
            self.encoder7 = nn.Sequential(
                nn.Conv2d(512, 256, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, 2, stride=2, bias=False)

            )
            self.encoder8 = nn.Sequential(
                nn.Conv2d(256, 128, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 2, stride=2, bias=False)
            )
            self.conv9 = nn.Sequential(
                nn.Conv2d(128, 64, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, 1, 1, bias=False),
                nn.ReLU(inplace=True),
            )
            self.convfinal = nn.Conv2d(64, 2, 1, bias=False)

        def forward(self, x):
            x1 = self.encoder1(x)
            x1_pool = F.max_pool2d(x1, 2)
            x2 = self.encoder2(x1_pool)
            x2_pool = F.max_pool2d(x2, 2)
            x3 = self.encoder3(x2_pool)
            x3_pool = F.max_pool2d(x3, 2)
            x4 = self.encoder4(x3_pool)
            x4_pool = F.max_pool2d(x4, 2)
            x5 = self.encoder5(x4_pool)
            x6 = self.encoder6(torch.cat((x4, x5), dim=1))
            x7 = self.encoder7(torch.cat((x3, x6), dim=1))
            x8 = self.encoder8(torch.cat((x2, x7), dim=1))
            x9 = self.conv9(torch.cat((x1, x8), dim=1))
            x_final = self.convfinal(x9)
            return x_final
    
    model = unet()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    args.output_weight.mkdir(parents=True, exist_ok=True)

    for epoch in range(2):
        for batch_idx, (batch_images, batch_masks) in enumerate(dataloader):
            batch_images = batch_images.to(device)
            batch_masks = batch_masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_images)
            loss = criterion(outputs, batch_masks)
            loss.backward()
            optimizer.step()
            
            if epoch == 0 and batch_idx == 0:
                torch.save(model.state_dict(), args.output_weight / "output_weight_b_b1.pt")
            
            if epoch == 0 and batch_idx == 1:
                torch.save(model.state_dict(), args.output_weight / "output_weight_b_b2.pt")
        if epoch == 0:
            torch.save(model.state_dict(), args.output_weight / "output_weight_b_e1.pt")
        if epoch == 1:
            torch.save(model.state_dict(), args.output_weight / "output_weight_b_e2.pt")

if __name__ == "__main__":
    main()