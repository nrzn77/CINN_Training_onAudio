import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import FrEIA.framework as Ff
import FrEIA.modules as Fm

# =============================
# CONFIG
# =============================
MEL_BINS = 80
BATCH_SIZE = 256
EPOCHS = 10
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "dataset/mels_norm"
CKPT_PATH = "cinn_checkpoint.pt"

# =============================
# Dataset
# =============================
class MelFrameDataset(Dataset):
    def __init__(self, mel_dir):
        self.files = sorted(glob.glob(os.path.join(mel_dir, "*.npy")))
        self.file_lengths = []
        self.cum_lengths = []

        total = 0
        for f in self.files:
            T = np.load(f, mmap_mode='r').shape[1]
            self.file_lengths.append(T)
            total += T
            self.cum_lengths.append(total)

        self.current_file = None
        self.current_mel = None
        self.current_file_idx = -1

    def __len__(self):
        return self.cum_lengths[-1]

    def _load_file(self, file_idx):
        if file_idx != self.current_file_idx:
            self.current_mel = np.load(self.files[file_idx])
            self.current_file_idx = file_idx

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cum_lengths, idx,side="right")
        file_idx=min(file_idx,len(self.files)-1)
        frame_idx = idx if file_idx == 0 else idx - self.cum_lengths[file_idx - 1]

        self._load_file(file_idx)
        mel = self.current_mel[:, frame_idx]

        return torch.from_numpy(mel).float()

# =============================
# cINN model
# =============================
def subnet_fc(d_in, d_out):
    return nn.Sequential(
        nn.Linear(d_in, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, d_out)
    )

nodes = [Ff.InputNode(MEL_BINS, name='input')]

for i in range(6):
    nodes.append(
        Ff.Node(
            nodes[-1],
            Fm.AllInOneBlock,
            {'subnet_constructor': subnet_fc},
            name=f'block_{i}'
        )
    )

nodes.append(Ff.OutputNode(nodes[-1], name='output'))

cinn = Ff.ReversibleGraphNet(nodes).to(DEVICE)

# =============================
# Optimizer
# =============================
optimizer = torch.optim.Adam(cinn.parameters(), lr=LR)

start_epoch = 0

# =============================
# Load checkpoint if exists
# =============================
if os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cinn.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optim'])
    start_epoch = ckpt['epoch'] + 1
    print(f"Resumed from epoch {start_epoch}")

# =============================
# DataLoader
# =============================
dataset = MelFrameDataset(DATA_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

# =============================
# Training loop
# =============================
cinn.train()

for epoch in range(start_epoch, EPOCHS):
    total_loss = 0.0

    for x in tqdm(loader, desc=f"Epoch {epoch}"):
        x = x.to(DEVICE)

        z, log_jac = cinn(x)
        loss = 0.5 * torch.sum(z**2, dim=1) - log_jac
        loss = loss.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    
    

    print(f"Epoch {epoch} | Loss: {total_loss / len(loader):.4f}")

    # -------- CHECKPOINT --------
    torch.save({
        'epoch': epoch,
        'model': cinn.state_dict(),
        'optim': optimizer.state_dict()
    }, CKPT_PATH)

    print("Checkpoint saved.")