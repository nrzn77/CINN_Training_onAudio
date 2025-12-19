import numpy as np
import os
from tqdm import tqdm

MEL_IN = "/media/areeb/New Volume1/Nirjon_thesis/mels"
MEL_OUT = "dataset/mels_norm"
STATS_DIR = "dataset/stats"

os.makedirs(MEL_OUT, exist_ok=True)

mean = np.load(f"{STATS_DIR}/mean.npy")
std = np.load(f"{STATS_DIR}/std.npy")

for mel_file in tqdm(os.listdir(MEL_IN)):
    out_path = os.path.join(MEL_OUT, mel_file)
    if os.path.exists(out_path):
        continue # checkpoint

    mel = np.load(os.path.join(MEL_IN, mel_file))
    mel_norm = (mel - mean) / std

    np.save(out_path, mel_norm)