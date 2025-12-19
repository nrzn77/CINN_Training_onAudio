import numpy as np
import os
from tqdm import tqdm

MEL_DIR = "/media/areeb/New Volume1/Nirjon_thesis/mels"
STATS_DIR = "dataset/stats"
os.makedirs(STATS_DIR, exist_ok=True)

sum_path = f"{STATS_DIR}/sum.npy"
sumsq_path = f"{STATS_DIR}/sumsq.npy"
count_path = f"{STATS_DIR}/count.npy"

# Resume if exists
if os.path.exists(sum_path):
    total_sum = np.load(sum_path)
    total_sumsq = np.load(sumsq_path)
    total_count = int(np.load(count_path))
else:
    total_sum = 0.0
    total_sumsq = 0.0
    total_count = 0

mel_files = sorted(os.listdir(MEL_DIR))

for mel_file in tqdm(mel_files):
    mel = np.load(os.path.join(MEL_DIR, mel_file)) # shape (80, T)

    total_sum += mel.sum()
    total_sumsq += (mel ** 2).sum()
    total_count += mel.size

    # checkpoint every file
    np.save(sum_path, total_sum)
    np.save(sumsq_path, total_sumsq)
    np.save(count_path, total_count)

mean = total_sum / total_count
std = np.sqrt(total_sumsq / total_count - mean ** 2)

np.save(f"{STATS_DIR}/mean.npy", mean)
np.save(f"{STATS_DIR}/std.npy", std)

print("✅ Mean:", mean)
print("✅ Std:", std)