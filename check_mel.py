import numpy as np

# mel=np.load("/media/areeb/New Volume1/Nirjon_thesis/mels/19-198-0000.npy")
# print(mel.shape)
# print(mel.min(),mel.max())

mel=np.load("/media/areeb/New Volume1/Nirjon_thesis/dataset/mels_norm/19-198-0001.npy")
print(mel.mean(),mel.std(),mel.min(),mel.max())

import torch
print(" CUDA available",
torch.cuda.is_available())

if torch.cuda.is_available():
    print(":",torch.cuda.current_device())