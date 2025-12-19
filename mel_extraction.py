import os
import librosa
import numpy as np
from tqdm import tqdm

# -----------------------------
# Configuration
# -----------------------------
FLAC_LIST_PATH = "flac_files.txt"
MEL_OUTPUT_DIR = "mels"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_FILE = os.path.join(CHECKPOINT_DIR, "processed.txt")

TARGET_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80

# -----------------------------
# Setup directories
# -----------------------------
os.makedirs(MEL_OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# -----------------------------
# Load checkpoint (already processed files)
# -----------------------------
if os.path.exists(CHECKPOINT_FILE):
    with open(CHECKPOINT_FILE, "r") as f:
        processed = set(line.strip() for line in f)
else:
    processed = set()

# -----------------------------
# Load flac file list
# -----------------------------
with open(FLAC_LIST_PATH, "r") as f:
    flac_files = [line.strip() for line in f if line.strip()]

print(f"Total files in list: {len(flac_files)}")
print(f"Already processed: {len(processed)}")
print(f"Remaining: {len(flac_files) - len(processed)}")

# -----------------------------
# Main processing loop
# -----------------------------
for flac_path in tqdm(flac_files, desc="Extracting mels"):
    if flac_path in processed:
        continue

    try:
        # Load audio
        waveform, sr = librosa.load(flac_path, sr=TARGET_SR)

        # Normalize (safe)
        if np.max(np.abs(waveform)) > 0:
            waveform = waveform / np.max(np.abs(waveform))

        # Compute mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=TARGET_SR,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            power=2.0
        )

        # Convert to log-mel (dB)
        mel_db = librosa.power_to_db(mel, ref=1.0)

        # Build output filename
        base = os.path.splitext(os.path.basename(flac_path))[0]
        out_path = os.path.join(MEL_OUTPUT_DIR, base + ".npy")

        # Save mel
        np.save(out_path, mel_db.astype(np.float32))

        # Update checkpoint
        with open(CHECKPOINT_FILE, "a") as f:
            f.write(flac_path + "\n")

    except Exception as e:
        print(f"\n❌ Error processing {flac_path}")
        print(e)
        continue

print("✅ Mel extraction complete.")