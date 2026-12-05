import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSES,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    SR_TARGET,
    TARGET_LENGTH,
    TEST_SIZE,
)

# Pemetaan label kelas secara eksplisit dari daftar CLASSES
LABEL_MAP = {class_name: idx for idx, class_name in enumerate(CLASSES)}


# Pindai seluruh berkas .wav di raw_dir secara terurut dan ambil metadata via soundfile.info
def scan_dataset(raw_dir=RAW_DIR):
    raw_path = Path(raw_dir)
    records = []
    for class_label in CLASSES:
        class_dir = raw_path / class_label
        for file_path in sorted(class_dir.glob("*.wav")):
            info = sf.info(str(file_path))
            file_id = file_path.stem
            records.append({
                "file_id": file_id,
                "file_name": file_path.name,
                "file_path": str(file_path),
                "class_label": class_label,
                "label": int(LABEL_MAP[class_label]),
                "subtipe": file_id.split("_")[0],
                "orig_sr": int(info.samplerate),
                "duration_sec": round(float(info.duration), 4),
            })
    return pd.DataFrame(records)


# Terapkan Peak Normalization ke rentang [-1.0, 1.0] dengan proteksi pembagian nol
def normalize_peak(y):
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.size == 0:
        return y_arr.copy()
    peak = float(np.max(np.abs(y_arr)))
    if peak == 0.0:
        return y_arr.copy()
    y_norm = y_arr / np.float32(peak)
    return np.clip(y_norm, -1.0, 1.0).astype(np.float32)


# Baca audio via soundfile, konversi mono, resampling resample_poly, seragamkan panjang, lalu peak normalize
def load_and_normalize_audio(file_path, target_sr=SR_TARGET, target_length=TARGET_LENGTH):
    y, orig_sr = sf.read(str(file_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if orig_sr != target_sr:
        g = math.gcd(target_sr, orig_sr)
        y = resample_poly(y, target_sr // g, orig_sr // g).astype(np.float32)
    if len(y) >= target_length:
        y_fixed = y[:target_length]
    else:
        y_fixed = np.pad(y, (0, target_length - len(y)), mode="constant").astype(np.float32)
    return normalize_peak(y_fixed)


# Lakukan Stratified Train-Test Split 80:20 berbasis kolom label dengan reset indeks
def split_dataset(df_meta, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    df_train, df_test = train_test_split(
        df_meta,
        test_size=test_size,
        stratify=df_meta["label"],
        random_state=random_state,
    )
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)


# Simpan metadata data latih dan uji ke processed_dir tanpa kolom indeks
def save_split_metadata(df_train, df_test, processed_dir=PROCESSED_DIR):
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_metadata.csv"
    test_path = out_dir / "test_metadata.csv"
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    return train_path, test_path
