from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from src.config import (
    GAUSSIAN_NOISE_MEAN,
    NOISE_AMP,
    PROCESSED_DIR,
    RANDOM_STATE,
    STRETCH_RATES,
)


# Tambahkan derau Gaussian ke sinyal tanpa melakukan Peak Normalization ulang
def add_gaussian_noise(y, noise_amp=NOISE_AMP, mean=GAUSSIAN_NOISE_MEAN, rng=None):
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)
    y_f32 = np.asarray(y, dtype=np.float32)
    n = rng.normal(loc=mean, scale=1.0, size=len(y_f32)).astype(np.float32)
    return (y_f32 + np.float32(noise_amp) * n).astype(np.float32)


# Ubah tempo sinyal dengan Phase Vocoder pada panjang aktual tanpa potong/padding
def stretch_time(y, rate):
    y_f32 = np.asarray(y, dtype=np.float32)
    y_stretched = librosa.effects.time_stretch(y_f32, rate=float(rate))
    return np.asarray(y_stretched, dtype=np.float32)


# Hasilkan tepat 4 variasi sinyal (asli, noise, stretch 0.8x, stretch 1.2x) secara deterministik
def augment_single_audio(y, file_id, label, sample_index=0, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed + int(sample_index))
    y_orig = np.asarray(y, dtype=np.float32).copy()
    label_int = int(label)
    variations = [
        {
            "sample_id": f"{file_id}__original",
            "file_id": file_id,
            "label": label_int,
            "aug_type": "original",
            "signal": y_orig,
        },
        {
            "sample_id": f"{file_id}__noise",
            "file_id": file_id,
            "label": label_int,
            "aug_type": "noise",
            "signal": add_gaussian_noise(y_orig, rng=rng),
        },
    ]
    for rate in STRETCH_RATES:
        aug_type = f"stretch_{rate}"
        variations.append({
            "sample_id": f"{file_id}__{aug_type}",
            "file_id": file_id,
            "label": label_int,
            "aug_type": aug_type,
            "signal": stretch_time(y_orig, rate=rate),
        })
    return variations


# Bentuk DataFrame manifest 320 sampel latih tanpa memuat array audio ke memori
def build_augmented_manifest(df_train):
    aug_types = ["original", "noise"] + [f"stretch_{rate}" for rate in STRETCH_RATES]
    records = []
    for _, row in df_train.iterrows():
        file_id = row["file_id"]
        for aug_type in aug_types:
            records.append({
                "sample_id": f"{file_id}__{aug_type}",
                "file_id": file_id,
                "file_name": row["file_name"],
                "file_path": row["file_path"],
                "class_label": row["class_label"],
                "label": int(row["label"]),
                "subtipe": row["subtipe"],
                "aug_type": aug_type,
            })
    return pd.DataFrame(records)


# Simpan manifest augmentasi data latih ke processed_dir tanpa indeks CSV
def save_augmented_manifest(df_aug_meta, processed_dir=PROCESSED_DIR):
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train_augmented_metadata.csv"
    df_aug_meta.to_csv(out_path, index=False)
    return out_path
