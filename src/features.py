from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from src.augmentation import augment_single_audio
from src.config import (
    FRAME_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    N_MFCC,
    PRE_EMPHASIS_COEF,
    PROCESSED_DIR,
    SR_TARGET,
    WINDOW_TYPE,
)
from src.preprocessing import load_and_normalize_audio


# Kembalikan daftar 27 nama fitur secara terurut (13 mean MFCC, 13 std MFCC, 1 mean RMS)
def get_feature_names():
    mean_names = [f"mfcc_mean_{i}" for i in range(1, N_MFCC + 1)]
    std_names = [f"mfcc_std_{i}" for i in range(1, N_MFCC + 1)]
    return mean_names + std_names + ["rms_mean"]


# Terapkan filter pre-emphasis FIR orde 1 melalui konvolusi 1D
def apply_pre_emphasis(y, coef=PRE_EMPHASIS_COEF):
    kernel = np.array([1.0, -float(coef)], dtype=np.float32)
    y_pre = np.convolve(np.asarray(y, dtype=np.float32), kernel, mode="same")
    return y_pre.astype(np.float32)


# Ekstrak 26 fitur MFCC (13 mean + 13 std sepanjang waktu) dari sinyal hasil pre-emphasis
def extract_mfcc_features(
    y_pre,
    sr=SR_TARGET,
    n_mfcc=N_MFCC,
    n_fft=N_FFT,
    frame_length=FRAME_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    window=WINDOW_TYPE,
):
    mfcc = librosa.feature.mfcc(
        y=y_pre,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        win_length=frame_length,
        hop_length=hop_length,
        n_mels=n_mels,
        window=window,
    )
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1, ddof=0)
    return np.concatenate([mfcc_mean, mfcc_std]).astype(np.float64)


# Ekstrak 1 fitur rata-rata energi RMS langsung dari sinyal murni tanpa pre-emphasis
def extract_rms_feature(y_raw, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH):
    rms = librosa.feature.rms(y=y_raw, frame_length=frame_length, hop_length=hop_length)
    return float(np.mean(rms))


# Gabungkan hasil ekstraksi jalur paralel (26 MFCC + 1 RMS) menjadi vektor 27 dimensi
def extract_features_single(y):
    y_pre = apply_pre_emphasis(y)
    mfcc_vec = extract_mfcc_features(y_pre)
    rms_val = extract_rms_feature(y)
    return np.concatenate([mfcc_vec, np.array([rms_val], dtype=np.float64)]).astype(np.float64)


# Ekstrak 27 fitur untuk 320 sampel latih (4 variasi x 80 berkas) secara streaming
def extract_train_features(df_train):
    feature_names = get_feature_names()
    rows = []
    for idx, row in df_train.reset_index(drop=True).iterrows():
        y_norm = load_and_normalize_audio(row["file_path"])
        variants = augment_single_audio(y_norm, row["file_id"], row["label"], sample_index=idx)
        for var in variants:
            feat_vec = extract_features_single(var["signal"])
            record = {
                "sample_id": var["sample_id"],
                "file_id": var["file_id"],
                "file_name": row["file_name"],
                "class_label": row["class_label"],
                "label": int(var["label"]),
                "subtipe": row["subtipe"],
                "aug_type": var["aug_type"],
            }
            for fname, fval in zip(feature_names, feat_vec):
                record[fname] = float(fval)
            rows.append(record)
    return pd.DataFrame(rows)


# Ekstrak 27 fitur untuk 20 berkas uji murni tanpa augmentasi
def extract_test_features(df_test):
    feature_names = get_feature_names()
    rows = []
    for _, row in df_test.reset_index(drop=True).iterrows():
        y_norm = load_and_normalize_audio(row["file_path"])
        feat_vec = extract_features_single(y_norm)
        file_id = row["file_id"]
        record = {
            "sample_id": f"{file_id}__original",
            "file_id": file_id,
            "file_name": row["file_name"],
            "class_label": row["class_label"],
            "label": int(row["label"]),
            "subtipe": row["subtipe"],
            "aug_type": "original",
        }
        for fname, fval in zip(feature_names, feat_vec):
            record[fname] = float(fval)
        rows.append(record)
    return pd.DataFrame(rows)


# Simpan matriks fitur latih dan uji ke processed_dir tanpa indeks CSV
def save_feature_datasets(df_train_feat, df_test_feat, processed_dir=PROCESSED_DIR):
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_features.csv"
    test_path = out_dir / "test_features.csv"
    df_train_feat.to_csv(train_path, index=False)
    df_test_feat.to_csv(test_path, index=False)
    return train_path, test_path
