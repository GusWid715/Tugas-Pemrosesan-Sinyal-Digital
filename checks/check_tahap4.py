import datetime
import os
import sys
import tempfile
import time
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp yang dapat ditulisi sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import PROCESSED_DIR, RESULTS_DIR, STRETCH_RATES
from src.features import (
    apply_pre_emphasis,
    extract_features_single,
    extract_rms_feature,
    extract_test_features,
    extract_train_features,
    get_feature_names,
    save_feature_datasets,
)
from src.preprocessing import load_and_normalize_audio

# Kumpulkan baris log untuk terminal dan penyimpanan bukti luaran
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


def main():
    # Catat tanggal dan waktu eksekusi validasi Tahap 4
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 4: EKSTRAKSI 27 FITUR JALUR PARALEL")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # Muat metadata hasil Tahap 2 dan manifest hasil Tahap 3
    df_train = None
    df_test = None
    df_aug_meta = None
    try:
        df_train = pd.read_csv(PROCESSED_DIR / "train_metadata.csv")
        df_test = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")
        df_aug_meta = pd.read_csv(PROCESSED_DIR / "train_augmented_metadata.csv")
        assert len(df_train) == 80, f"train_metadata={len(df_train)}"
        assert len(df_test) == 20, f"test_metadata={len(df_test)}"
        assert len(df_aug_meta) == 320, f"train_augmented_metadata={len(df_aug_meta)}"
    except Exception as err:
        record_fail(f"Gagal memuat metadata Tahap 2/3: {err}")

    # 1. Uji unit isolasi jalur paralel pada berkas latih pertama
    log("--- 1. Uji Unit Isolasi Jalur Paralel & Reprodusibilitas ---")
    feature_names = get_feature_names()
    try:
        assert df_train is not None, "df_train tidak tersedia"
        assert len(feature_names) == 27, f"Jumlah nama fitur={len(feature_names)}, seharusnya 27"
        assert feature_names[0] == "mfcc_mean_1" and feature_names[12] == "mfcc_mean_13", "Urutan mfcc_mean salah"
        assert feature_names[13] == "mfcc_std_1" and feature_names[25] == "mfcc_std_13", "Urutan mfcc_std salah"
        assert feature_names[26] == "rms_mean", "Fitur terakhir bukan rms_mean"

        first_row = df_train.iloc[0]
        y_sample = load_and_normalize_audio(first_row["file_path"])
        y_pre = apply_pre_emphasis(y_sample)
        assert len(y_pre) == len(y_sample), f"Panjang pre-emphasis berubah: {len(y_pre)} != {len(y_sample)}"
        assert y_pre.dtype == np.float32, f"Tipe y_pre={y_pre.dtype}, seharusnya float32"

        # Validasi eksplisit bahwa fitur RMS terisolasi dari pre-emphasis
        feat_1 = extract_features_single(y_sample)
        feat_2 = extract_features_single(y_sample)
        rms_raw = extract_rms_feature(y_sample)
        rms_pre = extract_rms_feature(y_pre)
        assert feat_1.shape == (27,), f"Bentuk vektor fitur={feat_1.shape}"
        assert feat_1.dtype == np.float64, f"Tipe vektor fitur={feat_1.dtype}"
        assert np.isclose(feat_1[-1], rms_raw), "rms_mean tidak cocok dengan extract_rms_feature(y)"
        assert not np.isclose(feat_1[-1], rms_pre), "rms_mean tercemar pre-emphasis!"
        assert np.allclose(feat_1, feat_2, atol=0.0, rtol=0.0), "Ekstraksi fitur tidak deterministik"

        log(f"[OK] Jumlah nama fitur : {len(feature_names)} ({feature_names[0]}..{feature_names[-1]})")
        log(f"[OK] Pre-emphasis FIR  : len={len(y_pre)}, dtype={y_pre.dtype}")
        log(f"[OK] Isolasi jalur RMS : rms_raw={rms_raw:.6f} == feat[-1]={feat_1[-1]:.6f} != rms_pre={rms_pre:.6f}")
        log(f"[OK] Reprodusibilitas  : 27/27 fitur identik 100% pada {first_row['file_id']}")
    except Exception as err:
        record_fail(f"Uji unit isolasi jalur paralel gagal: {err}")
    log()

    # 2. Ekstraksi penuh data latih (320 sampel) & uji (20 sampel) serta penyimpanan CSV
    log("--- 2. Ekstraksi Fitur Penuh & Validasi Integritas Dataset ---")
    df_train_feat = None
    df_test_feat = None
    try:
        assert df_train is not None and df_test is not None and df_aug_meta is not None, "Metadata tidak tersedia"
        t0 = time.perf_counter()
        df_train_feat = extract_train_features(df_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        df_test_feat = extract_test_features(df_test)
        test_sec = time.perf_counter() - t1

        # Validasi dimensi dan daftar kolom
        expected_meta_cols = ["sample_id", "file_id", "file_name", "class_label", "label", "subtipe", "aug_type"]
        expected_all_cols = expected_meta_cols + feature_names
        assert df_train_feat.shape == (320, 34), f"Shape train_feat={df_train_feat.shape}, seharusnya (320, 34)"
        assert df_test_feat.shape == (20, 34), f"Shape test_feat={df_test_feat.shape}, seharusnya (20, 34)"
        assert list(df_train_feat.columns) == expected_all_cols, "Kolom train_feat tidak sesuai"
        assert list(df_test_feat.columns) == expected_all_cols, "Kolom test_feat tidak sesuai"

        # Validasi integritas numerik (0 NaN, 0 Inf, 0 fitur varians nol)
        train_vals = df_train_feat[feature_names].to_numpy(dtype=np.float64)
        test_vals = df_test_feat[feature_names].to_numpy(dtype=np.float64)
        assert not np.isnan(train_vals).any(), "train_features mengandung NaN"
        assert not np.isinf(train_vals).any(), "train_features mengandung Inf"
        assert not np.isnan(test_vals).any(), "test_features mengandung NaN"
        assert not np.isinf(test_vals).any(), "test_features mengandung Inf"
        train_zero_var = [c for c in feature_names if float(df_train_feat[c].std(ddof=0)) == 0.0]
        test_zero_var = [c for c in feature_names if float(df_test_feat[c].std(ddof=0)) == 0.0]
        assert len(train_zero_var) == 0, f"Fitur varians nol di latih: {train_zero_var}"
        assert len(test_zero_var) == 0, f"Fitur varians nol di uji: {test_zero_var}"

        # Validasi keselarasan manifest dan anti data leakage
        assert df_train_feat["sample_id"].tolist() == df_aug_meta["sample_id"].tolist(), "Urutan sample_id tidak cocok dengan manifest"
        assert df_train_feat["file_id"].tolist() == df_aug_meta["file_id"].tolist(), "Urutan file_id tidak cocok dengan manifest"
        overlap_ids = set(df_train_feat["file_id"]).intersection(set(df_test_feat["file_id"]))
        assert len(overlap_ids) == 0, f"Kebocoran file_id latih vs uji: {overlap_ids}"

        # Simpan ke CSV dan verifikasi baca ulang
        train_feat_path, test_feat_path = save_feature_datasets(df_train_feat, df_test_feat, processed_dir=PROCESSED_DIR)
        assert train_feat_path.is_file() and test_feat_path.is_file(), "CSV fitur gagal disimpan"
        df_tr_check = pd.read_csv(train_feat_path)
        df_te_check = pd.read_csv(test_feat_path)
        assert df_tr_check.shape == (320, 34), f"Shape baca ulang train_features.csv={df_tr_check.shape}"
        assert df_te_check.shape == (20, 34), f"Shape baca ulang test_features.csv={df_te_check.shape}"

        log(f"[OK] Waktu ekstraksi latih : {train_sec:.2f} detik (320 sampel, {train_sec / 320:.4f} dtk/sampel)")
        log(f"[OK] Waktu ekstraksi uji   : {test_sec:.2f} detik (20 sampel, {test_sec / 20:.4f} dtk/sampel)")
        log(f"[OK] Dimensi DataFrame     : train={df_train_feat.shape}, test={df_test_feat.shape}")
        log("[OK] Integritas numerik    : 0 NaN, 0 Inf, 0 fitur varians nol (latih & uji)")
        log(f"[OK] Selaras manifest      : 320/320 sample_id & file_id cocok 100%, irisan latih-uji={len(overlap_ids)}")
        log(f"[OK] CSV tersimpan & valid : {train_feat_path.name} {df_tr_check.shape}, {test_feat_path.name} {df_te_check.shape}")
    except Exception as err:
        record_fail(f"Ekstraksi fitur penuh gagal: {err}")
    log()

    # 3. Laporan audit statistik skala fitur dan dampak augmentasi pada rms_mean
    log("--- 3. Audit Statistik Skala Fitur & Dampak Augmentasi (Data Latih) ---")
    try:
        assert df_train_feat is not None, "df_train_feat tidak tersedia"
        audit_cols = ["mfcc_mean_1", "mfcc_mean_2", "mfcc_std_1", "rms_mean"]
        scale_rows = []
        for col in audit_cols:
            s = df_train_feat[col]
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            scale_rows.append({
                "fitur": col,
                "min": round(float(s.min()), 4),
                "median": round(float(s.median()), 4),
                "max": round(float(s.max()), 4),
                "iqr": round(q3 - q1, 4),
            })
        df_scale_audit = pd.DataFrame(scale_rows)
        log("Rentang Skala Fitur Utama (Data Latih, n=320):")
        log(df_scale_audit.to_string(index=False))
        log()

        # Bandingkan mean dan std rms_mean per aug_type
        aug_order = ["original", "noise"] + [f"stretch_{r}" for r in STRETCH_RATES]
        rms_aug_table = (
            df_train_feat.groupby("aug_type")["rms_mean"]
            .agg(["count", "mean", "std", "min", "max"])
            .reindex(aug_order)
            .round(6)
        )
        log("Perbandingan rms_mean per Tipe Augmentasi (Data Latih):")
        log(rms_aug_table.to_string())
    except Exception as err:
        record_fail(f"Audit statistik fitur gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 4
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 4: PASS")
    else:
        log("STATUS TAHAP 4: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap4_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap4_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
