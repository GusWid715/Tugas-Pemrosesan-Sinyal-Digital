import argparse
import os
import tempfile
import time

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import pandas as pd

from src.augmentation import build_augmented_manifest, save_augmented_manifest
from src.config import PROCESSED_DIR
from src.evaluation import (
    evaluate_holdout,
    generate_all_evaluation_plots,
    load_test_features,
    save_evaluation_tables,
)
from src.features import (
    extract_test_features,
    extract_train_features,
    save_feature_datasets,
)
from src.model import (
    extract_cv_summary,
    load_train_features,
    run_grid_search,
    save_model_artifacts,
)
from src.preprocessing import save_split_metadata, scan_dataset, split_dataset


# Parse argumen CLI untuk opsi penggunaan cache fitur
def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline Klasifikasi Fungsionalitas Gamelan Bali")
    parser.add_argument(
        "--use-cached-features",
        action="store_true",
        default=False,
        help="Gunakan train_features.csv dan test_features.csv yang sudah ada jika tersedia.",
    )
    return parser.parse_args()


# Jalankan seluruh tahapan pipeline penelitian secara end-to-end
def main():
    args = parse_args()
    total_start = time.perf_counter()
    print("============================================================")
    print("PIPELINE KLASIFIKASI FUNGSIONALITAS GAMELAN BALI (END-TO-END)")
    print("============================================================")

    # Tahap A: Akuisisi metadata dan Stratified Train-Test Split 80:20
    t_a = time.perf_counter()
    df_meta = scan_dataset()
    df_train, df_test = split_dataset(df_meta)
    train_meta_path, test_meta_path = save_split_metadata(df_train, df_test)
    dur_a = time.perf_counter() - t_a
    print(f"[Tahap A] Akuisisi & Split selesai ({dur_a:.2f} dtk) -> Latih={len(df_train)}, Uji={len(df_test)}")

    # Tahap B: Pembuatan dan penyimpanan manifest augmentasi 320 sampel latih
    t_b = time.perf_counter()
    df_aug_meta = build_augmented_manifest(df_train)
    aug_meta_path = save_augmented_manifest(df_aug_meta)
    dur_b = time.perf_counter() - t_b
    print(f"[Tahap B] Manifest Augmentasi selesai ({dur_b:.2f} dtk) -> Total={len(df_aug_meta)} sampel")

    # Tahap C: Ekstraksi 27 fitur jalur paralel atau pemuatan cache fitur
    t_c = time.perf_counter()
    train_feat_csv = PROCESSED_DIR / "train_features.csv"
    test_feat_csv = PROCESSED_DIR / "test_features.csv"
    if args.use_cached_features and train_feat_csv.is_file() and test_feat_csv.is_file():
        df_train_feat = pd.read_csv(train_feat_csv)
        df_test_feat = pd.read_csv(test_feat_csv)
        feat_mode = "cache CSV"
    else:
        df_train_feat = extract_train_features(df_train)
        df_test_feat = extract_test_features(df_test)
        train_feat_csv, test_feat_csv = save_feature_datasets(df_train_feat, df_test_feat)
        feat_mode = "ekstraksi penuh dari audio mentah"
    dur_c = time.perf_counter() - t_c
    print(f"[Tahap C] Ekstraksi Fitur selesai ({dur_c:.2f} dtk, mode: {feat_mode}) -> Train={df_train_feat.shape}, Test={df_test_feat.shape}")

    # Tahap D: Pemodelan Pipeline (RobustScaler + RandomForest) & GridSearchCV 10-Fold GroupKFold
    t_d = time.perf_counter()
    X_train, y_train, groups, _ = load_train_features()
    grid_search = run_grid_search(X_train, y_train, groups)
    cv_summary_df = extract_cv_summary(grid_search)
    model_path, cv_csv_path = save_model_artifacts(grid_search, cv_summary_df)
    dur_d = time.perf_counter() - t_d
    best_cv_row = cv_summary_df.iloc[0]
    print(f"[Tahap D] Pemodelan & Tuning selesai ({dur_d:.2f} dtk) -> Best CV F1-Macro={best_cv_row['mean_test_f1_macro']:.4f}")

    # Tahap E: Evaluasi Hold-Out Test satu kali pada 20 data uji murni dan 6 visualisasi
    t_e = time.perf_counter()
    X_test, y_test, df_test_loaded = load_test_features()
    metrics_dict, df_predictions, report_str = evaluate_holdout(
        grid_search.best_estimator_,
        X_test,
        y_test,
        df_test_loaded,
        cv_results_path=cv_csv_path,
    )
    metrics_path, preds_path, report_path = save_evaluation_tables(metrics_dict, df_predictions, report_str)
    plot_paths = generate_all_evaluation_plots(
        grid_search.best_estimator_,
        metrics_dict,
        df_predictions,
        cv_summary_df,
    )
    dur_e = time.perf_counter() - t_e
    total_dur = time.perf_counter() - total_start
    print(f"[Tahap E] Evaluasi & Visualisasi selesai ({dur_e:.2f} dtk) -> 6 grafik evaluasi tersimpan")

    # Cetak ringkasan akhir performa dan lokasi seluruh artefak utama
    print()
    print("============================================================")
    print("RINGKASAN HASIL AKHIR PIPELINE")
    print("============================================================")
    print(f"Total Durasi Eksekusi : {total_dur:.2f} detik")
    print(f"Parameter Terbaik     : {grid_search.best_params_}")
    print(f"CV F1-Macro (10-Fold) : {best_cv_row['mean_test_f1_macro']:.4f} +/- {best_cv_row['std_test_f1_macro']:.4f}")
    print(f"Hold-Out Accuracy     : {metrics_dict['holdout']['accuracy']:.4f}")
    print(f"Hold-Out F1-Macro     : {metrics_dict['holdout']['f1_macro']:.4f}")
    print()
    print("Lokasi Artefak Utama:")
    print(f"  - Metadata Split    : {train_meta_path}, {test_meta_path}")
    print(f"  - Manifest Latih    : {aug_meta_path}")
    print(f"  - Matriks Fitur     : {train_feat_csv}, {test_feat_csv}")
    print(f"  - Model Pipeline    : {model_path}")
    print(f"  - Tabel Grid CV     : {cv_csv_path}")
    print(f"  - Metrik Evaluasi   : {metrics_path}")
    print(f"  - Prediksi Uji      : {preds_path}")
    print(f"  - Laporan Klasifik. : {report_path}")
    print(f"  - Grafik Evaluasi   : {plot_paths[0].parent} ({len(plot_paths)} berkas .png)")
    print("============================================================")


if __name__ == "__main__":
    main()
