import datetime
import os
import sys
import tempfile
import time
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor transitif librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import CV_FOLDS, MODELS_DIR, RESULTS_DIR, RF_MAX_FEATURES
from src.features import get_feature_names
from src.model import (
    extract_cv_summary,
    load_train_features,
    run_grid_search,
    save_model_artifacts,
)

# Kumpulkan baris log untuk terminal dan penyimpanan bukti luaran
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


def main():
    # Catat tanggal, waktu eksekusi, dan versi Python aktif
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 5: PIPELINE, GROUPKFOLD CV, & GRIDSEARCH")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # 1. Muat data latih menggunakan load_train_features() tanpa menyentuh data uji
    log("--- 1. Verifikasi Pemuatan Fitur Latih (Isolasi Data Uji) ---")
    X_train = None
    y_train = None
    groups = None
    try:
        X_train, y_train, groups, _ = load_train_features()
        assert X_train.shape == (320, 27), f"Bentuk X_train={X_train.shape}, seharusnya (320, 27)"
        assert len(y_train) == 320, f"Panjang y_train={len(y_train)}, seharusnya 320"
        assert len(np.unique(groups)) == 80, f"Jumlah grup unik={len(np.unique(groups))}, seharusnya 80"
        log(f"[OK] Dimensi latih  : X_train={X_train.shape}, y_train={len(y_train)}, grup unik={len(np.unique(groups))}")
        log("[OK] Isolasi uji    : test_features.csv tidak dibuka/digunakan pada Tahap 5")
    except Exception as err:
        record_fail(f"Gagal memuat data latih: {err}")
    log()

    # 2. Audit integritas GroupKFold 10 lipatan sebelum pelatihan
    log(f"--- 2. Audit Integritas GroupKFold (n_splits={CV_FOLDS}) ---")
    try:
        assert X_train is not None and y_train is not None and groups is not None, "Data latih tidak tersedia"
        gkf = GroupKFold(n_splits=CV_FOLDS)
        fold_rows = []
        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups=groups), start=1):
            tr_groups = set(groups[tr_idx])
            va_groups = set(groups[va_idx])
            overlap = tr_groups.intersection(va_groups)
            assert len(overlap) == 0, f"Fold {fold_idx}: kebocoran grup {overlap}"
            assert len(va_groups) == 8, f"Fold {fold_idx}: berkas unik val={len(va_groups)}, seharusnya 8"
            assert len(va_idx) == 32, f"Fold {fold_idx}: sampel val={len(va_idx)}, seharusnya 32"
            assert len(tr_groups) == 72, f"Fold {fold_idx}: berkas unik latih={len(tr_groups)}, seharusnya 72"
            assert len(tr_idx) == 288, f"Fold {fold_idx}: sampel latih={len(tr_idx)}, seharusnya 288"

            # Hitung distribusi kelas Hiburan (0) vs Upacara (1) pada lipatan validasi
            va_y = y_train[va_idx]
            va_g = groups[va_idx]
            hib_samples = int((va_y == 0).sum())
            upa_samples = int((va_y == 1).sum())
            hib_files = len(set(va_g[va_y == 0]))
            upa_files = len(set(va_g[va_y == 1]))
            fold_rows.append({
                "fold": f"Fold {fold_idx:02d}",
                "hib_files": hib_files,
                "upa_files": upa_files,
                "hib_samples": hib_samples,
                "upa_samples": upa_samples,
                "total_val": len(va_idx),
            })

        df_folds = pd.DataFrame(fold_rows)
        log("[OK] Integritas 10 fold : 0 irisan file_id, tiap fold latih=72 file (288), val=8 file (32)")
        log()
        log("Distribusi Kelas pada Setiap Lipatan Validasi (GroupKFold):")
        log(df_folds.to_string(index=False))
    except Exception as err:
        record_fail(f"Audit GroupKFold gagal: {err}")
    log()

    # 3. Jalankan GridSearchCV dan validasi Pipeline terbaik
    log("--- 3. Eksekusi GridSearchCV & Validasi Pipeline Terbaik ---")
    grid_search = None
    cv_summary_df = None
    try:
        assert X_train is not None and y_train is not None and groups is not None, "Data latih tidak tersedia"
        t0 = time.perf_counter()
        grid_search = run_grid_search(X_train, y_train, groups)
        gs_elapsed = time.perf_counter() - t0
        cv_summary_df = extract_cv_summary(grid_search)

        assert len(cv_summary_df) == 12, f"Jumlah kombinasi={len(cv_summary_df)}, seharusnya 12"
        best_pipe = grid_search.best_estimator_
        assert isinstance(best_pipe, Pipeline), "best_estimator_ bukan Pipeline"
        assert list(best_pipe.named_steps.keys()) == ["scaler", "rf"], f"Langkah Pipeline salah: {list(best_pipe.named_steps.keys())}"

        scaler_step = best_pipe.named_steps["scaler"]
        rf_step = best_pipe.named_steps["rf"]
        assert rf_step.max_features == RF_MAX_FEATURES, f"max_features={rf_step.max_features} != {RF_MAX_FEATURES}"
        assert rf_step.n_features_in_ == 27, f"n_features_in_={rf_step.n_features_in_} != 27"
        assert len(scaler_step.center_) == 27 and len(scaler_step.scale_) == 27, "Dimensi atribut RobustScaler bukan 27"
        assert not np.isnan(scaler_step.center_).any() and not np.isinf(scaler_step.center_).any(), "scaler.center_ tidak valid"
        assert not np.isnan(scaler_step.scale_).any() and not np.isinf(scaler_step.scale_).any(), "scaler.scale_ tidak valid"

        # Deteksi kombinasi seri pada peringkat teratas mean_test_f1_macro
        top_f1 = float(cv_summary_df["mean_test_f1_macro"].max())
        tied_top = cv_summary_df[np.isclose(cv_summary_df["mean_test_f1_macro"], top_f1, atol=1e-12)]

        log(f"[OK] Waktu GridSearchCV : {gs_elapsed:.2f} detik (12 kombinasi x {CV_FOLDS} fold = 120 fit + 1 refit)")
        log(f"[OK] Struktur Pipeline  : {list(best_pipe.named_steps.keys())}, max_features='{rf_step.max_features}', n_features_in={rf_step.n_features_in_}")
        log("[OK] Atribut RobustScaler: center_ (27) & scale_ (27) valid tanpa NaN/Inf")
        if len(tied_top) > 1:
            log(f"[INFO] Seri peringkat 1 : Ditemukan {len(tied_top)} kombinasi dengan mean_test_f1_macro={top_f1:.6f}")
        else:
            log(f"[INFO] Peringkat 1 unik : Tidak ada seri pada mean_test_f1_macro tertinggi ({top_f1:.6f})")
    except Exception as err:
        record_fail(f"Eksekusi GridSearchCV gagal: {err}")
    log()

    # 4. Simpan artefak dan uji serialisasi joblib serta baca ulang CSV
    log("--- 4. Validasi Penyimpanan Artefak & Serialisasi Joblib ---")
    try:
        assert grid_search is not None and cv_summary_df is not None, "Hasil GridSearchCV tidak tersedia"
        model_path, cv_csv_path = save_model_artifacts(grid_search, cv_summary_df, models_dir=MODELS_DIR, results_dir=RESULTS_DIR)
        assert model_path.is_file(), f"Model tidak tersimpan: {model_path}"
        assert cv_csv_path.is_file(), f"CSV CV tidak tersimpan: {cv_csv_path}"

        loaded_pipeline = joblib.load(model_path)
        preds_orig = grid_search.best_estimator_.predict(X_train)
        preds_loaded = loaded_pipeline.predict(X_train)
        assert np.array_equal(preds_orig, preds_loaded), "Prediksi model muat ulang berbeda dari model asli"

        df_cv_loaded = pd.read_csv(cv_csv_path)
        assert len(df_cv_loaded) == 12, f"Baris cv_grid_results.csv={len(df_cv_loaded)}, seharusnya 12"

        log(f"[OK] Model tersimpan    : {model_path.name} ({model_path.stat().st_size / 1024:.1f} KB)")
        log("[OK] Verifikasi joblib  : prediksi model muat ulang identik 100% (np.array_equal)")
        log(f"[OK] CSV CV tersimpan   : {cv_csv_path.name} ({len(df_cv_loaded)} baris)")
    except Exception as err:
        record_fail(f"Validasi artefak model gagal: {err}")
    log()

    # 5. Cetak tabel lengkap 12 kombinasi, best_params_, skor CV terbaik, dan top-10 feature importances
    log("--- 5. Hasil Lengkap 12 Kombinasi Hyperparameter & Feature Importances ---")
    try:
        assert grid_search is not None and cv_summary_df is not None, "Hasil GridSearchCV tidak tersedia"
        display_df = cv_summary_df.copy()
        display_df["param_rf__max_depth"] = display_df["param_rf__max_depth"].apply(lambda v: "None" if pd.isna(v) else str(int(v)))
        num_cols = [
            "mean_train_f1_macro",
            "mean_test_f1_macro",
            "std_test_f1_macro",
            "mean_test_accuracy",
            "mean_test_precision_macro",
            "mean_test_recall_macro",
        ]
        display_df[num_cols] = display_df[num_cols].round(4)
        display_df = display_df.rename(columns={
            "rank_test_f1_macro": "rank",
            "param_rf__n_estimators": "n_est",
            "param_rf__max_depth": "depth",
            "param_rf__min_samples_leaf": "leaf",
            "mean_train_f1_macro": "train_f1",
            "mean_test_f1_macro": "val_f1",
            "std_test_f1_macro": "std_f1",
            "mean_test_accuracy": "val_acc",
            "mean_test_precision_macro": "val_prec",
            "mean_test_recall_macro": "val_rec",
        })
        log("Tabel Ringkasan 12 Kombinasi GridSearchCV (GroupKFold 10-Fold):")
        log(display_df.to_string(index=False))
        log()

        # Cetak parameter dan skor CV terbaik
        best_row = cv_summary_df.iloc[0]
        log(f"Best Params          : {grid_search.best_params_}")
        log(f"Best CV F1-Macro     : {best_row['mean_test_f1_macro']:.4f} +/- {best_row['std_test_f1_macro']:.4f}")
        log(f"Best Train F1-Macro  : {best_row['mean_train_f1_macro']:.4f}")
        log(f"Best CV Accuracy     : {best_row['mean_test_accuracy']:.4f}")
        log(f"Best CV Precision    : {best_row['mean_test_precision_macro']:.4f}")
        log(f"Best CV Recall       : {best_row['mean_test_recall_macro']:.4f}")
        log()

        # Cetak 10 fitur terpenting dan peringkat spesifik rms_mean
        feature_names = get_feature_names()
        importances = grid_search.best_estimator_.named_steps["rf"].feature_importances_
        df_imp = (
            pd.DataFrame({"fitur": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        df_imp["rank"] = np.arange(1, len(df_imp) + 1)
        df_imp["importance"] = df_imp["importance"].round(6)
        log("Top 10 Feature Importances (Model Final):")
        log(df_imp[["rank", "fitur", "importance"]].head(10).to_string(index=False))
        rms_info = df_imp[df_imp["fitur"] == "rms_mean"].iloc[0]
        log(f"Peringkat spesifik rms_mean: Rank #{int(rms_info['rank'])} dari 27 (importance={rms_info['importance']:.6f})")
    except Exception as err:
        record_fail(f"Penyusunan laporan hasil CV gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 5
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 5: PASS")
    else:
        log("STATUS TAHAP 5: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap5_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap5_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
