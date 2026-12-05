import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    EVAL_DIR,
    EVAL_FIGURES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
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
    log("VALIDASI TAHAP 7 (FINAL): VERIFIKASI END-TO-END PIPELINE")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # 1. Eksekusi penuh train.py dari awal hingga akhir melalui subprocess
    log("--- 1. Eksekusi End-to-End python train.py ---")
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "train.py"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        e2e_sec = time.perf_counter() - t0
        assert proc.returncode == 0, f"train.py gagal (rc={proc.returncode}): {proc.stderr.strip()}"
        log(f"[OK] Eksekusi train.py : returncode=0, durasi total={e2e_sec:.2f} detik")
        for out_line in proc.stdout.splitlines():
            if out_line.startswith("[Tahap ") or out_line.startswith(("Parameter Terbaik", "CV F1-Macro", "Hold-Out ")):
                log(f"     {out_line}")
    except Exception as err:
        record_fail(f"Eksekusi train.py gagal: {err}")
    log()

    # 2. Validasi reprodusibilitas eksak pasca eksekusi train.py
    log("--- 2. Validasi Reprodusibilitas Eksak Hasil CV & Hold-Out ---")
    try:
        cv_df = pd.read_csv(RESULTS_DIR / "cv_grid_results.csv")
        metrics = json.loads((EVAL_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
        top_row = cv_df.sort_values("rank_test_f1_macro", ascending=True, kind="mergesort").iloc[0]

        n_est = int(top_row["param_rf__n_estimators"])
        max_depth = top_row["param_rf__max_depth"]
        min_leaf = int(top_row["param_rf__min_samples_leaf"])
        cv_f1 = float(top_row["mean_test_f1_macro"])
        ho_acc = float(metrics["holdout"]["accuracy"])
        ho_f1 = float(metrics["holdout"]["f1_macro"])

        assert n_est == 300, f"n_estimators={n_est}, seharusnya 300"
        assert pd.isna(max_depth), f"max_depth={max_depth}, seharusnya None/NaN"
        assert min_leaf == 5, f"min_samples_leaf={min_leaf}, seharusnya 5"
        assert np.isclose(cv_f1, 0.848372, atol=1e-4), f"CV F1-Macro={cv_f1:.6f} menyimpang dari 0.848372"
        assert np.isclose(ho_acc, 0.7000, atol=1e-12), f"Hold-Out Accuracy={ho_acc:.6f} != 0.7000"
        assert np.isclose(ho_f1, 0.696970, atol=1e-4), f"Hold-Out F1-Macro={ho_f1:.6f} menyimpang dari 0.696970"

        log(f"[OK] Parameter terbaik : n_estimators={n_est}, max_depth=None, min_samples_leaf={min_leaf}")
        log(f"[OK] Skor CV F1-Macro  : {cv_f1:.6f} (eksak sesuai Tahap 5)")
        log(f"[OK] Skor Hold-Out     : Accuracy={ho_acc:.4f}, F1-Macro={ho_f1:.6f} (eksak sesuai Tahap 6)")
    except Exception as err:
        record_fail(f"Validasi reprodusibilitas eksak gagal: {err}")
    log()

    # 3. Audit anti data leakage lintas seluruh artefak CSV
    log("--- 3. Audit Anti Data Leakage & Jumlah Baris Lintas Artefak ---")
    try:
        df_tr_meta = pd.read_csv(PROCESSED_DIR / "train_metadata.csv")
        df_te_meta = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")
        df_tr_aug = pd.read_csv(PROCESSED_DIR / "train_augmented_metadata.csv")
        df_tr_feat = pd.read_csv(PROCESSED_DIR / "train_features.csv")
        df_te_feat = pd.read_csv(PROCESSED_DIR / "test_features.csv")
        df_te_pred = pd.read_csv(EVAL_DIR / "test_predictions.csv")
        df_cv_grid = pd.read_csv(RESULTS_DIR / "cv_grid_results.csv")

        assert len(df_tr_meta) == 80, f"train_metadata={len(df_tr_meta)}"
        assert len(df_te_meta) == 20, f"test_metadata={len(df_te_meta)}"
        assert len(df_tr_aug) == 320, f"train_augmented_metadata={len(df_tr_aug)}"
        assert len(df_tr_feat) == 320, f"train_features={len(df_tr_feat)}"
        assert len(df_te_feat) == 20, f"test_features={len(df_te_feat)}"
        assert len(df_te_pred) == 20, f"test_predictions={len(df_te_pred)}"
        assert len(df_cv_grid) == 12, f"cv_grid_results={len(df_cv_grid)}"

        # Periksa seluruh pasangan irisan file_id antara artefak latih dan artefak uji
        train_sets = {
            "train_metadata": set(df_tr_meta["file_id"]),
            "train_augmented_metadata": set(df_tr_aug["file_id"]),
            "train_features": set(df_tr_feat["file_id"]),
        }
        test_sets = {
            "test_metadata": set(df_te_meta["file_id"]),
            "test_features": set(df_te_feat["file_id"]),
            "test_predictions": set(df_te_pred["file_id"]),
        }
        assert train_sets["train_metadata"] == train_sets["train_augmented_metadata"] == train_sets["train_features"], "Set file_id latih tidak konsisten"
        assert test_sets["test_metadata"] == test_sets["test_features"] == test_sets["test_predictions"], "Set file_id uji tidak konsisten"
        for tr_name, tr_ids in train_sets.items():
            for te_name, te_ids in test_sets.items():
                overlap = tr_ids.intersection(te_ids)
                assert len(overlap) == 0, f"Kebocoran file_id antara {tr_name} dan {te_name}: {overlap}"

        log("[OK] Jumlah baris eksak : train_meta=80, test_meta=20, aug_meta=320, train_feat=320, test_feat=20, test_pred=20, cv_grid=12")
        log("[OK] Anti data leakage  : 0 irisan file_id lintas seluruh 3 artefak latih vs 3 artefak uji")
    except Exception as err:
        record_fail(f"Audit anti data leakage gagal: {err}")
    log()

    # 4. Audit kelengkapan seluruh artefak proyek dan isolasi direktori
    log("--- 4. Audit Kelengkapan Seluruh Artefak Proyek & Isolasi Direktori ---")
    artifact_groups = {
        "dataset/processed (5 CSV)": [
            PROCESSED_DIR / "train_metadata.csv",
            PROCESSED_DIR / "test_metadata.csv",
            PROCESSED_DIR / "train_augmented_metadata.csv",
            PROCESSED_DIR / "train_features.csv",
            PROCESSED_DIR / "test_features.csv",
        ],
        "models (1 joblib)": [
            MODELS_DIR / "rf_pipeline.joblib",
        ],
        "results CV & Check Tahap 1-6 (7 file)": [
            RESULTS_DIR / "cv_grid_results.csv",
            RESULTS_DIR / "tahap1_check.txt",
            RESULTS_DIR / "tahap2_check.txt",
            RESULTS_DIR / "tahap3_check.txt",
            RESULTS_DIR / "tahap4_check.txt",
            RESULTS_DIR / "tahap5_check.txt",
            RESULTS_DIR / "tahap6_check.txt",
        ],
        "results/evaluation (3 file)": [
            EVAL_DIR / "evaluation_metrics.json",
            EVAL_DIR / "test_predictions.csv",
            EVAL_DIR / "classification_report.txt",
        ],
        "results/evaluation/figures (6 PNG Evaluasi)": [
            EVAL_FIGURES_DIR / "01_confusion_matrix.png",
            EVAL_FIGURES_DIR / "02_cv_vs_holdout.png",
            EVAL_FIGURES_DIR / "03_per_class_metrics.png",
            EVAL_FIGURES_DIR / "04_gridsearch_tuning.png",
            EVAL_FIGURES_DIR / "05_feature_importances.png",
            EVAL_FIGURES_DIR / "06_akurasi_per_subtipe.png",
        ],
        "results/figures (9 PNG EDA Utuh)": [
            FIGURES_DIR / "01_inventaris_dataset.png",
            FIGURES_DIR / "02_prapemrosesan_hpf.png",
            FIGURES_DIR / "03_waveform_30s.png",
            FIGURES_DIR / "04_spektrum_fft.png",
            FIGURES_DIR / "05_mel_spectrogram.png",
            FIGURES_DIR / "06_mfcc_heatmap.png",
            FIGURES_DIR / "07_rms_energy.png",
            FIGURES_DIR / "08_distribusi_27_fitur.png",
            FIGURES_DIR / "09_simulasi_augmentasi.png",
        ],
    }

    verified_files = []
    try:
        for group_name, file_list in artifact_groups.items():
            for fpath in file_list:
                assert fpath.is_file(), f"Artefak tidak ditemukan: {fpath}"
                fsize = fpath.stat().st_size
                assert fsize > 0, f"Artefak kosong (0 bytes): {fpath}"
                verified_files.append((group_name, fpath, fsize))
        eda_pngs = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
        eval_pngs = sorted(p.name for p in EVAL_FIGURES_DIR.glob("*.png"))
        assert len(eda_pngs) == 9, f"Jumlah PNG EDA={len(eda_pngs)}, seharusnya 9"
        assert len(eval_pngs) == 6, f"Jumlah PNG evaluasi={len(eval_pngs)}, seharusnya 6"
        log(f"[OK] Seluruh {len(verified_files)} artefak proyek tersedia dan berukuran > 0 bytes")
        log(f"[OK] Isolasi direktori  : results/figures/ (9 PNG EDA) terpisah dari results/evaluation/figures/ (6 PNG Evaluasi)")
    except Exception as err:
        record_fail(f"Audit kelengkapan artefak gagal: {err}")
    log()

    # 5. Audit kebersihan kode (bebas # TODO di seluruh src/*.py dan train.py)
    log("--- 5. Audit Kebersihan Kode (Bebas # TODO) ---")
    try:
        code_files = sorted((PROJECT_ROOT / "src").glob("*.py")) + [PROJECT_ROOT / "train.py"]
        todo_hits = []
        for py_path in code_files:
            content = py_path.read_text(encoding="utf-8")
            for line_no, line_txt in enumerate(content.splitlines(), start=1):
                if "# TODO" in line_txt:
                    todo_hits.append(f"{py_path.relative_to(PROJECT_ROOT)}:{line_no}")
        assert len(todo_hits) == 0, f"Masih terdapat '# TODO' pada: {todo_hits}"
        log(f"[OK] Pemindaian kode    : {len(code_files)} berkas (src/*.py + train.py) bersih, 0 '# TODO' tersisa")
    except Exception as err:
        record_fail(f"Audit kebersihan kode gagal: {err}")
    log()

    # 6. Rekap akhir struktur artefak beserta ukuran file
    log("--- 6. Rekap Akhir Struktur Artefak Proyek ---")
    current_group = None
    for grp_name, fpath, fsize in verified_files:
        if grp_name != current_group:
            log(f"[{grp_name}]")
            current_group = grp_name
        rel_str = str(fpath.relative_to(PROJECT_ROOT)).replace("\\", "/")
        log(f"  - {rel_str:<54} : {fsize / 1024:7.1f} KB ({fsize} bytes)")
    log()

    # Ringkasan status akhir Tahap 7
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 7: PASS")
    else:
        log("STATUS TAHAP 7: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap7_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap7_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
