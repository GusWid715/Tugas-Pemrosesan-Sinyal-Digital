import datetime
import json
import os
import sys
import tempfile
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor transitif librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import joblib
import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    CLASSES,
    EVAL_DIR,
    EVAL_FIGURES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from src.evaluation import (
    evaluate_holdout,
    generate_all_evaluation_plots,
    load_test_features,
    save_evaluation_tables,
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
    log("VALIDASI TAHAP 6: EVALUASI HOLD-OUT TEST & VISUALISASI")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # Catat daftar berkas EDA di results/figures sebelum pembuatan grafik evaluasi
    eda_files_before = sorted(p.name for p in FIGURES_DIR.glob("*")) if FIGURES_DIR.exists() else []

    # 1. Muat model terlatih, fitur uji, ID latih (hanya untuk cek anti-leakage), dan hasil CV
    log("--- 1. Verifikasi Integritas Sebelum Evaluasi Hold-Out ---")
    pipeline = None
    X_test = None
    y_test = None
    df_test_feat = None
    cv_results_df = None
    try:
        model_path = MODELS_DIR / "rf_pipeline.joblib"
        cv_path = RESULTS_DIR / "cv_grid_results.csv"
        train_feat_path = PROCESSED_DIR / "train_features.csv"
        assert model_path.is_file(), f"Model tidak ditemukan: {model_path}"
        assert cv_path.is_file(), f"Hasil CV tidak ditemukan: {cv_path}"
        assert train_feat_path.is_file(), f"Fitur latih tidak ditemukan: {train_feat_path}"

        pipeline = joblib.load(model_path)
        X_test, y_test, df_test_feat = load_test_features(PROCESSED_DIR)
        df_train_ids = pd.read_csv(train_feat_path, usecols=["file_id"])
        cv_results_df = pd.read_csv(cv_path)

        assert X_test.shape == (20, 27), f"Bentuk X_test={X_test.shape}, seharusnya (20, 27)"
        assert len(y_test) == 20, f"Panjang y_test={len(y_test)}, seharusnya 20"
        assert int((y_test == 0).sum()) == 10, "Jumlah uji Hiburan bukan 10"
        assert int((y_test == 1).sum()) == 10, "Jumlah uji Upacara bukan 10"

        overlap_ids = set(df_train_ids["file_id"]).intersection(set(df_test_feat["file_id"]))
        assert len(overlap_ids) == 0, f"Terjadi kebocoran file_id latih vs uji: {overlap_ids}"

        log(f"[OK] Model dimuat      : {model_path.name}")
        log(f"[OK] Dimensi data uji  : X_test={X_test.shape}, y_test={len(y_test)} (Hiburan=10, Upacara=10)")
        log(f"[OK] Anti data leakage : irisan file_id latih vs uji={len(overlap_ids)}")
    except Exception as err:
        record_fail(f"Validasi pra-evaluasi gagal: {err}")
    log()

    # 2. Jalankan evaluasi hold-out, simpan tabel/artefak, dan buat 6 grafik evaluasi
    log("--- 2. Eksekusi Evaluasi Hold-Out & Validasi Matematis ---")
    metrics_dict = None
    df_predictions = None
    report_str = ""
    plot_paths = []
    try:
        assert pipeline is not None and X_test is not None and y_test is not None, "Input evaluasi tidak lengkap"
        metrics_dict, df_predictions, report_str = evaluate_holdout(
            pipeline, X_test, y_test, df_test_feat, cv_results_path=RESULTS_DIR / "cv_grid_results.csv"
        )
        metrics_path, preds_path, report_path = save_evaluation_tables(
            metrics_dict, df_predictions, report_str, eval_dir=EVAL_DIR
        )
        plot_paths = generate_all_evaluation_plots(
            pipeline, metrics_dict, df_predictions, cv_results_df, figures_dir=EVAL_FIGURES_DIR
        )

        # Validasi matematis Confusion Matrix, akurasi manual, dan jumlah probabilitas
        cm = np.asarray(metrics_dict["confusion_matrix"], dtype=np.int64)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        assert (tn + fp + fn + tp) == 20, f"Jumlah sel CM={tn + fp + fn + tp}, seharusnya 20"
        manual_acc = (tp + tn) / 20.0
        assert np.isclose(manual_acc, metrics_dict["holdout"]["accuracy"], atol=1e-12), "Ketidakkonsistenan akurasi manual"
        prob_sums = (df_predictions["prob_hiburan"] + df_predictions["prob_upacara"]).to_numpy()
        assert np.allclose(prob_sums, 1.0, atol=1e-6), "Jumlah probabilitas per baris tidak sama dengan 1.0"

        # Validasi keberadaan dan ukuran > 0 seluruh artefak tabel dan 6 grafik evaluasi
        for art_path in [metrics_path, preds_path, report_path]:
            assert art_path.is_file() and art_path.stat().st_size > 0, f"Artefak kosong/hilang: {art_path}"
        parsed_json = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert parsed_json["n_test_samples"] == 20, "JSON evaluasi tidak valid"
        assert len(plot_paths) == 6, f"Jumlah grafik evaluasi={len(plot_paths)}, seharusnya 6"
        for fig_path in plot_paths:
            assert fig_path.is_file() and fig_path.stat().st_size > 0, f"Grafik kosong/hilang: {fig_path}"

        # Verifikasi folder grafik EDA results/figures/ tetap tidak tersentuh
        eda_files_after = sorted(p.name for p in FIGURES_DIR.glob("*")) if FIGURES_DIR.exists() else []
        assert eda_files_before == eda_files_after, "Isi folder grafik EDA results/figures/ berubah!"

        log(f"[OK] Validasi matematis : TP+TN+FP+FN={tn + fp + fn + tp}, akurasi manual={manual_acc:.4f}, sum(proba)=1.0")
        log("[OK] Artefak tabel      : evaluation_metrics.json, test_predictions.csv, classification_report.txt (>0 B)")
        log(f"[OK] 6 Grafik evaluasi  : tersimpan lengkap di {EVAL_FIGURES_DIR.relative_to(PROJECT_ROOT_DIR)}")
        log(f"[OK] Isolasi grafik EDA : results/figures/ utuh ({len(eda_files_after)} berkas tidak tercampur)")
    except Exception as err:
        record_fail(f"Evaluasi hold-out atau validasi matematis gagal: {err}")
    log()

    # 3. Cetak laporan lengkap hasil Hold-Out Test, perbandingan CV, misklasifikasi, dan daftar grafik
    log("--- 3. Ringkasan Hasil Hold-Out Test & Perbandingan CV ---")
    try:
        assert metrics_dict is not None and df_predictions is not None, "Hasil evaluasi tidak tersedia"
        cm = np.asarray(metrics_dict["confusion_matrix"], dtype=np.int64)
        df_cm = pd.DataFrame(
            cm,
            index=[f"Aktual_{c}" for c in CLASSES],
            columns=[f"Pred_{c}" for c in CLASSES],
        )
        log("Confusion Matrix (Hold-Out Test, n = 20):")
        log(df_cm.to_string())
        log()

        # Tabel perbandingan CV vs Hold-Out Test beserta selisih/gap
        comp_rows = []
        for key, label_name in [
            ("accuracy", "Accuracy"),
            ("precision_macro", "Precision (Macro)"),
            ("recall_macro", "Recall (Macro)"),
            ("f1_macro", "F1-Score (Macro)"),
        ]:
            cv_val = metrics_dict["cv_best"][key]
            ho_val = metrics_dict["holdout"][key]
            gap_val = metrics_dict["generalization_gap"]["cv_minus_holdout"][key]
            comp_rows.append({
                "metrik": label_name,
                "cv_10fold": round(cv_val, 4),
                "holdout_test": round(ho_val, 4),
                "gap_cv_minus_ho": round(gap_val, 4),
            })
        df_comp = pd.DataFrame(comp_rows)
        log("Perbandingan 10-Fold GroupKFold CV vs Hold-Out Test:")
        log(df_comp.to_string(index=False))
        log(f"Train CV F1-Macro             : {metrics_dict['cv_best']['train_f1_macro']:.4f}")
        log(f"Gap Train - CV (F1-Macro)     : {metrics_dict['generalization_gap']['train_minus_cv_f1_macro']:+.4f}")
        log(f"Gap Train - HoldOut (F1-Macro): {metrics_dict['generalization_gap']['train_minus_holdout_f1_macro']:+.4f}")
        log()

        log("Classification Report (Hold-Out Test):")
        log(report_str.rstrip())
        log()

        # Daftar berkas uji yang salah diklasifikasikan (jika ada)
        df_wrong = df_predictions[~df_predictions["is_correct"]].copy()
        if len(df_wrong) == 0:
            log("Berkas Salah Klasifikasi: 0 berkas (seluruh 20 data uji diprediksi benar).")
        else:
            log(f"Daftar Berkas Salah Klasifikasi ({len(df_wrong)} dari 20 data uji):")
            cols_err = ["file_id", "subtipe", "class_label", "pred_class", "prob_hiburan", "prob_upacara"]
            df_wrong_disp = df_wrong[cols_err].copy()
            df_wrong_disp["prob_hiburan"] = df_wrong_disp["prob_hiburan"].round(4)
            df_wrong_disp["prob_upacara"] = df_wrong_disp["prob_upacara"].round(4)
            log(df_wrong_disp.to_string(index=False))
        log()

        # Daftar lengkap 6 berkas grafik evaluasi beserta ukuran file
        log("Daftar 6 Grafik Evaluasi Tersimpan (results/evaluation/figures/):")
        for fig_path in plot_paths:
            size_bytes = fig_path.stat().st_size
            log(f"  - {fig_path.name:<30} : {size_bytes / 1024:7.1f} KB ({size_bytes} bytes)")
    except Exception as err:
        record_fail(f"Penyusunan laporan hasil evaluasi gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 6
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 6: PASS")
    else:
        log("STATUS TAHAP 6: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap6_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap6_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
