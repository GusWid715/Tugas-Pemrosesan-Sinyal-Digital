import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import numpy as np
import pandas as pd
import soundfile as sf

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    EVAL_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SR_TARGET,
)
from src.inference import predict_audio, predict_batch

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
    log("VALIDASI TAHAP 8: MODUL INFERENSI & CLI PREDICT.PY")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # 1. Uji paritas eksak terhadap 20 berkas uji hold-out
    log("--- 1. Uji Paritas Eksak terhadap Evaluasi Hold-Out (n = 20) ---")
    first_test_wav = None
    try:
        df_test_meta = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")
        df_test_pred = pd.read_csv(EVAL_DIR / "test_predictions.csv")
        assert len(df_test_meta) == 20 and len(df_test_pred) == 20, "Jumlah data uji bukan 20"

        wav_paths = df_test_meta["file_path"].tolist()
        first_test_wav = wav_paths[0]
        df_batch = predict_batch(wav_paths)

        assert len(df_batch) == 20, f"Jumlah hasil batch={len(df_batch)}, seharusnya 20"
        assert np.array_equal(df_batch["pred_label"].to_numpy(), df_test_pred["pred_label"].to_numpy()), "pred_label tidak identik"
        assert np.allclose(df_batch["prob_hiburan"].to_numpy(), df_test_pred["prob_hiburan"].to_numpy(), atol=1e-6), "prob_hiburan menyimpang"
        assert np.allclose(df_batch["prob_upacara"].to_numpy(), df_test_pred["prob_upacara"].to_numpy(), atol=1e-6), "prob_upacara menyimpang"

        mean_inf_sec = float(df_batch["inference_time_sec"].mean())
        thin_margin_cnt = int((df_batch["margin"] < 0.10).sum())
        thin_warn_cnt = int(df_batch["warnings"].apply(lambda ws: any("margin" in w.lower() for w in ws)).sum())
        assert thin_margin_cnt == thin_warn_cnt, "Jumlah peringatan margin tidak sinkron"

        log("[OK] Paritas pred_label : 20/20 cocok 100% dengan test_predictions.csv")
        log("[OK] Paritas probabilitas: prob_hiburan & prob_upacara cocok eksak (atol=1e-6)")
        log(f"[OK] Rata-rata inferensi : {mean_inf_sec:.4f} detik/berkas")
        log(f"[INFO] Peringatan margin : {thin_margin_cnt} dari 20 berkas memiliki margin < 0.10")
    except Exception as err:
        record_fail(f"Uji paritas eksak gagal: {err}")
    log()

    # 2. Uji verifikasi CLI predict.py dengan flag --json
    log("--- 2. Uji Verifikasi CLI predict.py (--json) ---")
    try:
        assert first_test_wav is not None, "Berkas uji pertama tidak tersedia"
        direct_res = predict_audio(first_test_wav)
        proc = subprocess.run(
            [sys.executable, "predict.py", first_test_wav, "--json"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"CLI gagal (rc={proc.returncode}): {proc.stderr.strip()}"
        cli_res = json.loads(proc.stdout)
        assert cli_res["pred_label"] == direct_res["pred_label"], "pred_label CLI berbeda"
        assert np.isclose(cli_res["prob_hiburan"], direct_res["prob_hiburan"], atol=1e-6), "prob_hiburan CLI berbeda"
        assert np.isclose(cli_res["prob_upacara"], direct_res["prob_upacara"], atol=1e-6), "prob_upacara CLI berbeda"

        log(f"[OK] CLI exit code      : 0 pada berkas {Path(first_test_wav).name}")
        log(f"[OK] JSON valid & cocok : pred={cli_res['pred_class']} (label={cli_res['pred_label']}), prob_hib={cli_res['prob_hiburan']:.4f}")
    except Exception as err:
        record_fail(f"Uji CLI predict.py gagal: {err}")
    log()

    # 3. Uji kasus batas (edge cases) dengan pembersihan berkas sementara di blok finally
    log("--- 3. Uji Kasus Batas (Edge Cases) ---")
    temp_files = []
    try:
        # 3a. Berkas tidak ada -> FileNotFoundError
        missing_path = PROJECT_ROOT / "dataset" / "raw" / "tidak_ada_sama_sekali.wav"
        try:
            predict_audio(missing_path)
            raise AssertionError("Berkas tidak ada seharusnya mengangkat FileNotFoundError")
        except FileNotFoundError:
            log("[OK] Edge-case hilang   : FileNotFoundError terangkat dengan tepat")

        # 3b. Berkas korup (byte acak .wav sementara) -> ValueError
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_corrupt:
            tf_corrupt.write(os.urandom(256))
            corrupt_path = Path(tf_corrupt.name)
            temp_files.append(corrupt_path)
        try:
            predict_audio(corrupt_path)
            raise AssertionError("Berkas korup seharusnya mengangkat ValueError")
        except ValueError:
            log("[OK] Edge-case korup    : ValueError terangkat dengan tepat")

        # 3c. Berkas senyap total (3 detik nol semua) -> ValueError
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_silent:
            silent_path = Path(tf_silent.name)
            temp_files.append(silent_path)
        sf.write(str(silent_path), np.zeros(SR_TARGET * 3, dtype=np.float32), SR_TARGET)
        try:
            predict_audio(silent_path)
            raise AssertionError("Sinyal senyap total seharusnya mengangkat ValueError")
        except ValueError as err:
            assert "senyap" in str(err).lower(), f"Pesan error senyap kurang jelas: {err}"
            log("[OK] Edge-case senyap   : ValueError terangkat dengan proteksi amplitudo nol")

        # 3d. Berkas pendek (5 detik sinus 440 Hz) -> berhasil + peringatan durasi pendek
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_short:
            short_path = Path(tf_short.name)
            temp_files.append(short_path)
        t_short = np.linspace(0.0, 5.0, SR_TARGET * 5, endpoint=False, dtype=np.float32)
        sf.write(str(short_path), (0.5 * np.sin(2.0 * np.pi * 440.0 * t_short)).astype(np.float32), SR_TARGET)
        res_short = predict_audio(short_path)
        assert not np.isnan(res_short["prob_hiburan"]) and not np.isnan(res_short["prob_upacara"]), "Probabilitas NaN pada audio pendek"
        assert np.isclose(res_short["prob_hiburan"] + res_short["prob_upacara"], 1.0, atol=1e-6), "Jumlah probabilitas != 1.0"
        assert any("zero-padding" in w.lower() or "di bawah" in w.lower() for w in res_short["warnings"]), "Peringatan durasi pendek tidak muncul"
        log(f"[OK] Edge-case 5 detik  : pred={res_short['pred_class']}, sum(proba)=1.0, peringatan durasi pendek aktif")

        # 3e. Berkas panjang (35 detik sinus 440 Hz) -> berhasil + peringatan durasi panjang
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_long:
            long_path = Path(tf_long.name)
            temp_files.append(long_path)
        t_long = np.linspace(0.0, 35.0, SR_TARGET * 35, endpoint=False, dtype=np.float32)
        sf.write(str(long_path), (0.5 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32), SR_TARGET)
        res_long = predict_audio(long_path)
        assert not np.isnan(res_long["prob_hiburan"]) and not np.isnan(res_long["prob_upacara"]), "Probabilitas NaN pada audio panjang"
        assert np.isclose(res_long["prob_hiburan"] + res_long["prob_upacara"], 1.0, atol=1e-6), "Jumlah probabilitas != 1.0"
        assert any("melebihi" in w.lower() for w in res_long["warnings"]), "Peringatan durasi panjang tidak muncul"
        log(f"[OK] Edge-case 35 detik : pred={res_long['pred_class']}, sum(proba)=1.0, peringatan durasi panjang aktif")
    except Exception as err:
        record_fail(f"Uji kasus batas gagal: {err}")
    finally:
        for tf_path in temp_files:
            if tf_path.exists():
                tf_path.unlink()

    # Pastikan seluruh berkas sementara benar-benar telah terhapus
    remaining_tmp = [p for p in temp_files if p.exists()]
    if remaining_tmp:
        record_fail(f"Berkas sementara belum terhapus: {remaining_tmp}")
    else:
        log(f"[OK] Pembersihan temp   : seluruh {len(temp_files)} berkas sementara terhapus bersih")
    log()

    # 4. Audit kebersihan kode dan integritas artefak model/evaluasi
    log("--- 4. Audit Kebersihan Kode & Integritas Artefak ---")
    try:
        for py_rel in ["src/inference.py", "predict.py"]:
            py_path = PROJECT_ROOT / py_rel
            assert py_path.is_file(), f"Berkas tidak ditemukan: {py_rel}"
            txt = py_path.read_text(encoding="utf-8")
            assert "# TODO" not in txt, f"Masih ditemukan '# TODO' di {py_rel}"

        protected_artifacts = [
            MODELS_DIR / "rf_pipeline.joblib",
            EVAL_DIR / "evaluation_metrics.json",
            EVAL_DIR / "test_predictions.csv",
            EVAL_DIR / "classification_report.txt",
        ]
        for art in protected_artifacts:
            assert art.is_file() and art.stat().st_size > 0, f"Artefak hilang/kosong: {art}"

        log("[OK] Kebersihan kode    : 0 '# TODO' pada src/inference.py dan predict.py")
        log("[OK] Integritas artefak : rf_pipeline.joblib & 3 file results/evaluation/ utuh (>0 B)")
    except Exception as err:
        record_fail(f"Audit kebersihan & integritas gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 8
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 8: PASS")
    else:
        log("STATUS TAHAP 8: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap8_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap8_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
