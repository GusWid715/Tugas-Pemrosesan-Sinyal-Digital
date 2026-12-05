import datetime
import io
import os
import py_compile
import sys
import tempfile
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest

# Tambahkan root proyek ke sys.path agar modul app dan src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from app import predict_uploaded_bytes
from src.config import (
    EVAL_DIR,
    EVAL_FIGURES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SR_TARGET,
)
from src.inference import load_trained_pipeline

# Kumpulkan baris log untuk terminal dan penyimpanan bukti luaran
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


def main():
    # Catat tanggal, waktu eksekusi, versi Python, dan versi Streamlit
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 9: APLIKASI STREAMLIT APP.PY & UI TEST")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log(f"Versi Streamlit  : {st.__version__}")
    log()

    # 1. Verifikasi berkas, sintaks, kebersihan kode, dan ketergantungan
    log("--- 1. Verifikasi Berkas, Sintaks, & Ketergantungan ---")
    try:
        app_path = PROJECT_ROOT / "app.py"
        theme_path = PROJECT_ROOT / ".streamlit" / "config.toml"
        req_path = PROJECT_ROOT / "requirements.txt"
        assert app_path.is_file(), "app.py tidak ditemukan"
        assert theme_path.is_file(), ".streamlit/config.toml tidak ditemukan"
        assert req_path.is_file(), "requirements.txt tidak ditemukan"

        req_lines = [ln.strip().lower() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(ln.startswith("streamlit") for ln in req_lines), "Entri 'streamlit' tidak ada di requirements.txt"

        py_compile.compile(str(app_path), doraise=True)
        app_text = app_path.read_text(encoding="utf-8")
        assert "# TODO" not in app_text, "Masih ditemukan '# TODO' di app.py"

        log("[OK] Berkas tersedia : app.py, .streamlit/config.toml, requirements.txt (memuat streamlit)")
        log("[OK] Sintaks & kode  : py_compile sukses, 0 '# TODO' pada app.py")
    except Exception as err:
        record_fail(f"Verifikasi berkas/sintaks gagal: {err}")
    log()

    # 2. Unit test predict_uploaded_bytes() & edge cases
    log("--- 2. Unit Test predict_uploaded_bytes() & Edge Cases ---")
    df_test_meta = None
    df_test_pred = None
    try:
        df_test_meta = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")
        df_test_pred = pd.read_csv(EVAL_DIR / "test_predictions.csv")
        pipeline = load_trained_pipeline()

        # Uji paritas eksak bytes unggahan berkas uji pertama terhadap test_predictions.csv
        first_meta = df_test_meta.iloc[0]
        first_pred = df_test_pred[df_test_pred["file_id"] == first_meta["file_id"]].iloc[0]
        raw_bytes = Path(first_meta["file_path"]).read_bytes()
        res_upload = predict_uploaded_bytes(raw_bytes, first_meta["file_name"], pipeline)

        assert res_upload["file_name"] == first_meta["file_name"], "Nama berkas unggahan tidak dipertahankan"
        assert res_upload["pred_label"] == int(first_pred["pred_label"]), "pred_label tidak cocok dengan test_predictions.csv"
        assert np.isclose(res_upload["prob_hiburan"], float(first_pred["prob_hiburan"]), atol=1e-6), "prob_hiburan tidak cocok"
        assert np.isclose(res_upload["prob_upacara"], float(first_pred["prob_upacara"]), atol=1e-6), "prob_upacara tidak cocok"
        log(f"[OK] Paritas unggahan: {res_upload['file_name']} -> {res_upload['pred_class']} (prob_hib={res_upload['prob_hiburan']:.4f}, cocok atol=1e-6)")

        # Uji bytes korup -> ValueError
        try:
            predict_uploaded_bytes(b"not_a_valid_wav", "corrupt.wav", pipeline)
            raise AssertionError("Bytes korup seharusnya mengangkat ValueError")
        except ValueError:
            log("[OK] Edge-case korup : bytes tidak valid mengangkat ValueError")

        # Uji bytes audio senyap total (WAV 2 detik amplitudo nol di memori) -> ValueError
        buf_silent = io.BytesIO()
        sf.write(buf_silent, np.zeros(SR_TARGET * 2, dtype=np.float32), SR_TARGET, format="WAV")
        try:
            predict_uploaded_bytes(buf_silent.getvalue(), "silent.wav", pipeline)
            raise AssertionError("Audio senyap total seharusnya mengangkat ValueError")
        except ValueError:
            log("[OK] Edge-case senyap: WAV senyap 2 detik mengangkat ValueError")
    except Exception as err:
        record_fail(f"Unit test predict_uploaded_bytes gagal: {err}")
    log()

    # 3. End-to-End UI Test via streamlit.testing.v1.AppTest
    log("--- 3. End-to-End UI Test (streamlit.testing.v1.AppTest) ---")
    try:
        assert df_test_meta is not None and df_test_pred is not None, "Metadata/prediksi uji tidak tersedia"
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
        assert len(at.exception) == 0, f"Exception render awal: {at.exception}"
        log("[OK] Render awal UI  : Halaman 'Klasifikasi Audio' tampil dengan 0 exception")

        # Alihkan sumber audio ke Sampel Uji Murni lalu klik tombol Klasifikasikan Audio
        at.radio(key="audio_source_mode").set_value("Sampel Uji Murni (Hold-Out)").run()
        assert len(at.exception) == 0, f"Exception saat pilih sumber sampel: {at.exception}"
        selected_name = at.selectbox(key="sample_selector").value
        expected_row = df_test_pred[df_test_pred["file_name"] == selected_name].iloc[0]

        at.button(key="btn_classify").click().run()
        assert len(at.exception) == 0, f"Exception saat klik klasifikasi: {at.exception}"

        metric_map = {m.label: m.value for m in at.metric}
        assert "Prediksi Kelas" in metric_map, f"Metrik 'Prediksi Kelas' tidak ditemukan: {metric_map}"
        assert metric_map["Prediksi Kelas"] == expected_row["pred_class"], (
            f"Prediksi UI '{metric_map['Prediksi Kelas']}' != '{expected_row['pred_class']}'"
        )
        log(f"[OK] Klasifikasi UI  : sampel '{selected_name}' -> Prediksi='{metric_map['Prediksi Kelas']}' (cocok dengan test_predictions.csv)")

        # Alihkan navigasi sidebar ke Halaman Evaluasi Model
        at.sidebar.radio(key="nav_page").set_value("Evaluasi Model").run()
        assert len(at.exception) == 0, f"Exception saat buka halaman Evaluasi Model: {at.exception}"

        rendered_texts = []
        for elem in list(at.metric):
            rendered_texts.extend([str(elem.label), str(elem.value), str(elem.delta)])
        for elem in list(at.markdown) + list(at.info) + list(at.subheader) + list(at.caption):
            rendered_texts.append(str(elem.value))
        combined_text = " ".join(rendered_texts)
        assert ("0.7000" in combined_text or "70.00%" in combined_text), "Skor akurasi Hold-Out (70.00% / 0.7000) tidak tampil"
        assert ("0.8484" in combined_text or "84.84%" in combined_text), "Skor F1-Macro CV (0.8484 / 84.84%) tidak tampil"
        log("[OK] Evaluasi UI     : Halaman 'Evaluasi Model' tampil (0 exception, metrik 70.00% & 0.8484 terverifikasi)")

        # Aktifkan checkbox hanya berkas salah klasifikasi
        at.checkbox(key="chk_errors_only").set_value(True).run()
        assert len(at.exception) == 0, f"Exception saat aktifkan chk_errors_only: {at.exception}"
        log("[OK] Filter error UI : Checkbox 'chk_errors_only' aktif dengan 0 exception")
    except Exception as err:
        record_fail(f"End-to-End UI Test gagal: {err}")
    log()

    # 4. Verifikasi integritas artefak inti
    log("--- 4. Verifikasi Integritas Artefak Inti ---")
    try:
        model_path = MODELS_DIR / "rf_pipeline.joblib"
        assert model_path.is_file() and model_path.stat().st_size > 0, "rf_pipeline.joblib hilang/kosong"
        eval_pngs = sorted(EVAL_FIGURES_DIR.glob("*.png"))
        eda_pngs = sorted(FIGURES_DIR.glob("*.png"))
        assert len(eval_pngs) == 6 and all(p.stat().st_size > 0 for p in eval_pngs), f"Grafik evaluasi tidak lengkap ({len(eval_pngs)})"
        assert len(eda_pngs) == 9 and all(p.stat().st_size > 0 for p in eda_pngs), f"Grafik EDA tidak lengkap ({len(eda_pngs)})"
        log(f"[OK] Model & Grafik  : rf_pipeline.joblib ({model_path.stat().st_size / 1024:.1f} KB), {len(eval_pngs)} PNG evaluasi, {len(eda_pngs)} PNG EDA utuh")
    except Exception as err:
        record_fail(f"Verifikasi integritas artefak gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 9
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 9: PASS")
    else:
        log("STATUS TAHAP 9: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap9_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap9_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
