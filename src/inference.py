import os
import tempfile
import time
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import joblib
import numpy as np
import pandas as pd
import soundfile as sf

from src.config import DURASI, MODELS_DIR
from src.features import extract_features_single, get_feature_names
from src.preprocessing import LABEL_MAP, load_and_normalize_audio

# Pemetaan balik dari indeks kelas integer ke nama kelas fungsionalitas
INVERSE_LABEL_MAP = {idx: class_name for class_name, idx in LABEL_MAP.items()}


# Muat objek Pipeline scikit-learn terlatih dari berkas joblib
def load_trained_pipeline(model_path=MODELS_DIR / "rf_pipeline.joblib"):
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Berkas model terlatih tidak ditemukan: {m_path}")
    return joblib.load(m_path)


# Validasi keberadaan, keterbacaan format, dan durasi positif berkas audio
def validate_audio_file(file_path):
    a_path = Path(file_path)
    if not a_path.exists() or not a_path.is_file():
        raise FileNotFoundError(f"Berkas audio tidak ditemukan: {a_path}")
    try:
        info = sf.info(str(a_path))
    except Exception as err:
        raise ValueError(f"Berkas audio rusak atau format tidak didukung ({a_path.name}): {err}") from err
    if info.duration <= 0.0:
        raise ValueError(f"Durasi audio tidak valid ({info.duration:.4f} detik): {a_path.name}")
    return {
        "file_name": a_path.name,
        "orig_sr": int(info.samplerate),
        "channels": int(info.channels),
        "duration_sec": float(info.duration),
        "bit_depth": str(info.subtype),
    }


# Jalankan inferensi lengkap satu berkas audio menggunakan pipeline pelatihan identik
def predict_audio(file_path, pipeline=None, model_path=MODELS_DIR / "rf_pipeline.joblib"):
    t_start = time.perf_counter()
    meta = validate_audio_file(file_path)
    warnings_list = []

    # Periksa kesesuaian durasi terhadap standar 30.0 detik
    if meta["duration_sec"] < DURASI:
        warnings_list.append(
            f"Durasi audio ({meta['duration_sec']:.2f} detik) di bawah {DURASI:.1f} detik "
            "sehingga mengalami zero-padding yang dapat memengaruhi nilai fitur."
        )
    elif meta["duration_sec"] > DURASI + 1.0:
        warnings_list.append(
            f"Durasi audio ({meta['duration_sec']:.2f} detik) melebihi {DURASI:.1f} detik "
            f"sehingga hanya {DURASI:.1f} detik pertama yang dianalisis."
        )

    # Muat, normalisasi puncak, dan proteksi terhadap sinyal senyap total
    y = load_and_normalize_audio(file_path)
    if float(np.max(np.abs(y))) == 0.0:
        raise ValueError("Sinyal audio senyap total (amplitudo 0), klasifikasi dibatalkan.")

    # Ekstrak 27 fitur jalur paralel dan bungkus sebagai DataFrame berkolom baku
    feat = extract_features_single(y)
    X_input = pd.DataFrame([feat], columns=get_feature_names())

    # Muat pipeline jika belum disediakan lalu hitung prediksi kelas dan probabilitas
    active_pipeline = pipeline if pipeline is not None else load_trained_pipeline(model_path)
    pred_label = int(active_pipeline.predict(X_input)[0])
    proba = active_pipeline.predict_proba(X_input)[0]
    prob_hiburan = float(proba[0])
    prob_upacara = float(proba[1])
    confidence = float(max(prob_hiburan, prob_upacara))
    margin = float(abs(prob_hiburan - prob_upacara))

    # Tandai peringatan apabila margin probabilitas tipis dekat ambang 0.50
    if margin < 0.10:
        warnings_list.append(
            f"Selisih probabilitas tipis (margin={margin:.4f} < 0.10, dekat ambang keputusan 0,50)."
        )

    elapsed_sec = float(time.perf_counter() - t_start)
    return {
        "file_name": meta["file_name"],
        "file_path": str(Path(file_path)),
        "orig_sr": meta["orig_sr"],
        "duration_sec": round(meta["duration_sec"], 4),
        "pred_label": pred_label,
        "pred_class": INVERSE_LABEL_MAP[pred_label],
        "prob_hiburan": prob_hiburan,
        "prob_upacara": prob_upacara,
        "confidence": confidence,
        "margin": margin,
        "warnings": warnings_list,
        "inference_time_sec": round(elapsed_sec, 4),
    }


# Jalankan inferensi batch dengan memuat model pipeline satu kali
def predict_batch(file_paths, pipeline=None, model_path=MODELS_DIR / "rf_pipeline.joblib"):
    active_pipeline = pipeline if pipeline is not None else load_trained_pipeline(model_path)
    rows = [predict_audio(fp, pipeline=active_pipeline, model_path=model_path) for fp in file_paths]
    return pd.DataFrame(rows)
