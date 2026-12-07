import json
import os
import tempfile
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import matplotlib

# Gunakan backend non-interaktif sebelum mengimpor pyplot agar aman di server/test
matplotlib.use("Agg")
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CLASSES,
    CV_FOLDS,
    DURASI,
    EVAL_DIR,
    EVAL_FIGURES_DIR,
    N_MFCC,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    RESULTS_DIR,
    RF_MAX_FEATURES,
    SR_TARGET,
)
from src.features import get_feature_names
from src.inference import load_trained_pipeline, predict_audio
from src.model import build_pipeline
from src.preprocessing import load_and_normalize_audio


# Muat model pipeline terlatih dengan fallback refit cepat jika versi sklearn server berbeda
@st.cache_resource
def get_cached_pipeline():
    try:
        return load_trained_pipeline()
    except Exception:
        train_feat_csv = PROCESSED_DIR / "train_features.csv"
        if not train_feat_csv.is_file():
            raise
        df_tr = pd.read_csv(train_feat_csv)
        pipe = build_pipeline(random_state=RANDOM_STATE, max_features=RF_MAX_FEATURES)
        pipe.set_params(rf__n_estimators=300, rf__max_depth=None, rf__min_samples_leaf=5)
        pipe.fit(df_tr[get_feature_names()], df_tr["label"].to_numpy(dtype=np.int64))
        return pipe


# Simpan bytes unggahan ke file temp, tutup handle, prediksi, lalu hapus file temp
def predict_uploaded_bytes(raw_bytes, file_name, pipeline):
    suffix = Path(file_name).suffix or ".wav"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(raw_bytes)
            temp_path = Path(tmp_file.name)
        result = predict_audio(temp_path, pipeline=pipeline)
        result["file_name"] = file_name
        return result
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


# Buat horizontal bar chart probabilitas Hiburan vs Upacara bertema gelap
def create_probability_chart(prob_hiburan, prob_upacara):
    bg_color = "#112240"
    fg_color = "#F8FAFC"
    labels = [CLASSES[0], CLASSES[1]]
    values = [float(prob_hiburan), float(prob_upacara)]
    colors = ["#00BFFF", "#FF8C00"]

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, height=0.52, color=colors, edgecolor=fg_color, linewidth=0.8)
    ax.axvline(0.50, color="#94A3B8", linestyle="--", linewidth=1.4, label="Ambang Keputusan (0,50)")

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.2f}%",
            va="center",
            ha="left",
            color=fg_color,
            fontsize=10.5,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color=fg_color, fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.18)
    ax.set_xlabel("Probabilitas Prediksi", color=fg_color, fontsize=10)
    ax.set_title("Distribusi Probabilitas Kelas Fungsionalitas", color=fg_color, fontsize=11.5, fontweight="bold", pad=10)
    ax.tick_params(colors=fg_color)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", alpha=0.45)
    leg = ax.legend(loc="lower right", facecolor=bg_color, edgecolor="#334155", labelcolor=fg_color, fontsize=9)
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    return fig


# Buat grafik diagnostik 1x2: Waveform dan Spektrum Magnitudo FFT (0-5000 Hz)
def create_signal_diagnostic_chart(file_path):
    bg_color = "#112240"
    fg_color = "#F8FAFC"
    y = load_and_normalize_audio(file_path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    fig.patch.set_facecolor(bg_color)

    # Subplot kiri: Waveform sinyal ternormalisasi 30 detik
    ax_w = axes[0]
    ax_w.set_facecolor(bg_color)
    librosa.display.waveshow(y, sr=SR_TARGET, ax=ax_w, color="#00BFFF", alpha=0.9)
    ax_w.set_xlim(0, DURASI)
    ax_w.set_ylim(-1.05, 1.05)
    ax_w.set_title("Domain Waktu (Waveform 30 Detik)", color=fg_color, fontsize=10.5, fontweight="bold")
    ax_w.set_xlabel("Waktu (detik)", color=fg_color, fontsize=9.5)
    ax_w.set_ylabel("Amplitudo", color=fg_color, fontsize=9.5)
    ax_w.tick_params(colors=fg_color)
    for spine in ax_w.spines.values():
        spine.set_color("#334155")
    ax_w.grid(True, color="#334155", alpha=0.4)

    # Subplot kanan: Spektrum Magnitudo FFT (0-5000 Hz) dengan Hamming window dan downsampling tampilan
    ax_f = axes[1]
    ax_f.set_facecolor(bg_color)
    windowed = y * np.hamming(len(y)).astype(np.float32)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / SR_TARGET)
    mag = np.abs(np.fft.rfft(windowed))
    mask_5k = freqs <= 5000.0
    f_5k = freqs[mask_5k]
    m_5k = mag[mask_5k]
    step = max(1, len(f_5k) // 4000)
    ax_f.plot(f_5k[::step], m_5k[::step], color="#FF8C00", linewidth=0.85)
    ax_f.set_xlim(0, 5000)
    ax_f.set_title("Domain Frekuensi (Spektrum FFT 0–5000 Hz)", color=fg_color, fontsize=10.5, fontweight="bold")
    ax_f.set_xlabel("Frekuensi (Hz)", color=fg_color, fontsize=9.5)
    ax_f.set_ylabel("Magnitudo", color=fg_color, fontsize=9.5)
    ax_f.tick_params(colors=fg_color)
    for spine in ax_f.spines.values():
        spine.set_color("#334155")
    ax_f.grid(True, color="#334155", alpha=0.4)

    fig.tight_layout()
    return fig


# Render Halaman 1: Klasifikasi Audio (unggah berkas .wav atau sampel uji hold-out)
def render_classification_page():
    st.title("Klasifikasi Fungsionalitas Gamelan Bali")
    st.caption(
        f"Pipeline: {N_MFCC * 2} Fitur MFCC + 1 Fitur RMS Energy | RobustScaler | "
        f"Random Forest (300 Pohon, max_features='{RF_MAX_FEATURES}') | Audio {DURASI:.0f} dtk @ {SR_TARGET:,} Hz"
    )

    source_mode = st.radio(
        "Pilih Sumber Audio",
        ["Unggah Berkas (.wav)", "Sampel Uji Murni (Hold-Out)"],
        key="audio_source_mode",
        horizontal=True,
    )

    uploaded_file = None
    selected_sample_path = None
    selected_sample_name = None

    if source_mode == "Unggah Berkas (.wav)":
        uploaded_file = st.file_uploader(
            "Unggah berkas rekaman audio Gamelan Bali (.wav)",
            type=["wav"],
            key="wav_uploader",
        )
        if uploaded_file is not None:
            st.audio(uploaded_file.getvalue(), format="audio/wav")
    else:
        test_meta_path = PROCESSED_DIR / "test_metadata.csv"
        available_samples = {}
        if test_meta_path.is_file() and RAW_DIR.is_dir():
            df_test_meta = pd.read_csv(test_meta_path)
            for _, row in df_test_meta.iterrows():
                portable_path = RAW_DIR / str(row["class_label"]) / str(row["file_name"])
                if portable_path.exists():
                    available_samples[str(row["file_name"])] = portable_path

        if available_samples:
            st.info(
                "Daftar berikut merupakan berkas dari himpunan uji murni (Hold-Out Test) "
                "yang tidak pernah dilihat model saat pelatihan maupun validasi silang."
            )
            sample_options = list(available_samples.keys())
            selected_sample_name = st.selectbox(
                "Pilih sampel uji murni (Hold-Out)",
                options=sample_options,
                key="sample_selector",
            )
            selected_sample_path = available_samples[selected_sample_name]
            st.audio(str(selected_sample_path), format="audio/wav")
        else:
            st.info(
                "Berkas sampel audio mentah (`dataset/raw/`) tidak tersedia pada lingkungan server ini. "
                "Silakan gunakan mode 'Unggah Berkas (.wav)' untuk melakukan klasifikasi audio."
            )

    if st.button("Klasifikasikan Audio", key="btn_classify", type="primary"):
        if source_mode == "Unggah Berkas (.wav)" and uploaded_file is None:
            st.error("Silakan unggah berkas audio (.wav) terlebih dahulu sebelum melakukan klasifikasi.")
            return
        if source_mode == "Sampel Uji Murni (Hold-Out)" and selected_sample_path is None:
            st.error("Tidak ada sampel uji yang dapat dipilih.")
            return

        try:
            pipeline = get_cached_pipeline()
            if source_mode == "Unggah Berkas (.wav)":
                raw_bytes = uploaded_file.getvalue()
                result = predict_uploaded_bytes(raw_bytes, uploaded_file.name, pipeline)
            else:
                result = predict_audio(selected_sample_path, pipeline=pipeline)
        except (FileNotFoundError, ValueError) as err:
            st.error(f"Gagal memproses berkas audio: {err}")
            return
        except Exception as err:
            st.error(f"Terjadi kesalahan saat inferensi: {err}")
            return

        # Tampilkan hasil prediksi utama pada kartu metrik
        st.subheader("Hasil Klasifikasi")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediksi Kelas", result["pred_class"])
        c2.metric("Tingkat Keyakinan", f"{result['confidence'] * 100:.2f}%")
        c3.metric("Margin Probabilitas", f"{result['margin']:.4f}")
        c4.metric("Waktu Inferensi", f"{result['inference_time_sec']:.4f} dtk")

        st.markdown(
            f"**Metadata Berkas:** `{result['file_name']}` | "
            f"Sample Rate Asli: `{result['orig_sr']} Hz` | "
            f"Durasi Aktual: `{result['duration_sec']:.2f} detik`"
        )

        # Tampilkan seluruh peringatan inferensi secara eksplisit
        for warn_msg in result["warnings"]:
            st.warning(warn_msg)

        # Tampilkan grafik distribusi probabilitas kelas
        fig_prob = create_probability_chart(result["prob_hiburan"], result["prob_upacara"])
        st.pyplot(fig_prob)
        plt.close(fig_prob)

        # Tampilkan visualisasi diagnostik sinyal di dalam expander
        with st.expander("Visualisasi Sinyal Audio (Waveform & Spektrum FFT)"):
            if source_mode == "Unggah Berkas (.wav)":
                tmp_diag = None
                try:
                    suffix = Path(uploaded_file.name).suffix or ".wav"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf_diag:
                        tf_diag.write(uploaded_file.getvalue())
                        tmp_diag = Path(tf_diag.name)
                    fig_sig = create_signal_diagnostic_chart(tmp_diag)
                    st.pyplot(fig_sig)
                    plt.close(fig_sig)
                finally:
                    if tmp_diag is not None:
                        tmp_diag.unlink(missing_ok=True)
            else:
                fig_sig = create_signal_diagnostic_chart(selected_sample_path)
                st.pyplot(fig_sig)
                plt.close(fig_sig)


# Render Halaman 2: Evaluasi Model (metrik CV vs Hold-Out, GridSearchCV, 6 grafik, dan prediksi uji)
def render_evaluation_page():
    st.title("Evaluasi Model Random Forest")
    st.caption("Ringkasan objektif kinerja 10-Fold GroupKFold Cross-Validation dan Hold-Out Test (n = 20).")

    metrics_path = EVAL_DIR / "evaluation_metrics.json"
    cv_csv_path = RESULTS_DIR / "cv_grid_results.csv"
    preds_csv_path = EVAL_DIR / "test_predictions.csv"
    report_txt_path = EVAL_DIR / "classification_report.txt"

    missing_files = [p for p in [metrics_path, cv_csv_path, preds_csv_path, report_txt_path] if not p.is_file()]
    if missing_files:
        st.error(
            "Artefak evaluasi tidak lengkap. Jalankan `python train.py` terlebih dahulu. "
            f"Berkas hilang: {', '.join(str(p.name) for p in missing_files)}"
        )
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cv_df = pd.read_csv(cv_csv_path)
    preds_df = pd.read_csv(preds_csv_path)
    report_str = report_txt_path.read_text(encoding="utf-8")

    # Bagian 1: Ringkasan Metrik CV vs Hold-Out & Analisis Generalisasi
    st.subheader("1. Ringkasan Metrik: 10-Fold GroupKFold CV vs Hold-Out Test")
    cv_best = metrics["cv_best"]
    ho = metrics["holdout"]
    gap = metrics["generalization_gap"]

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("CV Accuracy (10-Fold)", f"{cv_best['accuracy'] * 100:.2f}%", help="Rata-rata akurasi validasi silang")
    col_b.metric("CV F1-Macro (10-Fold)", f"{cv_best['f1_macro']:.4f}", delta=f"±{cv_best['f1_macro_std']:.4f}", delta_color="off")
    col_c.metric("Hold-Out Accuracy (n=20)", f"{ho['accuracy'] * 100:.2f}%", delta=f"{-gap['cv_minus_holdout']['accuracy'] * 100:+.2f}% vs CV", delta_color="off")
    col_d.metric("Hold-Out F1-Macro (n=20)", f"{ho['f1_macro']:.4f}", delta=f"{-gap['cv_minus_holdout']['f1_macro']:+.4f} vs CV", delta_color="off")

    comp_df = pd.DataFrame([
        {
            "Metrik": "Accuracy",
            f"{CV_FOLDS}-Fold GroupKFold CV": round(cv_best["accuracy"], 4),
            "Hold-Out Test (n=20)": round(ho["accuracy"], 4),
            "Selisih (CV - Hold-Out)": round(gap["cv_minus_holdout"]["accuracy"], 4),
        },
        {
            "Metrik": "Precision (Macro)",
            f"{CV_FOLDS}-Fold GroupKFold CV": round(cv_best["precision_macro"], 4),
            "Hold-Out Test (n=20)": round(ho["precision_macro"], 4),
            "Selisih (CV - Hold-Out)": round(gap["cv_minus_holdout"]["precision_macro"], 4),
        },
        {
            "Metrik": "Recall (Macro)",
            f"{CV_FOLDS}-Fold GroupKFold CV": round(cv_best["recall_macro"], 4),
            "Hold-Out Test (n=20)": round(ho["recall_macro"], 4),
            "Selisih (CV - Hold-Out)": round(gap["cv_minus_holdout"]["recall_macro"], 4),
        },
        {
            "Metrik": "F1-Score (Macro)",
            f"{CV_FOLDS}-Fold GroupKFold CV": round(cv_best["f1_macro"], 4),
            "Hold-Out Test (n=20)": round(ho["f1_macro"], 4),
            "Selisih (CV - Hold-Out)": round(gap["cv_minus_holdout"]["f1_macro"], 4),
        },
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.info(
        f"**Catatan Generalisasi:** Skor Train CV F1-Macro sebesar **{cv_best['train_f1_macro']:.4f}** "
        f"dibandingkan Validation CV F1-Macro **{cv_best['f1_macro']:.4f}** (selisih `+{gap['train_minus_cv_f1_macro']:.4f}`) "
        f"dan Hold-Out Test F1-Macro **{ho['f1_macro']:.4f}** (selisih `+{gap['train_minus_holdout_f1_macro']:.4f}` terhadap Train "
        f"dan `+{gap['cv_minus_holdout']['f1_macro']:.4f}` terhadap CV) mengindikasikan adanya *overfitting* "
        "serta tingginya varians evaluasi pada himpunan uji berukuran kecil (20 berkas, di mana 1 kesalahan prediksi setara 5,00% akurasi)."
    )

    # Bagian 2: Konfigurasi Terbaik & Tabel 12 Kombinasi GridSearchCV
    st.subheader("2. Konfigurasi Terbaik & Hasil GridSearchCV (12 Kombinasi)")
    top_row = cv_df.sort_values("rank_test_f1_macro", ascending=True, kind="mergesort").iloc[0]
    depth_disp = "None" if pd.isna(top_row["param_rf__max_depth"]) else str(int(top_row["param_rf__max_depth"]))
    st.markdown(
        f"**Hyperparameter Terbaik (Refit `f1_macro`):** "
        f"`n_estimators={int(top_row['param_rf__n_estimators'])}`, "
        f"`max_depth={depth_disp}`, "
        f"`min_samples_leaf={int(top_row['param_rf__min_samples_leaf'])}`, "
        f"`max_features='{RF_MAX_FEATURES}'`"
    )
    st.dataframe(cv_df, width="stretch", hide_index=True)

    # Bagian 3: Galeri 6 Visualisasi Evaluasi dalam layout 2 kolom
    st.subheader("3. Galeri Visualisasi Evaluasi")
    gallery_items = [
        ("01_confusion_matrix.png", "Gambar 1. Matriks Kebingungan (Confusion Matrix) Hold-Out Test (n = 20)."),
        ("02_cv_vs_holdout.png", "Gambar 2. Perbandingan Performa 10-Fold GroupKFold CV vs Hold-Out Test."),
        ("03_per_class_metrics.png", "Gambar 3. Perbandingan Precision, Recall, dan F1-Score per Kelas."),
        ("04_gridsearch_tuning.png", "Gambar 4. Evaluasi 12 Kombinasi Hyperparameter GridSearchCV."),
        ("05_feature_importances.png", "Gambar 5. Peringkat Gini Feature Importances Seluruh 27 Fitur."),
        ("06_akurasi_per_subtipe.png", "Gambar 6. Analisis Ketepatan Prediksi per Subtipe Ansambel."),
    ]
    for row_start in range(0, len(gallery_items), 2):
        cols = st.columns(2)
        for col_idx, (fname, caption) in enumerate(gallery_items[row_start : row_start + 2]):
            fig_path = EVAL_FIGURES_DIR / fname
            with cols[col_idx]:
                with st.container(border=True):
                    if fig_path.is_file():
                        st.image(str(fig_path), caption=caption, width="stretch")
                    else:
                        st.warning(f"Grafik tidak ditemukan: {fname}")

    # Bagian 4: Analisis Prediksi 20 Berkas Uji & Classification Report
    st.subheader("4. Analisis Prediksi 20 Berkas Uji (Hold-Out)")
    errors_only = st.checkbox("Tampilkan hanya berkas salah klasifikasi", key="chk_errors_only")
    filtered_df = preds_df[~preds_df["is_correct"]] if errors_only else preds_df
    st.dataframe(filtered_df, width="stretch", hide_index=True)

    st.markdown("**Classification Report (`results/evaluation/classification_report.txt`):**")
    st.code(report_str, language="text")


# Titik masuk utama antarmuka Streamlit
def main():
    st.set_page_config(
        page_title="Klasifikasi Fungsionalitas Gamelan Bali",
        layout="wide",
    )
    st.sidebar.title("Gamelan Bali PSD")
    st.sidebar.caption("Ekstraksi Fitur MFCC + RMS & Random Forest")
    page = st.sidebar.radio(
        "Navigasi Halaman",
        ["Klasifikasi Audio", "Evaluasi Model"],
        key="nav_page",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Spesifikasi Pipeline:**\n"
        f"- Audio: {DURASI:.0f} dtk @ {SR_TARGET:,} Hz (Mono)\n"
        f"- Fitur: {N_MFCC * 2} MFCC + 1 RMS (27 fitur)\n"
        "- Scaler: RobustScaler\n"
        "- Model: Random Forest (300 pohon)"
    )

    if page == "Klasifikasi Audio":
        render_classification_page()
    else:
        render_evaluation_page()


if __name__ == "__main__":
    main()
