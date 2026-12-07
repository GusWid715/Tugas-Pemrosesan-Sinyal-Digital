# CONTEXT: Klasifikasi Fungsionalitas Gamelan Bali

Dokumen ini menjadi acuan tunggal (*single source of truth*) seluruh spesifikasi teknis dan parameter penelitian **"Klasifikasi Fungsionalitas Gamelan Bali Menggunakan Ekstraksi Fitur MFCC dan Algoritma Random Forest"** berbasis pustaka `scikit-learn`.

---

## 1. Pustaka Utama & Struktur Proyek

- **Pustaka Utama**: `scikit-learn`, `scipy`, `librosa`, `soundfile`, `numpy`, `pandas`, `matplotlib`, `joblib`.
- **Struktur Direktori**:
  - `dataset/raw/Hiburan/` & `dataset/raw/Upacara/` — Berkas audio asli `.wav` (*read-only*, jangan dimodifikasi).
  - `dataset/processed/` — Artefak hasil prapemrosesan dan ekstraksi fitur.
  - `notebooks/` — Notebook eksplorasi data (`eda_gamelan_bali.ipynb`).
  - `src/` — Modul pipeline (`config.py`, `preprocessing.py`, `augmentation.py`, `features.py`, `model.py`, `evaluation.py`, `inference.py`).
  - `checks/` — Skrip validasi per tahap (`check_tahapX.py`).
  - `models/` — Model terlatih dan pipeline tersimpan (`.joblib`).
  - `results/` & `results/figures/` — Bukti luaran validasi (`tahapX_check.txt`), hasil CV (`cv_grid_results.csv`), dan grafik EDA.
  - `results/evaluation/` & `results/evaluation/figures/` — Artefak luaran evaluasi hold-out (`evaluation_metrics.json`, `test_predictions.csv`, `classification_report.txt`) dan 6 grafik evaluasi terpisah dari grafik EDA.
  - `train.py` — Skrip utama orkestrasi pelatihan dan evaluasi.
  - `predict.py` — Skrip CLI inferensi satu berkas `.wav` atau direktori menggunakan model terlatih.
  - `app.py` & `.streamlit/config.toml` — Aplikasi antarmuka web Streamlit (Halaman Klasifikasi Audio & Evaluasi Model) bertema gelap.
  - `README.md`, `packages.txt`, `requirements.txt`, & `.gitignore` — Dokumentasi akademik proyek dan kesiapan deployment GitHub / Streamlit Cloud.

---

## 2. Dataset & Akuisisi Audio

| Parameter | Spesifikasi |
| :--- | :--- |
| Total Data | 100 berkas `.wav` (seimbang: 50 `Hiburan`, 50 `Upacara`) |
| Format & Kuantisasi | Stereo (2 kanal), `PCM_16` |
| Durasi Aktual | ~30,02 hingga 30,04 detik |
| Sample Rate Asli | `44100` Hz (17 berkas) dan `48000` Hz (83 berkas) |

---

## 3. Standar Pemuatan Audio & Pra-pemrosesan Awal

Wajib seragam antara `notebooks/eda_gamelan_bali.ipynb` dan `src/preprocessing.py` untuk menghindari perlambatan `librosa.load` di Python 3.13:

1. **Pembacaan Audio**: Baca berkas menggunakan `soundfile.read(..., dtype="float32")`.
2. **Konversi Mono**: Jika `y.ndim > 1`, konversi ke *mono* dengan `np.mean(y, axis=1, dtype=np.float32)`.
3. **Resampling**: Ubah laju cuplik ke `SR_TARGET = 22050` Hz menggunakan `scipy.signal.resample_poly` dengan rasio *upsample/downsample* berbasis `math.gcd(SR_TARGET, orig_sr)`.
4. **Penyeragaman Panjang**: Potong seragam menjadi tepat `DURASI = 30.0` detik (`TARGET_LENGTH = 661500` sampel) **tanpa `trim silence`** (*zero-padding* hanya jika panjang < `TARGET_LENGTH`).
5. **Peak Normalization**: Normalisasi amplitudo sinyal ke rentang `[-1.0, 1.0]` (dengan proteksi pembagian nol apabila sinyal senyap total).

---

## 4. Pembagian Data (*Train-Test Split*)

| Parameter | Spesifikasi |
| :--- | :--- |
| Metode | Stratified Train-Test Split |
| Rasio | `80:20` (`TEST_SIZE = 0.2`) |
| Random State | `RANDOM_STATE = 42` |
| Hasil Split | 80 berkas data latih asli, 20 berkas data uji murni (*hold-out*) |

---

## 5. Augmentasi Data (Khusus 80 Data Latih)

Augmentasi diterapkan **hanya pada 80 berkas data latih** setelah *train-test split* dengan pelacakan ID berkas asli untuk pengelompokan *Cross-Validation* (`GroupKFold`). Ke-20 berkas data uji tidak diaugmentasi.

| Varian | Parameter | Jumlah Sampel |
| :--- | :--- | ---: |
| Asli (*Original*) | Tanpa modifikasi | 80 |
| Gaussian Noise Injection | `GAUSSIAN_NOISE_MEAN = 0.0`, `NOISE_AMP = 0.005` | 80 |
| Time Stretching (Lambat) | Faktor laju `0.8x` | 80 |
| Time Stretching (Cepat) | Faktor laju `1.2x` | 80 |
| **Total Data Latih** | **4 varian × 80 berkas asli** | **320** |

---

## 6. Ekstraksi Fitur Jalur Paralel (Total 27 Fitur)

### A. Jalur MFCC (26 Fitur)
- **Pre-emphasis**: Filter FIR orde 1 (`PRE_EMPHASIS_COEF = 0.95`) via konvolusi 1D `[1.0, -0.95]`.
- **Framing & Windowing**: `FRAME_LENGTH = 882` (40 ms), `HOP_LENGTH = 441` (20 ms, *overlap* 50%), `WINDOW_TYPE = "hamming"`.
- **FFT & Mel Filterbank**: `N_FFT = 882`, `N_MELS = 26`.
- **Koefisien MFCC**: `N_MFCC = 13`.
- **Agregasi**: `mean` (13 fitur) + `std` (13 fitur) = **26 fitur**.

### B. Jalur RMS Energy (1 Fitur)
- **Pre-emphasis**: Tidak diterapkan (menggunakan sinyal hasil *Peak Normalization* langsung).
- **Framing**: `FRAME_LENGTH = 882`, `HOP_LENGTH = 441`.
- **Agregasi**: `mean` = **1 fitur**.

---

## 7. Pipeline, Pemodelan, dan Tuning (Anti *Data Leakage* Internal CV)

- **Arsitektur Pipeline**: `sklearn.pipeline.Pipeline` berisi:
  1. `("scaler", RobustScaler())`
  2. `("rf", RandomForestClassifier(max_features="sqrt", random_state=42))`
- **Validasi Silang & Optimasi**: `GridSearchCV` dengan `GroupKFold(n_splits=10)` berbasis **ID berkas asli** dan metrik `refit="f1_macro"`.
- **Ruang Pencarian Hyperparameter (`RF_PARAM_GRID`)**:
  - `rf__n_estimators`: `[100, 300]`
  - `rf__max_depth`: `[None, 10, 20]`
  - `rf__min_samples_leaf`: `[1, 5]`

---

## 8. Evaluasi Akhir

- **Skenario**: *Hold-Out Test* satu kali pada **20 data uji murni** menggunakan model terbaik hasil `GridSearchCV` (`models/rf_pipeline.joblib`).
- **Metrik**: *Confusion Matrix*, *Accuracy*, *Precision*, *Recall*, dan *F1-Score Macro*, dibandingkan terhadap skor rata-rata *Cross-Validation* (CV).
- **Pemisahan Luaran Evaluasi**: Seluruh tabel/metrik evaluasi disimpan pada `EVAL_DIR` (`results/evaluation/`) dan 6 grafik evaluasi disimpan pada `EVAL_FIGURES_DIR` (`results/evaluation/figures/`) agar tidak bercampur dengan grafik EDA di `results/figures/`.

---

## 9. Inferensi Audio Baru (Tahap 8)

- **Modul Inferensi (`src/inference.py`)**: Memakai `load_and_normalize_audio()` dan `extract_features_single()` yang 100% identik dengan pipeline pelatihan, memuat `models/rf_pipeline.joblib` via `load_trained_pipeline()`, serta menerapkan validasi berkas (`FileNotFoundError`, `ValueError` untuk berkas rusak/senyap) dan peringatan otomatis (durasi `< 30.0` dtk, durasi `> 31.0` dtk, serta margin probabilitas `< 0.10`).
- **Antarmuka CLI (`predict.py`)**: Mendukung prediksi 1 berkas `.wav` maupun 1 direktori berisi `*.wav`, dengan opsi `--model` dan `--json`.
- **Validasi Inferensi**: Diuji melalui `checks/check_tahap8.py` dengan bukti luaran pada `results/tahap8_check.txt`.

---

## 10. Antarmuka Web Streamlit (Tahap 9)

- **Aplikasi (`app.py`) & Tema (`.streamlit/config.toml`)**: Antarmuka web dua halaman (*Klasifikasi Audio* dan *Evaluasi Model*) bertema gelap (`#0A192F` / `#112240` / `#00BFFF`) yang memanggil langsung `src.inference` dan `src.preprocessing` tanpa duplikasi logika.
- **Validasi Antarmuka**: Diuji secara terotomatisasi (unit test `predict_uploaded_bytes` dan simulasi UI via `streamlit.testing.v1.AppTest`) melalui `checks/check_tahap9.py` dengan bukti luaran pada `results/tahap9_check.txt`.

---

## 11. Finalisasi Repositori & Deployment Readiness (Tahap 10)

- **Portabilitas & Deployment**: Halaman *Klasifikasi Audio* pada `app.py` menggunakan mode unggah tunggal (*Upload-Only Murni*) untuk berkas `.wav` tanpa ketergantungan pada `dataset/raw/`. `packages.txt` menyediakan `libsndfile1`, `requirements.txt` kompatibel Python 3.13+, dan `.gitignore` mengecualikan `dataset/raw/` sambil menyertakan `dataset/processed/train_features.csv`, `test_features.csv`, `models/rf_pipeline.joblib`, dan artefak `results/`.
- **Dokumentasi & Sinkronisasi**: `README.md` disusun secara faktual beserta identitas Kelompok 5, `checks/check_tahap1.py` disinkronkan ke 28 konstanta baku, dan validasi menyeluruh dijalankan melalui `checks/check_tahap10.py` (`results/tahap10_check.txt`).

---

## 12. Aturan Validasi Bertahap

- Setiap tahap pengerjaan wajib diuji melalui skrip validasi `checks/check_tahapX.py`.
- Setiap bukti luaran validasi wajib disimpan ke `results/tahapX_check.txt`.
