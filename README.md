# Klasifikasi Fungsionalitas Gamelan Bali Menggunakan Ekstraksi Fitur MFCC dan Algoritma Random Forest

**Tugas Mata Kuliah :** Pemrosesan Sinyal Digital

**Dosen Pengampu :** Mr. I Gede Arta Wibawa, S.T., M.Kom.

**Kelompok 5 :**

| Nama | NIM |
| :--- | :--- |
| Ida Bagus Gede Widiastana Bawaskara | 2308561097 |
| Jesika Emiya Pepayosa Br Sembiring | 2308561038 |
| Maria Dorteah Rumpumbo | 2308561143 |

**Demo Aplikasi Web (Streamlit Cloud) :** [https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/](https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/)

---

## Ringkasan Proyek dan Metodologi

Proyek ini membangun sistem klasifikasi fungsionalitas musik Gamelan Bali ke dalam dua kelas utama, yaitu **Hiburan** (label `0`) dan **Upacara** (label `1`), menggunakan ekstraksi ciri akustik jalur paralel berbasis *Mel-Frequency Cepstral Coefficients* (MFCC) dan *Root Mean Square (RMS) Energy* serta algoritma *Random Forest* pada pustaka `scikit-learn`.

Spesifikasi tahapan metodologi:
1. **Akuisisi dan Pra-pemrosesan Audio**: Dataset terdiri atas 100 berkas audio `.wav` stereo `PCM_16` yang seimbang (50 Hiburan dan 50 Upacara) berdurasi aktual 30,02 hingga 30,04 detik dengan laju cuplik asli 44.100 Hz (17 berkas) dan 48.000 Hz (83 berkas). Setiap berkas dibaca melalui `soundfile.read`, dikonversi menjadi *mono*, di-resample ke `22050` Hz dengan `scipy.signal.resample_poly`, diseragamkan tepat `30.0` detik (`661500` sampel) tanpa *trim silence*, dan dinormalisasi puncak (*Peak Normalization*) ke rentang `[-1.0, 1.0]`.
2. **Pembagian Data**: *Stratified Train-Test Split* 80:20 (`random_state=42`) menghasilkan 80 berkas latih asli (40 Hiburan, 40 Upacara) dan 20 berkas uji murni (*hold-out*, 10 Hiburan, 10 Upacara) tanpa irisan berkas.
3. **Augmentasi Khusus Data Latih**: Diterapkan hanya pada 80 berkas latih dengan 4 variasi (asli, *Gaussian Noise Injection* dengan mean `0.0` dan amplitudo `0.005`, *Time Stretching* `0.8x`, serta *Time Stretching* `1.2x`), menghasilkan 320 sampel latih dengan pelacakan `file_id` asli untuk pengelompokan validasi silang. Sebanyak 20 berkas uji tidak diaugmentasi.
4. **Ekstraksi Fitur Jalur Paralel (27 Fitur)**:
   - **Jalur MFCC (26 fitur)**: *Pre-emphasis* FIR orde 1 (`alpha=0.95`) lewat konvolusi 1D `[1.0, -0.95]`, `frame_length=882` (40 ms), `hop_length=441` (20 ms, *overlap* 50%), *Hamming window*, `n_fft=882`, `n_mels=26`, `n_mfcc=13`, diagregasi menjadi 13 *mean* dan 13 *std*.
   - **Jalur RMS (1 fitur)**: Dihitung langsung dari sinyal hasil *Peak Normalization* tanpa *pre-emphasis* (`frame_length=882`, `hop_length=441`), diagregasi menjadi 1 nilai *mean* (`rms_mean`).
5. **Pemodelan dan Optimasi**: `Pipeline(RobustScaler + RandomForestClassifier)` dengan `max_features="sqrt"` dan `random_state=42`, dioptimasi melalui `GridSearchCV` (12 kombinasi) dan `10-Fold GroupKFold` berbasis `file_id` asli dengan metrik seleksi `refit="f1_macro"`.

---

## Struktur Repositori

```text
program/
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema gelap aplikasi Streamlit
├── checks/
│   └── check_tahap1.py .. check_tahap10.py  # Skrip validasi bertahap
├── dataset/
│   ├── raw/                        # Audio mentah (diabaikan di Git)
│   └── processed/                  # Berkas fitur final (train_features.csv & test_features.csv)
├── models/
│   └── rf_pipeline.joblib          # Model Pipeline terlatih siap inferensi
├── notebooks/
│   └── eda_gamelan_bali.ipynb      # Notebook Exploratory Data Analysis (9 bagian)
├── results/
│   ├── cv_grid_results.csv         # Hasil lengkap 12 kombinasi GridSearchCV
│   ├── tahap1_check.txt .. tahap10_check.txt  # Bukti validasi bertahap
│   ├── figures/                    # 9 grafik EDA (01 s.d. 09)
│   └── evaluation/
│       ├── evaluation_metrics.json # Ringkasan metrik CV dan Hold-Out Test
│       ├── test_predictions.csv    # Detail prediksi 20 berkas uji
│       ├── classification_report.txt
│       └── figures/                # 6 grafik evaluasi model (01 s.d. 06)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Konstanta global dan path proyek
│   ├── preprocessing.py            # Akuisisi, resampling, normalisasi, dan split
│   ├── augmentation.py             # Augmentasi domain waktu khusus data latih
│   ├── features.py                 # Ekstraksi 27 fitur jalur paralel
│   ├── model.py                    # Pipeline, GroupKFold CV, dan GridSearchCV
│   ├── evaluation.py               # Evaluasi hold-out dan 6 grafik evaluasi
│   └── inference.py                # Modul inferensi audio baru dan validasi input
├── app.py                          # Aplikasi web antarmuka Streamlit
├── CONTEXT.md                      # Acuan spesifikasi teknis penelitian
├── packages.txt                    # Paket sistem Linux (libsndfile1) untuk Streamlit Cloud
├── predict.py                      # Skrip CLI inferensi audio tunggal atau direktori
├── README.md
├── requirements.txt                # Ketergantungan Python (kompatibel Python 3.13 dan 3.14)
└── train.py                        # Skrip utama orkestrasi pelatihan end-to-end
```

---

## Panduan Instalasi dan Penggunaan

Lingkungan terverifikasi menggunakan **Python 3.13.2**.

### 1. Instalasi Pustaka

```bash
pip install -r requirements.txt
```

### 2. Pelatihan Ulang Pipeline End-to-End

Menjalankan seluruh tahapan dari audio mentah di `dataset/raw/` hingga evaluasi dan pembuatan 6 grafik:

```bash
python train.py
```

Untuk pelatihan ulang cepat memanfaatkan cache fitur yang sudah ada di `dataset/processed/`:

```bash
python train.py --use-cached-features
```

### 3. Inferensi via CLI (`predict.py`)

Prediksi satu berkas audio `.wav` atau satu direktori berisi berkas `.wav`:

```bash
python predict.py path/ke/audio.wav
python predict.py path/ke/audio.wav --json
```

### 4. Aplikasi Antarmuka Web Streamlit (`app.py`)

Akses langsung versi daring yang sudah ter-deploy di Streamlit Community Cloud:
[https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/](https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/)

Atau jalankan secara lokal:

```bash
streamlit run app.py
```

### Catatan Deployment Streamlit Cloud

- Aplikasi aktif pada tautan [https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/](https://tugas-pemrosesan-sinyal-digital-kelompok5.streamlit.app/) dengan `packages.txt` (`libsndfile1`) dan `requirements.txt` berbasis batas versi `>=` agar *prebuilt wheel* terpasang cepat pada Python 3.13 maupun Python 3.14.
- Karena direktori `dataset/raw/` tidak disertakan di repositori GitHub (diabaikan melalui `.gitignore`), pengguna pada aplikasi daring dapat langsung menguji model melalui mode **"Unggah Berkas (.wav)"** pada halaman **Klasifikasi Audio**, sedangkan halaman **Evaluasi Model** tetap menampilkan seluruh metrik dan 6 grafik evaluasi dari folder `results/`.
- Berkas `dataset/processed/train_features.csv` dan `dataset/processed/test_features.csv` disertakan sebagai data fitur final sekaligus *fallback* pemuatan model otomatis apabila versi `scikit-learn` server berbeda dari lingkungan pelatihan lokal.

---

## Ringkasan Hasil Eksperimen

**Konfigurasi Hyperparameter Terbaik (Refit `f1_macro`):**
`n_estimators = 300`, `max_depth = None`, `min_samples_leaf = 5`, `max_features = 'sqrt'` (seri di peringkat 1 bersama `max_depth = 10` dan `max_depth = 20`).

| Metrik | 10-Fold GroupKFold CV | Hold-Out Test (n = 20) | Selisih (CV - Hold-Out) |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.8531 | 0.7000 | +0.1531 |
| Precision (Macro) | 0.8703 | 0.7083 | +0.1620 |
| Recall (Macro) | 0.8515 | 0.7000 | +0.1515 |
| F1-Score (Macro) | 0.8484 +/- 0.1132 | 0.6970 | +0.1514 |

**Skor Tambahan:**
- `Train CV F1-Macro`: `0.9990`
- `Gap Train - CV (F1-Macro)`: `+0.1506`
- `Gap Train - Hold-Out (F1-Macro)`: `+0.3020`
- Confusion Matrix Hold-Out Test (n = 20): Hiburan benar 8 dari 10 (Recall 0.8000, Precision 0.6667, F1 0.7273); Upacara benar 6 dari 10 (Recall 0.6000, Precision 0.7500, F1 0.6667).

### Catatan Keterbatasan Penelitian

1. **Indikasi Overfitting dan Varians Data Uji Kecil**: Selisih antara `Train CV F1-Macro` (`0.9990`) dan `Hold-Out F1-Macro` (`0.6970`) sebesar `0.3020` menunjukkan model cenderung menghafal pola data latih. Ukuran himpunan uji yang terbatas (20 berkas, di mana 1 kesalahan klasifikasi berdampak langsung 5,00% terhadap akurasi) juga berkontribusi pada fluktuasi skor.
2. **Kontribusi Fitur RMS Rendah**: Pada analisis *Gini Feature Importances*, fitur `rms_mean` menempati peringkat ke-26 dari 27 fitur dengan nilai *importance* sebesar `0.0110`, jauh di bawah koefisien MFCC teratas seperti `mfcc_std_8` (`0.1558`) dan `mfcc_mean_12` (`0.1296`).
3. **Kesulitan pada Subtipe Upacara Tertentu**: Seluruh kesalahan pada kelas Upacara di himpunan uji terjadi pada subtipe `gonggede` (0/2 benar), `selonding` (0/1 benar), dan `semarapagulingan` (0/1 benar), dengan probabilitas kelas yang umumnya berada dekat ambang keputusan `0.50`.

---

## Bukti Validasi Bertahap

Setiap tahapan implementasi telah diverifikasi melalui skrip pengujian terpisah dengan catatan hasil tersimpan di direktori `results/`:

- `results/tahap1_check.txt` : Validasi struktur direktori, konstanta `src/config.py`, pustaka, dan integritas 100 berkas audio mentah.
- `results/tahap2_check.txt` : Validasi `src/preprocessing.py`, *Stratified Split* 80:20 anti-*data leakage*, dan uji kasus batas.
- `results/tahap3_check.txt` : Validasi `src/augmentation.py`, manifest 320 sampel latih, reprodusibilitas, dan audit amplitudo.
- `results/tahap4_check.txt` : Validasi `src/features.py`, isolasi jalur paralel RMS, serta pembentukan matriks 27 fitur latih dan uji.
- `results/tahap5_check.txt` : Validasi `src/model.py`, audit 10 lipatan `GroupKFold`, 12 kombinasi `GridSearchCV`, dan serialisasi model.
- `results/tahap6_check.txt` : Validasi `src/evaluation.py`, evaluasi hold-out tunggal, validasi matematis, dan 6 grafik evaluasi.
- `results/tahap7_check.txt` : Validasi `train.py` end-to-end dari audio mentah, reprodusibilitas eksak, dan kelengkapan 31 artefak.
- `results/tahap8_check.txt` : Validasi `src/inference.py` dan CLI `predict.py`, paritas 20 berkas uji, serta 5 uji kasus batas.
- `results/tahap9_check.txt` : Validasi `app.py`, unit test `predict_uploaded_bytes`, dan simulasi antarmuka via `AppTest`.
- `results/tahap10_check.txt` : Validasi finalisasi repositori, kesiapan deployment, mode cache `train.py`, dan bebas regresi.
