import datetime
import importlib
import sys
from pathlib import Path

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

# Kumpulkan baris log untuk ditampilkan ke terminal dan disimpan ke file
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


def main():
    # Catat waktu eksekusi dan versi Python aktif
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 1: STRUKTUR, KONFIGURASI, DAN LINGKUNGAN")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log(f"Python Executable: {sys.executable}")
    log()

    # Cek impor dan versi seluruh pustaka wajib
    log("--- 1. Verifikasi Pustaka Wajib ---")
    required_libs = [
        "numpy",
        "pandas",
        "scipy",
        "librosa",
        "soundfile",
        "matplotlib",
        "sklearn",
        "joblib",
    ]
    for mod_name in required_libs:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            log(f"[OK] {mod_name:<12}: {ver}")
        except Exception as err:
            record_fail(f"Gagal impor pustaka '{mod_name}': {err}")
    log()

    # Cek keberadaan seluruh direktori wajib
    log("--- 2. Verifikasi Struktur Direktori ---")
    required_dirs = [
        "dataset/raw/Hiburan",
        "dataset/raw/Upacara",
        "dataset/processed",
        "notebooks",
        "src",
        "checks",
        "models",
        "results/figures",
    ]
    for rel_dir in required_dirs:
        full_dir = PROJECT_ROOT_DIR / rel_dir
        if full_dir.is_dir():
            log(f"[OK] Direktori tersedia : {rel_dir}/")
        else:
            record_fail(f"Direktori tidak ditemukan: {rel_dir}/")
    log()

    # Cek keberadaan seluruh file kerangka dan konfigurasi wajib
    log("--- 3. Verifikasi File Wajib & Kerangka Modul ---")
    required_files = [
        "CONTEXT.md",
        "src/config.py",
        "notebooks/eda_gamelan_bali.ipynb",
        "requirements.txt",
        ".gitignore",
        "src/__init__.py",
        "src/preprocessing.py",
        "src/augmentation.py",
        "src/features.py",
        "src/model.py",
        "src/evaluation.py",
        "train.py",
    ]
    for rel_file in required_files:
        full_file = PROJECT_ROOT_DIR / rel_file
        if full_file.is_file():
            log(f"[OK] File tersedia      : {rel_file}")
        else:
            record_fail(f"File tidak ditemukan: {rel_file}")
    log()

    # Impor dan validasi seluruh konstanta baku di src.config tanpa duplikasi
    log("--- 4. Verifikasi Konstanta src/config.py ---")
    try:
        import src.config as cfg

        expected_constants = {
            "PROJECT_ROOT": PROJECT_ROOT_DIR,
            "RAW_DIR": PROJECT_ROOT_DIR / "dataset" / "raw",
            "PROCESSED_DIR": PROJECT_ROOT_DIR / "dataset" / "processed",
            "MODELS_DIR": PROJECT_ROOT_DIR / "models",
            "RESULTS_DIR": PROJECT_ROOT_DIR / "results",
            "FIGURES_DIR": PROJECT_ROOT_DIR / "results" / "figures",
            "EVAL_DIR": PROJECT_ROOT_DIR / "results" / "evaluation",
            "EVAL_FIGURES_DIR": PROJECT_ROOT_DIR / "results" / "evaluation" / "figures",
            "RANDOM_STATE": 42,
            "CLASSES": ["Hiburan", "Upacara"],
            "TEST_SIZE": 0.2,
            "SR_TARGET": 22050,
            "DURASI": 30.0,
            "TARGET_LENGTH": 661500,
            "PRE_EMPHASIS_COEF": 0.95,
            "FRAME_LENGTH": 882,
            "N_FFT": 882,
            "HOP_LENGTH": 441,
            "WINDOW_TYPE": "hamming",
            "N_MELS": 26,
            "N_MFCC": 13,
            "GAUSSIAN_NOISE_MEAN": 0.0,
            "NOISE_AMP": 0.005,
            "STRETCH_RATES": [0.8, 1.2],
            "CV_FOLDS": 10,
            "RF_MAX_FEATURES": "sqrt",
            "CV_SCORING": "f1_macro",
            "RF_PARAM_GRID": {
                "rf__n_estimators": [100, 300],
                "rf__max_depth": [None, 10, 20],
                "rf__min_samples_leaf": [1, 5],
            },
        }

        # Validasi setiap nilai konstanta dengan assert
        for name, expected_val in expected_constants.items():
            assert hasattr(cfg, name), f"Konstanta '{name}' tidak ada di src.config"
            actual_val = getattr(cfg, name)
            assert actual_val == expected_val, f"Nilai '{name}'={actual_val} tidak sesuai harapan {expected_val}"

        # Validasi tidak ada konstanta duplikat atau tambahan di luar daftar baku
        actual_upper = {k for k in vars(cfg).keys() if k.isupper()}
        expected_upper = set(expected_constants.keys())
        extra_consts = actual_upper - expected_upper
        missing_consts = expected_upper - actual_upper
        assert not extra_consts, f"Ditemukan konstanta duplikat/tambahan: {sorted(extra_consts)}"
        assert not missing_consts, f"Konstanta baku hilang: {sorted(missing_consts)}"

        # Validasi seluruh simbol yang diimpor oleh notebooks/eda_gamelan_bali.ipynb
        eda_symbols = [
            "CLASSES",
            "DURASI",
            "FIGURES_DIR",
            "FRAME_LENGTH",
            "GAUSSIAN_NOISE_MEAN",
            "HOP_LENGTH",
            "N_FFT",
            "N_MELS",
            "N_MFCC",
            "NOISE_AMP",
            "PRE_EMPHASIS_COEF",
            "RANDOM_STATE",
            "RAW_DIR",
            "SR_TARGET",
            "STRETCH_RATES",
            "TARGET_LENGTH",
            "WINDOW_TYPE",
        ]
        for sym in eda_symbols:
            assert hasattr(cfg, sym), f"Simbol EDA '{sym}' tidak ditemukan di src.config"

        log(f"[OK] Seluruh {len(expected_constants)} konstanta baku tervalidasi tepat (0 duplikat).")
        log(f"[OK] Seluruh {len(eda_symbols)} simbol impor notebook EDA cocok 100%.")
    except AssertionError as err:
        record_fail(f"Validasi src.config gagal: {err}")
    except Exception as err:
        record_fail(f"Error saat memuat src.config: {err}")
    log()

    # Pindai cepat seluruh berkas .wav di dataset/raw menggunakan soundfile.info
    log("--- 5. Verifikasi Integritas Dataset Audio Mentah ---")
    try:
        import soundfile as sf
        from src.config import CLASSES, DURASI, RAW_DIR

        total_files = 0
        corrupted = []
        short_files = []
        sr_counts = {}
        min_dur = float("inf")
        max_dur = 0.0

        for cls_name in CLASSES:
            cls_dir = RAW_DIR / cls_name
            wav_files = sorted(cls_dir.glob("*.wav"))
            cls_count = len(wav_files)
            total_files += cls_count
            if cls_count == 50:
                log(f"[OK] Kelas {cls_name:<8}: {cls_count} berkas .wav")
            else:
                record_fail(f"Jumlah berkas kelas {cls_name} adalah {cls_count}, seharusnya 50")

            for wav_path in wav_files:
                try:
                    info = sf.info(str(wav_path))
                    min_dur = min(min_dur, info.duration)
                    max_dur = max(max_dur, info.duration)
                    sr_counts[info.samplerate] = sr_counts.get(info.samplerate, 0) + 1
                    if info.duration < DURASI:
                        short_files.append((wav_path.name, round(info.duration, 4)))
                except Exception as err:
                    corrupted.append((wav_path.name, str(err)))

        if total_files == 100:
            log(f"[OK] Total berkas   : {total_files} berkas .wav")
        else:
            record_fail(f"Total berkas adalah {total_files}, seharusnya 100")

        if len(corrupted) == 0:
            log("[OK] Berkas rusak   : 0 file")
        else:
            record_fail(f"Ditemukan {len(corrupted)} berkas rusak: {corrupted[:5]}")

        if len(short_files) == 0:
            log(f"[OK] Durasi < {DURASI}s : 0 file (rentang: {min_dur:.4f}s - {max_dur:.4f}s)")
        else:
            record_fail(f"Ditemukan {len(short_files)} berkas berdurasi < {DURASI}s: {short_files[:5]}")

        log(f"[INFO] Sample rate  : {dict(sorted(sr_counts.items()))}")
    except Exception as err:
        record_fail(f"Gagal memindai dataset audio: {err}")
    log()

    # Ringkasan status akhir Tahap 1
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 1: PASS")
    else:
        log("STATUS TAHAP 1: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap1_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = PROJECT_ROOT_DIR / "results" / "tahap1_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
