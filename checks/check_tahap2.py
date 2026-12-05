import datetime
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import PROCESSED_DIR, RESULTS_DIR, SR_TARGET, TARGET_LENGTH
from src.preprocessing import (
    LABEL_MAP,
    load_and_normalize_audio,
    normalize_peak,
    save_split_metadata,
    scan_dataset,
    split_dataset,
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
    # Catat tanggal dan waktu eksekusi validasi Tahap 2
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 2: PREPROCESSING & STRATIFIED SPLIT")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log(f"LABEL_MAP        : {LABEL_MAP}")
    log()

    # 1. Uji scan_dataset()
    log("--- 1. Uji scan_dataset() ---")
    df_meta = None
    try:
        df_meta = scan_dataset()
        expected_cols = [
            "file_id",
            "file_name",
            "file_path",
            "class_label",
            "label",
            "subtipe",
            "orig_sr",
            "duration_sec",
        ]
        assert list(df_meta.columns) == expected_cols, f"Kolom tidak sesuai: {list(df_meta.columns)}"
        assert len(df_meta) == 100, f"Total baris={len(df_meta)}, seharusnya 100"
        assert int((df_meta["label"] == 0).sum()) == 50, "Jumlah Hiburan (label 0) bukan 50"
        assert int((df_meta["label"] == 1).sum()) == 50, "Jumlah Upacara (label 1) bukan 50"
        assert int(df_meta.isna().sum().sum()) == 0, "Ditemukan nilai NaN pada metadata"
        assert df_meta["file_id"].nunique() == 100, "Jumlah file_id unik bukan 100"
        log(f"[OK] Total berkas    : {len(df_meta)} (Hiburan=50, Upacara=50)")
        log(f"[OK] Missing values  : {int(df_meta.isna().sum().sum())}")
        log(f"[OK] file_id unik    : {df_meta['file_id'].nunique()}")
    except Exception as err:
        record_fail(f"Uji scan_dataset() gagal: {err}")
    log()

    # 2. Uji split_dataset() dan save_split_metadata()
    log("--- 2. Uji split_dataset() & save_split_metadata() ---")
    try:
        assert df_meta is not None, "df_meta tidak tersedia"
        df_train, df_test = split_dataset(df_meta)
        assert len(df_train) == 80, f"Jumlah latih={len(df_train)}, seharusnya 80"
        assert len(df_test) == 20, f"Jumlah uji={len(df_test)}, seharusnya 20"
        assert int((df_train["label"] == 0).sum()) == 40, "Latih Hiburan bukan 40"
        assert int((df_train["label"] == 1).sum()) == 40, "Latih Upacara bukan 40"
        assert int((df_test["label"] == 0).sum()) == 10, "Uji Hiburan bukan 10"
        assert int((df_test["label"] == 1).sum()) == 10, "Uji Upacara bukan 10"

        # Validasi anti data leakage (irisan file_id dan file_path wajib 0)
        id_overlap = set(df_train["file_id"]).intersection(set(df_test["file_id"]))
        path_overlap = set(df_train["file_path"]).intersection(set(df_test["file_path"]))
        assert len(id_overlap) == 0, f"Terjadi kebocoran file_id: {id_overlap}"
        assert len(path_overlap) == 0, f"Terjadi kebocoran file_path: {path_overlap}"

        # Validasi reprodusibilitas pemanggilan ulang split_dataset()
        df_train_2, df_test_2 = split_dataset(df_meta)
        assert df_train["file_id"].tolist() == df_train_2["file_id"].tolist(), "Urutan file_id latih tidak deterministik"
        assert df_test["file_id"].tolist() == df_test_2["file_id"].tolist(), "Urutan file_id uji tidak deterministik"

        # Simpan ke dataset/processed/ dan verifikasi jumlah baris dari file CSV tersimpan
        train_csv, test_csv = save_split_metadata(df_train, df_test, processed_dir=PROCESSED_DIR)
        assert train_csv.is_file(), f"File tidak terbentuk: {train_csv}"
        assert test_csv.is_file(), f"File tidak terbentuk: {test_csv}"
        df_train_loaded = pd.read_csv(train_csv)
        df_test_loaded = pd.read_csv(test_csv)
        assert len(df_train_loaded) == 80, f"Baris train_metadata.csv={len(df_train_loaded)}"
        assert len(df_test_loaded) == 20, f"Baris test_metadata.csv={len(df_test_loaded)}"

        log("[OK] Rasio split     : Latih=80 (40 Hiburan, 40 Upacara) | Uji=20 (10 Hiburan, 10 Upacara)")
        log(f"[OK] Anti leakage    : irisan file_id={len(id_overlap)}, irisan file_path={len(path_overlap)}")
        log("[OK] Reprodusibilitas: urutan file_id identik 100% pada 2 pemanggilan")
        log(f"[OK] CSV tersimpan   : {train_csv.name} ({len(df_train_loaded)} baris), {test_csv.name} ({len(df_test_loaded)} baris)")

        # Susun tabel audit distribusi subtipe pada data latih vs data uji
        train_sub = df_train.groupby(["class_label", "subtipe"]).size().rename("latih")
        test_sub = df_test.groupby(["class_label", "subtipe"]).size().rename("uji")
        audit_df = pd.concat([train_sub, test_sub], axis=1).fillna(0).astype(int)
        audit_df["total"] = audit_df["latih"] + audit_df["uji"]
        log()
        log("Tabel Distribusi Subtipe (Latih vs Uji):")
        log(audit_df.to_string())
    except Exception as err:
        record_fail(f"Uji split_dataset() gagal: {err}")
    log()

    # 3. Uji load_and_normalize_audio() pada seluruh 100 berkas asli
    log("--- 3. Uji load_and_normalize_audio() pada 100 Berkas Asli ---")
    try:
        assert df_meta is not None, "df_meta tidak tersedia"
        t_start = time.perf_counter()
        global_min = float("inf")
        global_max = float("-inf")
        lengths_seen = set()

        for _, row in df_meta.iterrows():
            y = load_and_normalize_audio(row["file_path"])
            assert y.ndim == 1, f"{row['file_name']}: ndim={y.ndim}"
            assert y.dtype == np.float32, f"{row['file_name']}: dtype={y.dtype}"
            assert len(y) == TARGET_LENGTH, f"{row['file_name']}: len={len(y)}"
            assert not np.isnan(y).any(), f"{row['file_name']}: mengandung NaN"
            assert not np.isinf(y).any(), f"{row['file_name']}: mengandung Inf"
            y_min = float(np.min(y))
            y_max = float(np.max(y))
            y_peak = float(np.max(np.abs(y)))
            assert y_min >= -1.0, f"{row['file_name']}: min={y_min} < -1.0"
            assert y_max <= 1.0, f"{row['file_name']}: max={y_max} > 1.0"
            assert np.isclose(y_peak, 1.0, atol=1e-5), f"{row['file_name']}: peak={y_peak}"
            global_min = min(global_min, y_min)
            global_max = max(global_max, y_max)
            lengths_seen.add(len(y))

        elapsed_sec = time.perf_counter() - t_start
        log(f"[OK] Total berkas teruji : {len(df_meta)} file (0 NaN, 0 Inf, float32, mono)")
        log(f"[OK] Waktu proses 100wav : {elapsed_sec:.2f} detik ({elapsed_sec / len(df_meta):.4f} dtk/file)")
        log(f"[OK] Panjang sinyal unik : {sorted(lengths_seen)} (target={TARGET_LENGTH})")
        log(f"[OK] Amplitudo global    : min={global_min:.6f}, max={global_max:.6f}")
    except Exception as err:
        record_fail(f"Uji load_and_normalize_audio() gagal: {err}")
    log()

    # 4. Uji kasus batas (edge-case unit tests)
    log("--- 4. Uji Kasus Batas (Edge-Case Unit Tests) ---")
    try:
        # Uji proteksi pembagian nol pada sinyal senyap total
        silent_sig = np.zeros(100, dtype=np.float32)
        silent_out = normalize_peak(silent_sig)
        assert silent_out.dtype == np.float32, "Tipe output sinyal senyap bukan float32"
        assert not np.isnan(silent_out).any(), "Sinyal senyap menghasilkan NaN"
        assert np.all(silent_out == 0.0), "Sinyal senyap berubah menjadi non-nol"
        log("[OK] Edge-case sinyal senyap : 0 NaN, seluruh sampel tetap 0.0 (float32)")

        # Uji simulasi sinyal pendek 1 detik via berkas .wav sementara
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)
            t_vec = np.linspace(0.0, 1.0, SR_TARGET, endpoint=False, dtype=np.float32)
            short_tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_vec)).astype(np.float32)
            sf.write(str(tmp_path), short_tone, SR_TARGET)

            y_padded = load_and_normalize_audio(tmp_path)
            assert y_padded.ndim == 1, f"ndim sinyal pendek={y_padded.ndim}"
            assert y_padded.dtype == np.float32, f"dtype sinyal pendek={y_padded.dtype}"
            assert len(y_padded) == TARGET_LENGTH, f"len sinyal pendek={len(y_padded)}"
            assert not np.isnan(y_padded).any(), "Sinyal pendek mengandung NaN"
            assert np.all(y_padded[SR_TARGET:] == 0.0), "Zero-padding bagian kanan tidak bernilai 0.0"
            assert np.isclose(float(np.max(np.abs(y_padded))), 1.0, atol=1e-5), "Peak sinyal pendek tidak 1.0"
            log(f"[OK] Edge-case sinyal 1 dtk  : len={len(y_padded)}, zero-padding kanan valid, peak=1.0")
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
        assert tmp_path is not None and not tmp_path.exists(), "Berkas .wav sementara gagal dihapus"
        log("[OK] Pembersihan file temp   : berkas .wav sementara telah dihapus")
    except Exception as err:
        record_fail(f"Uji kasus batas gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 2
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 2: PASS")
    else:
        log("STATUS TAHAP 2: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap2_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap2_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
