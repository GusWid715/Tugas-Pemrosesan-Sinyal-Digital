import datetime
import os
import sys
import tempfile
import time
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp yang dapat ditulisi sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path agar modul src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.augmentation import (
    augment_single_audio,
    build_augmented_manifest,
    save_augmented_manifest,
)
from src.config import (
    NOISE_AMP,
    PROCESSED_DIR,
    RESULTS_DIR,
    STRETCH_RATES,
    TARGET_LENGTH,
)
from src.preprocessing import load_and_normalize_audio

# Kumpulkan baris log untuk terminal dan penyimpanan bukti luaran
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


def main():
    # Catat tanggal dan waktu eksekusi validasi Tahap 3
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    expected_aug_types = ["original", "noise"] + [f"stretch_{r}" for r in STRETCH_RATES]
    log("============================================================")
    log("VALIDASI TAHAP 3: AUGMENTASI KHUSUS DATA LATIH")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log(f"Tipe Augmentasi  : {expected_aug_types}")
    log()

    # Muat train_metadata.csv dan test_metadata.csv hasil Tahap 2
    df_train = None
    df_test = None
    try:
        train_csv = PROCESSED_DIR / "train_metadata.csv"
        test_csv = PROCESSED_DIR / "test_metadata.csv"
        assert train_csv.is_file(), f"Berkas tidak ditemukan: {train_csv}"
        assert test_csv.is_file(), f"Berkas tidak ditemukan: {test_csv}"
        df_train = pd.read_csv(train_csv)
        df_test = pd.read_csv(test_csv)
        assert len(df_train) == 80, f"Jumlah train_metadata={len(df_train)}, seharusnya 80"
        assert len(df_test) == 20, f"Jumlah test_metadata={len(df_test)}, seharusnya 20"
    except Exception as err:
        record_fail(f"Gagal memuat metadata Tahap 2: {err}")

    # 1. Uji build_augmented_manifest() dan save_augmented_manifest()
    log("--- 1. Uji Manifest Augmentasi & Anti Data Leakage ---")
    try:
        assert df_train is not None and df_test is not None, "Metadata tidak tersedia"
        df_aug_meta = build_augmented_manifest(df_train)
        expected_cols = [
            "sample_id",
            "file_id",
            "file_name",
            "file_path",
            "class_label",
            "label",
            "subtipe",
            "aug_type",
        ]
        assert list(df_aug_meta.columns) == expected_cols, f"Kolom manifest salah: {list(df_aug_meta.columns)}"
        assert len(df_aug_meta) == 320, f"Total baris manifest={len(df_aug_meta)}, seharusnya 320"
        assert int((df_aug_meta["label"] == 0).sum()) == 160, "Jumlah Hiburan manifest bukan 160"
        assert int((df_aug_meta["label"] == 1).sum()) == 160, "Jumlah Upacara manifest bukan 160"
        assert df_aug_meta["file_id"].nunique() == 80, "Jumlah file_id unik bukan 80"
        assert df_aug_meta["sample_id"].nunique() == 320, "Jumlah sample_id unik bukan 320"

        # Validasi setiap file_id muncul tepat 4 kali dengan keempat aug_type lengkap
        expected_set = set(expected_aug_types)
        for fid, grp in df_aug_meta.groupby("file_id"):
            assert len(grp) == 4, f"{fid} muncul {len(grp)} kali, seharusnya 4"
            assert set(grp["aug_type"]) == expected_set, f"{fid} kekurangan aug_type"

        # Validasi anti data leakage terhadap 20 berkas data uji murni
        overlap_ids = set(df_aug_meta["file_id"]).intersection(set(df_test["file_id"]))
        assert len(overlap_ids) == 0, f"Kebocoran file_id ke data uji: {overlap_ids}"
        assert len(df_test) == 20, "Data uji berubah dari 20 berkas"

        # Simpan manifest ke dataset/processed/train_augmented_metadata.csv dan verifikasi
        manifest_path = save_augmented_manifest(df_aug_meta, processed_dir=PROCESSED_DIR)
        assert manifest_path.is_file(), f"Manifest gagal disimpan: {manifest_path}"
        df_loaded = pd.read_csv(manifest_path)
        assert len(df_loaded) == 320, f"Jumlah baris CSV manifest={len(df_loaded)}"

        log(f"[OK] Total manifest  : {len(df_aug_meta)} baris (Hiburan=160, Upacara=160)")
        log(f"[OK] Grup & ID unik  : file_id unik={df_aug_meta['file_id'].nunique()} (x4 lengkap), sample_id unik={df_aug_meta['sample_id'].nunique()}")
        log(f"[OK] Anti leakage    : irisan file_id latih vs uji={len(overlap_ids)}, uji tetap murni={len(df_test)} file")
        log(f"[OK] CSV tersimpan   : {manifest_path.name} ({len(df_loaded)} baris)")
    except Exception as err:
        record_fail(f"Uji manifest augmentasi gagal: {err}")
    log()

    # 2. Uji reprodusibilitas pada berkas latih pertama (sample_index=0)
    log("--- 2. Uji Reprodusibilitas augment_single_audio() ---")
    try:
        assert df_train is not None, "df_train tidak tersedia"
        first_row = df_train.iloc[0]
        y_first = load_and_normalize_audio(first_row["file_path"])
        run_1 = augment_single_audio(y_first, first_row["file_id"], first_row["label"], sample_index=0)
        run_2 = augment_single_audio(y_first, first_row["file_id"], first_row["label"], sample_index=0)
        assert len(run_1) == 4 and len(run_2) == 4, "Jumlah variasi bukan 4"
        for v1, v2 in zip(run_1, run_2):
            assert v1["sample_id"] == v2["sample_id"], "sample_id tidak identik"
            assert v1["file_id"] == v2["file_id"] == first_row["file_id"], "file_id tidak sesuai"
            assert v1["aug_type"] == v2["aug_type"], "aug_type tidak identik"
            assert np.array_equal(v1["signal"], v2["signal"]), f"Sinyal {v1['aug_type']} tidak identik antar run"
        log(f"[OK] Reprodusibilitas: 4/4 variasi identik 100% (np.array_equal) pada {first_row['file_id']}")
    except Exception as err:
        record_fail(f"Uji reprodusibilitas gagal: {err}")
    log()

    # 3. Uji integritas sinyal dan benchmark waktu pada seluruh 80 berkas latih (streaming)
    log("--- 3. Uji Integritas 320 Sinyal & Benchmark 80 Berkas Latih ---")
    try:
        assert df_train is not None, "df_train tidak tersedia"
        amp_stats = {
            aug: {"min": float("inf"), "max": float("-inf"), "max_abs": 0.0, "lengths": set(), "exceed_unit": 0}
            for aug in expected_aug_types
        }
        noise_rms_diffs = []
        total_signals = 0

        t_start = time.perf_counter()
        for idx, row in df_train.iterrows():
            y_norm = load_and_normalize_audio(row["file_path"])
            variants = augment_single_audio(y_norm, row["file_id"], row["label"], sample_index=idx)
            assert len(variants) == 4, f"Jumlah variasi {row['file_id']} bukan 4"

            var_by_type = {v["aug_type"]: v for v in variants}
            for aug_type, v in var_by_type.items():
                sig = v["signal"]
                total_signals += 1
                assert sig.ndim == 1, f"{v['sample_id']}: ndim={sig.ndim}"
                assert sig.dtype == np.float32, f"{v['sample_id']}: dtype={sig.dtype}"
                assert not np.isnan(sig).any(), f"{v['sample_id']}: mengandung NaN"
                assert not np.isinf(sig).any(), f"{v['sample_id']}: mengandung Inf"
                assert v["file_id"] == row["file_id"], f"{v['sample_id']}: file_id berubah"

                # Validasi panjang sinyal sesuai tipe augmentasi
                sig_len = len(sig)
                if aug_type in ("original", "noise"):
                    assert sig_len == TARGET_LENGTH, f"{v['sample_id']}: len={sig_len} != {TARGET_LENGTH}"
                else:
                    rate = float(aug_type.replace("stretch_", ""))
                    expected_len = TARGET_LENGTH / rate
                    tol = 0.01 * expected_len
                    if rate < 1.0:
                        assert sig_len > TARGET_LENGTH, f"{v['sample_id']}: stretch {rate} tidak lebih panjang"
                    else:
                        assert sig_len < TARGET_LENGTH, f"{v['sample_id']}: stretch {rate} tidak lebih pendek"
                    assert abs(sig_len - expected_len) <= tol, f"{v['sample_id']}: len={sig_len} di luar toleransi 1% dari {expected_len:.1f}"

                # Catat statistik amplitudo global per aug_type
                s_min = float(np.min(sig))
                s_max = float(np.max(sig))
                s_abs = float(np.max(np.abs(sig)))
                st = amp_stats[aug_type]
                st["min"] = min(st["min"], s_min)
                st["max"] = max(st["max"], s_max)
                st["max_abs"] = max(st["max_abs"], s_abs)
                st["lengths"].add(sig_len)
                if s_abs > 1.0:
                    st["exceed_unit"] += 1

            # Validasi sinyal noise berbeda nyata dari original dan hitung RMS selisihnya
            sig_orig = var_by_type["original"]["signal"]
            sig_noise = var_by_type["noise"]["signal"]
            assert not np.array_equal(sig_orig, sig_noise), f"{row['file_id']}: noise identik dengan original"
            rms_diff = float(np.sqrt(np.mean((sig_noise - sig_orig) ** 2)))
            noise_rms_diffs.append(rms_diff)

        elapsed_sec = time.perf_counter() - t_start
        mean_rms_diff = float(np.mean(noise_rms_diffs))
        assert np.isclose(mean_rms_diff, NOISE_AMP, rtol=0.05), f"Rata-rata RMS derau={mean_rms_diff:.6f} jauh dari {NOISE_AMP}"

        log(f"[OK] Total sinyal teruji : {total_signals} variasi (0 NaN, 0 Inf, 1D float32)")
        log(f"[OK] Waktu augmentasi    : {elapsed_sec:.2f} detik total ({elapsed_sec / len(df_train):.4f} dtk/file)")
        log(f"[OK] Rata-rata RMS derau : {mean_rms_diff:.6f} (target NOISE_AMP={NOISE_AMP})")
        log()
        log("Audit Panjang & Rentang Amplitudo Global per Tipe Augmentasi:")
        for aug_type in expected_aug_types:
            st = amp_stats[aug_type]
            lens_sorted = sorted(st["lengths"])
            len_str = f"{lens_sorted[0]}" if len(lens_sorted) == 1 else f"{lens_sorted[0]}..{lens_sorted[-1]}"
            log(
                f"  - {aug_type:<12}: len={len_str:<13} | min={st['min']:+.6f} | max={st['max']:+.6f} "
                f"| max_abs={st['max_abs']:.6f} | >1.0: {st['exceed_unit']}/80 file"
            )
    except Exception as err:
        record_fail(f"Uji integritas 320 sinyal gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 3
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 3: PASS")
    else:
        log("STATUS TAHAP 3: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap3_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap3_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
