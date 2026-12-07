import datetime
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import matplotlib

# Gunakan backend non-interaktif untuk pengujian grafik diagnostik
matplotlib.use("Agg")
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path agar modul app dan src dapat diimpor
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from app import create_probability_chart, create_signal_diagnostic_chart
from src.config import EVAL_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, RESULTS_DIR

# Kumpulkan baris log untuk terminal dan penyimpanan bukti luaran
lines = []
failures = []


def log(msg=""):
    lines.append(msg)


def record_fail(reason):
    failures.append(reason)
    log(f"[FAIL] {reason}")


# Pindai komentar nyata di berkas Python untuk mendeteksi komentar TODO
def find_todo_comments(py_path):
    hits = []
    source_text = py_path.read_text(encoding="utf-8")
    for tok in tokenize.generate_tokens(io.StringIO(source_text).readline):
        if tok.type == tokenize.COMMENT:
            comment_body = tok.string.lstrip("#").strip().upper()
            if comment_body.startswith("TODO"):
                hits.append(f"{py_path.relative_to(PROJECT_ROOT)}:{tok.start[0]}")
    return hits


def main():
    # Catat tanggal, waktu eksekusi, dan versi Python aktif
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log("============================================================")
    log("VALIDASI TAHAP 10 (FINAL): REPOSITORI & DEPLOYMENT READINESS")
    log("============================================================")
    log(f"Waktu Eksekusi   : {now_str}")
    log(f"Versi Python     : {sys.version.split()[0]}")
    log()

    # 1. Verifikasi berkas repositori dan kesiapan deployment
    log("--- 1. Verifikasi Berkas Repositori & Deployment ---")
    try:
        required_repo_files = [
            "README.md",
            "packages.txt",
            "requirements.txt",
            ".gitignore",
            ".streamlit/config.toml",
            "CONTEXT.md",
            "app.py",
            "train.py",
            "predict.py",
        ]
        for rel_path in required_repo_files:
            full_path = PROJECT_ROOT / rel_path
            assert full_path.is_file() and full_path.stat().st_size > 0, f"Berkas hilang/kosong: {rel_path}"

        # Validasi isi README.md sesuai identitas, aturan tanpa em-dash, dan angka faktual
        readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for token in ["Pemrosesan Sinyal Digital", "Kelompok 5", "2308561097", "2308561038", "2308561143", "0.8484", "0.7000"]:
            assert token in readme_text, f"README.md tidak memuat '{token}'"
        assert "\u2014" not in readme_text, "README.md masih mengandung karakter em-dash"

        # Validasi packages.txt, requirements.txt, dan .gitignore
        pkg_lines = [ln.strip() for ln in (PROJECT_ROOT / "packages.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert "libsndfile1" in pkg_lines, "packages.txt tidak memuat libsndfile1"

        req_lines = [ln.strip() for ln in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(ln.startswith("scikit-learn") and "1.7.0" in ln for ln in req_lines), "requirements.txt tidak memuat batas scikit-learn 1.7.0"
        assert any(ln.startswith("streamlit") and "1.65.0" in ln for ln in req_lines), "requirements.txt tidak memuat batas streamlit 1.65.0"

        gi_lines = [ln.strip() for ln in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        assert "dataset/raw/" in gi_lines, ".gitignore tidak mengabaikan dataset/raw/"
        assert "models/rf_pipeline.joblib" not in gi_lines, ".gitignore tidak boleh mengabaikan models/rf_pipeline.joblib"
        assert "models/*.joblib" not in gi_lines, ".gitignore tidak boleh mengabaikan models/*.joblib"

        log(f"[OK] Berkas repo     : seluruh {len(required_repo_files)} berkas inti tersedia (>0 bytes)")
        log("[OK] Validasi README : identitas Kelompok 5 & 3 NIM lengkap, 0 em-dash, metrik 0.8484 & 0.7000 tepat")
        log("[OK] Deployment cfg  : packages.txt (libsndfile1), requirements.txt terkunci, .gitignore aman")
    except Exception as err:
        record_fail(f"Verifikasi berkas repositori/deployment gagal: {err}")
    log()

    # 2. Uji cabang eksekusi train.py --use-cached-features
    log("--- 2. Uji Cabang train.py --use-cached-features ---")
    try:
        t0 = time.perf_counter()
        proc_cache = subprocess.run(
            [sys.executable, "train.py", "--use-cached-features"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        cache_sec = time.perf_counter() - t0
        assert proc_cache.returncode == 0, f"train.py --use-cached-features gagal: {proc_cache.stderr.strip()}"
        assert "cache CSV" in proc_cache.stdout, "Mode cache CSV tidak terkonfirmasi pada stdout"

        cv_df = pd.read_csv(RESULTS_DIR / "cv_grid_results.csv")
        metrics = json.loads((EVAL_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
        top_cv_f1 = float(cv_df.sort_values("rank_test_f1_macro", kind="mergesort").iloc[0]["mean_test_f1_macro"])
        ho_acc = float(metrics["holdout"]["accuracy"])
        ho_f1 = float(metrics["holdout"]["f1_macro"])
        assert np.isclose(top_cv_f1, 0.848372, atol=1e-4), f"CV F1-Macro berubah: {top_cv_f1}"
        assert np.isclose(ho_acc, 0.7000, atol=1e-12), f"Hold-Out Accuracy berubah: {ho_acc}"
        assert np.isclose(ho_f1, 0.696970, atol=1e-4), f"Hold-Out F1-Macro berubah: {ho_f1}"

        log(f"[OK] Mode cache      : returncode=0, durasi={cache_sec:.2f} detik")
        log(f"[OK] Paritas metrik  : CV F1={top_cv_f1:.6f}, Hold-Out Acc={ho_acc:.4f}, Hold-Out F1={ho_f1:.6f}")
    except Exception as err:
        record_fail(f"Uji train.py --use-cached-features gagal: {err}")
    log()

    # 3. Uji grafik diagnostik app.py dan uji bebas regresi Tahap 1 serta Tahap 9
    log("--- 3. Uji Grafik Diagnostik app.py & Uji Bebas Regresi ---")
    try:
        df_test_meta = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")
        first_row = df_test_meta.iloc[0]
        portable_wav = RAW_DIR / str(first_row["class_label"]) / str(first_row["file_name"])
        assert portable_wav.exists(), f"Path portabel tidak ditemukan: {portable_wav}"

        fig_prob = create_probability_chart(0.2715, 0.7285)
        assert isinstance(fig_prob, matplotlib.figure.Figure), "create_probability_chart tidak mengembalikan Figure"
        plt.close(fig_prob)

        fig_diag = create_signal_diagnostic_chart(portable_wav)
        assert isinstance(fig_diag, matplotlib.figure.Figure), "create_signal_diagnostic_chart tidak mengembalikan Figure"
        plt.close(fig_diag)
        log(f"[OK] Grafik app.py   : create_probability_chart & create_signal_diagnostic_chart valid ({portable_wav.name})")

        # Jalankan ulang check_tahap1.py dan check_tahap9.py untuk verifikasi 0 regresi
        p1 = subprocess.run([sys.executable, "checks/check_tahap1.py"], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0 and "STATUS TAHAP 1: PASS" in p1.stdout, f"Regresi Tahap 1: {p1.stdout[-300:]}"
        p9 = subprocess.run([sys.executable, "checks/check_tahap9.py"], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        assert p9.returncode == 0 and "STATUS TAHAP 9: PASS" in p9.stdout, f"Regresi Tahap 9: {p9.stdout[-300:]}"
        log("[OK] Uji regresi     : check_tahap1.py (28 konstanta) = PASS, check_tahap9.py (UI portabel) = PASS")
    except Exception as err:
        record_fail(f"Uji grafik diagnostik / regresi gagal: {err}")
    log()

    # 4. Audit kebersihan kode seluruh proyek dan status git
    log("--- 4. Audit Kebersihan Kode & Status Git ---")
    try:
        all_py_files = (
            sorted((PROJECT_ROOT / "src").glob("*.py"))
            + sorted((PROJECT_ROOT / "checks").glob("*.py"))
            + [PROJECT_ROOT / "train.py", PROJECT_ROOT / "predict.py", PROJECT_ROOT / "app.py"]
        )
        todo_found = []
        for py_file in all_py_files:
            todo_found.extend(find_todo_comments(py_file))
        assert len(todo_found) == 0, f"Komentar TODO ditemukan pada: {todo_found}"
        log(f"[OK] Bebas TODO      : {len(all_py_files)} berkas .py (src/, checks/, root) bersih dari komentar TODO")

        if shutil.which("git") and (PROJECT_ROOT / ".git").exists():
            git_proc = subprocess.run(["git", "status", "--short"], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
            short_out = git_proc.stdout.strip()
            log("[INFO] Ringkasan git status --short:")
            log(short_out if short_out else "  (working tree clean)")
        else:
            log("[INFO] Direktori belum diinisialisasi git (jalankan git init saat siap push)")
    except Exception as err:
        record_fail(f"Audit kebersihan akhir gagal: {err}")
    log()

    # Ringkasan status akhir Tahap 10
    log("============================================================")
    if not failures:
        log("STATUS TAHAP 10: PASS")
    else:
        log("STATUS TAHAP 10: FAIL")
        log("Penyebab kegagalan:")
        for idx, reason in enumerate(failures, start=1):
            log(f"  {idx}. {reason}")
    log("============================================================")

    # Simpan luaran ke results/tahap10_check.txt dan cetak ke terminal
    output_text = "\n".join(lines) + "\n"
    out_path = RESULTS_DIR / "tahap10_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
