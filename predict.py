import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# Arahkan cache JIT Numba ke direktori temp sebelum impor librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

from src.config import MODELS_DIR
from src.inference import predict_audio, predict_batch


# Parse argumen CLI untuk inferensi berkas tunggal atau direktori
def parse_args():
    parser = argparse.ArgumentParser(description="CLI Inferensi Klasifikasi Fungsionalitas Gamelan Bali")
    parser.add_argument("audio_path", help="Path menuju 1 berkas .wav atau 1 direktori berisi berkas .wav")
    parser.add_argument(
        "--model",
        default=str(MODELS_DIR / "rf_pipeline.joblib"),
        help="Path opsional menuju berkas model pipeline (.joblib)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Cetak hasil inferensi dalam format JSON rapi",
    )
    return parser.parse_args()


# Cetak ringkasan hasil prediksi satu berkas audio dengan format rapi
def print_single_summary(res):
    print("============================================================")
    print("HASIL INFERENSI KLASIFIKASI GAMELAN BALI")
    print("============================================================")
    print(f"Nama Berkas       : {res['file_name']}")
    print(f"Sample Rate Asli  : {res['orig_sr']} Hz")
    print(f"Durasi Audio      : {res['duration_sec']:.4f} detik")
    print(f"Prediksi Kelas    : {res['pred_class']} (label={res['pred_label']})")
    print(f"Prob. Hiburan     : {res['prob_hiburan']:.4f} ({res['prob_hiburan'] * 100:.2f}%)")
    print(f"Prob. Upacara     : {res['prob_upacara']:.4f} ({res['prob_upacara'] * 100:.2f}%)")
    print(f"Confidence        : {res['confidence']:.4f}")
    print(f"Margin            : {res['margin']:.4f}")
    print(f"Waktu Inferensi   : {res['inference_time_sec']:.4f} detik")
    if res["warnings"]:
        print("Peringatan        :")
        for w in res["warnings"]:
            print(f"  - {w}")
    print("============================================================")


# Titik masuk utama CLI predict.py
def main():
    args = parse_args()
    target = Path(args.audio_path)
    model_path = Path(args.model)

    try:
        if target.is_dir():
            wav_files = sorted(target.glob("*.wav"))
            if not wav_files:
                raise FileNotFoundError(f"Tidak ditemukan berkas .wav di direktori: {target}")
            df_res = predict_batch(wav_files, model_path=model_path)
            if args.json:
                print(json.dumps(df_res.to_dict(orient="records"), indent=2))
            else:
                cols = ["file_name", "pred_class", "prob_hiburan", "prob_upacara", "margin", "inference_time_sec"]
                df_disp = df_res[cols].copy()
                for c in ["prob_hiburan", "prob_upacara", "margin"]:
                    df_disp[c] = df_disp[c].round(4)
                print(df_disp.to_string(index=False))
        else:
            res = predict_audio(target, model_path=model_path)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print_single_summary(res)
    except (FileNotFoundError, ValueError) as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
