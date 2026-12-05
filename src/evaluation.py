import json
from pathlib import Path

import matplotlib

# Gunakan backend non-interaktif sebelum mengimpor pyplot agar aman di terminal
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.config import (
    CLASSES,
    CV_FOLDS,
    EVAL_DIR,
    EVAL_FIGURES_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from src.features import get_feature_names


# Muat matriks 27 fitur dan label untuk 20 data uji murni
def load_test_features(processed_dir=PROCESSED_DIR):
    test_csv = Path(processed_dir) / "test_features.csv"
    df_test_feat = pd.read_csv(test_csv)
    feature_names = get_feature_names()
    X_test = df_test_feat[feature_names].copy()
    y_test = df_test_feat["label"].to_numpy(dtype=np.int64)
    return X_test, y_test, df_test_feat


# Jalankan evaluasi hold-out satu kali dan bandingkan dengan skor terbaik CV
def evaluate_holdout(
    pipeline,
    X_test,
    y_test,
    df_test_feat,
    cv_results_path=RESULTS_DIR / "cv_grid_results.csv",
):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    # Hitung Confusion Matrix serta metrik keseluruhan dan per kelas
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    per_class = {}
    for idx, cls_name in enumerate(CLASSES):
        per_class[cls_name] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1_score": float(f1_cls[idx]),
            "support": int(sup_cls[idx]),
        }

    report_str = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASSES,
        digits=4,
        zero_division=0,
    )

    # Muat baris peringkat 1 dari hasil GridSearchCV untuk analisis generalisasi
    df_cv = pd.read_csv(cv_results_path)
    top_cv = df_cv.sort_values("rank_test_f1_macro", ascending=True, kind="mergesort").iloc[0]
    cv_train_f1 = float(top_cv["mean_train_f1_macro"])
    cv_val_f1 = float(top_cv["mean_test_f1_macro"])
    cv_val_f1_std = float(top_cv["std_test_f1_macro"])
    cv_val_acc = float(top_cv["mean_test_accuracy"])
    cv_val_prec = float(top_cv["mean_test_precision_macro"])
    cv_val_rec = float(top_cv["mean_test_recall_macro"])

    # Susun kamus metrik lengkap yang siap diserialisasi ke JSON
    metrics_dict = {
        "n_test_samples": int(len(y_test)),
        "classes": list(CLASSES),
        "confusion_matrix": cm.tolist(),
        "cm_components": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "holdout": {
            "accuracy": acc,
            "precision_macro": prec_macro,
            "recall_macro": rec_macro,
            "f1_macro": f1_macro,
        },
        "per_class": per_class,
        "cv_best": {
            "cv_folds": int(CV_FOLDS),
            "train_f1_macro": cv_train_f1,
            "accuracy": cv_val_acc,
            "precision_macro": cv_val_prec,
            "recall_macro": cv_val_rec,
            "f1_macro": cv_val_f1,
            "f1_macro_std": cv_val_f1_std,
        },
        "generalization_gap": {
            "cv_minus_holdout": {
                "accuracy": float(cv_val_acc - acc),
                "precision_macro": float(cv_val_prec - prec_macro),
                "recall_macro": float(cv_val_rec - rec_macro),
                "f1_macro": float(cv_val_f1 - f1_macro),
            },
            "train_minus_holdout_f1_macro": float(cv_train_f1 - f1_macro),
            "train_minus_cv_f1_macro": float(cv_train_f1 - cv_val_f1),
        },
    }

    # Susun DataFrame detail prediksi untuk seluruh 20 berkas uji
    pred_rows = []
    for idx, row in df_test_feat.reset_index(drop=True).iterrows():
        true_lbl = int(y_test[idx])
        pred_lbl = int(y_pred[idx])
        pred_rows.append({
            "file_id": row["file_id"],
            "file_name": row["file_name"],
            "subtipe": row["subtipe"],
            "class_label": row["class_label"],
            "true_label": true_lbl,
            "pred_label": pred_lbl,
            "pred_class": CLASSES[pred_lbl],
            "prob_hiburan": float(y_proba[idx, 0]),
            "prob_upacara": float(y_proba[idx, 1]),
            "is_correct": bool(true_lbl == pred_lbl),
        })
    df_predictions = pd.DataFrame(pred_rows)
    return metrics_dict, df_predictions, report_str


# Simpan artefak JSON metrik, CSV prediksi uji, dan teks classification report
def save_evaluation_tables(metrics_dict, df_predictions, report_str, eval_dir=EVAL_DIR):
    out_dir = Path(eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "evaluation_metrics.json"
    preds_path = out_dir / "test_predictions.csv"
    report_path = out_dir / "classification_report.txt"
    metrics_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    df_predictions.to_csv(preds_path, index=False)
    report_path.write_text(report_str, encoding="utf-8")
    return metrics_path, preds_path, report_path


# Plot 1: Heatmap Confusion Matrix 2x2 dengan jumlah absolut dan persentase baris
def plot_confusion_matrix(cm, save_path):
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr, dtype=float), where=row_sums != 0) * 100.0

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues", vmin=0, vmax=max(int(cm_arr.max()), 1))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Jumlah Sampel", fontsize=10)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASSES, fontsize=11)
    ax.set_yticklabels(CLASSES, fontsize=11)
    ax.set_xlabel("Kelas Prediksi", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Kelas Aktual", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Matriks Kebingungan (Confusion Matrix)\nEvaluasi Hold-Out Test (n = 20)", fontsize=12, fontweight="bold", pad=12)

    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            text_color = "white" if cm_arr[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Plot 2: Perbandingan metrik 10-Fold GroupKFold CV vs Hold-Out Test dengan acuan Train F1
def plot_cv_vs_holdout(metrics_dict, save_path):
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)"]
    cv_vals = [metrics_dict["cv_best"][k] for k in metric_keys]
    ho_vals = [metrics_dict["holdout"][k] for k in metric_keys]
    train_f1 = metrics_dict["cv_best"]["train_f1_macro"]

    x = np.arange(len(metric_keys))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    bars_cv = ax.bar(x - width / 2, cv_vals, width, label=f"{CV_FOLDS}-Fold GroupKFold CV", color="royalblue", edgecolor="black", alpha=0.88)
    bars_ho = ax.bar(x + width / 2, ho_vals, width, label="Hold-Out Test (n = 20)", color="darkorange", edgecolor="black", alpha=0.88)
    ax.axhline(train_f1, color="crimson", linestyle="--", linewidth=1.6, label=f"Train CV F1-Macro ({train_f1:.4f})")

    for bar in list(bars_cv) + list(bars_ho):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Nilai Skor Metrik", fontsize=11, fontweight="bold")
    ax.set_title("Perbandingan Performa Validasi Silang (CV) vs Hold-Out Test", fontsize=12.5, fontweight="bold", pad=34)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Plot 3: Perbandingan Precision, Recall, dan F1-Score antara kelas Hiburan dan Upacara
def plot_per_class_metrics(metrics_dict, save_path):
    metric_keys = ["precision", "recall", "f1_score"]
    metric_labels = ["Precision", "Recall", "F1-Score"]
    hib_vals = [metrics_dict["per_class"][CLASSES[0]][k] for k in metric_keys]
    upa_vals = [metrics_dict["per_class"][CLASSES[1]][k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    bars_h = ax.bar(x - width / 2, hib_vals, width, label=f"{CLASSES[0]} (n = {metrics_dict['per_class'][CLASSES[0]]['support']})", color="royalblue", edgecolor="black", alpha=0.88)
    bars_u = ax.bar(x + width / 2, upa_vals, width, label=f"{CLASSES[1]} (n = {metrics_dict['per_class'][CLASSES[1]]['support']})", color="darkorange", edgecolor="black", alpha=0.88)

    for bar in list(bars_h) + list(bars_u):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Nilai Skor Metrik", fontsize=11, fontweight="bold")
    ax.set_title("Perbandingan Metrik Evaluasi per Kelas (Hold-Out Test)", fontsize=12.5, fontweight="bold", pad=32)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Plot 4: Visualisasi 12 kombinasi GridSearchCV (Train vs Validasi CV beserta error bar std)
def plot_gridsearch_results(cv_results_df, save_path):
    df_plot = cv_results_df.sort_values("rank_test_f1_macro", ascending=True, kind="mergesort").reset_index(drop=True)
    labels = []
    for idx, row in df_plot.iterrows():
        depth_str = "None" if pd.isna(row["param_rf__max_depth"]) else str(int(row["param_rf__max_depth"]))
        tag = " [Terpilih]" if idx == 0 else ""
        labels.append(
            f"R{int(row['rank_test_f1_macro'])}: n={int(row['param_rf__n_estimators'])}, "
            f"d={depth_str}, leaf={int(row['param_rf__min_samples_leaf'])}{tag}"
        )

    y_pos = np.arange(len(df_plot))
    bar_h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    # Plot batang skor latih dan skor validasi beserta simpangan baku CV
    ax.barh(y_pos - bar_h / 2, df_plot["mean_train_f1_macro"], height=bar_h, color="lightsteelblue", edgecolor="black", alpha=0.85, label="Mean Train F1-Macro")
    val_colors = ["darkorange" if i == 0 else "royalblue" for i in range(len(df_plot))]
    ax.barh(
        y_pos + bar_h / 2,
        df_plot["mean_test_f1_macro"],
        height=bar_h,
        xerr=df_plot["std_test_f1_macro"],
        color=val_colors,
        edgecolor="black",
        alpha=0.9,
        ecolor="dimgray",
        capsize=3,
        label="Mean Validation CV F1-Macro (±1 Std)",
    )

    for idx, row in df_plot.iterrows():
        val_m = float(row["mean_test_f1_macro"])
        val_s = float(row["std_test_f1_macro"])
        ax.text(val_m + val_s + 0.008, idx + bar_h / 2, f"{val_m:.4f} ± {val_s:.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold" if idx == 0 else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.60, 1.15)
    ax.set_xlabel("Skor F1-Macro", fontsize=11, fontweight="bold")
    ax.set_ylabel("Kombinasi Hyperparameter (Rank, n_estimators, max_depth, min_samples_leaf)", fontsize=10, fontweight="bold")
    ax.set_title("Hasil Optimasi 12 Kombinasi Hyperparameter GridSearchCV (10-Fold GroupKFold)", fontsize=12, fontweight="bold", pad=34)

    legend_handles = [
        Patch(facecolor="lightsteelblue", edgecolor="black", label="Mean Train F1-Macro"),
        Patch(facecolor="darkorange", edgecolor="black", label="Kombinasi Terbaik Terpilih (Refit)"),
        Patch(facecolor="royalblue", edgecolor="black", label="Mean Validation CV F1-Macro (±1 Std)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=True, fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Plot 5: Horizontal bar chart Feature Importances seluruh 27 fitur dibedakan per kategori
def plot_feature_importances(pipeline, feature_names, save_path):
    importances = pipeline.named_steps["rf"].feature_importances_
    df_imp = (
        pd.DataFrame({"fitur": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    colors = []
    for fname in df_imp["fitur"]:
        if fname == "rms_mean":
            colors.append("crimson")
        elif fname.startswith("mfcc_mean_"):
            colors.append("royalblue")
        else:
            colors.append("seagreen")

    y_pos = np.arange(len(df_imp))
    fig, ax = plt.subplots(figsize=(10.5, 9.2))
    bars = ax.barh(y_pos, df_imp["importance"], color=colors, edgecolor="black", alpha=0.88)

    max_imp = float(df_imp["importance"].max())
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max_imp * 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_imp["fitur"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max_imp * 1.18)
    ax.set_xlabel("Tingkat Kepentingan Fitur (Gini Importance)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Nama Fitur (27 Fitur Jalur Paralel)", fontsize=11, fontweight="bold")
    ax.set_title("Peringkat Feature Importances Random Forest (Seluruh 27 Fitur)", fontsize=12.5, fontweight="bold", pad=12)

    legend_handles = [
        Patch(facecolor="royalblue", edgecolor="black", label="MFCC Mean (13 Fitur)"),
        Patch(facecolor="seagreen", edgecolor="black", label="MFCC Std (13 Fitur)"),
        Patch(facecolor="crimson", edgecolor="black", label="RMS Energy (rms_mean)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Plot 6: Stacked horizontal bar chart jumlah prediksi Benar vs Salah per subtipe ansambel
def plot_subtype_analysis(df_predictions, save_path):
    grouped = (
        df_predictions.groupby(["class_label", "subtipe"])["is_correct"]
        .agg(benar="sum", total="count")
        .reset_index()
    )
    grouped["salah"] = grouped["total"] - grouped["benar"]
    grouped = grouped.sort_values(["class_label", "subtipe"]).reset_index(drop=True)
    y_labels = [f"{r['subtipe']} ({r['class_label']})" for _, r in grouped.iterrows()]
    y_pos = np.arange(len(grouped))

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(y_pos, grouped["benar"], color="seagreen", edgecolor="black", alpha=0.88, label="Prediksi Benar")
    ax.barh(y_pos, grouped["salah"], left=grouped["benar"], color="crimson", edgecolor="black", alpha=0.88, label="Prediksi Salah")

    max_tot = int(grouped["total"].max())
    for idx, row in grouped.iterrows():
        b_cnt = int(row["benar"])
        t_cnt = int(row["total"])
        acc_sub = (b_cnt / t_cnt) * 100.0
        ax.text(t_cnt + 0.12, idx, f"{b_cnt}/{t_cnt} ({acc_sub:.0f}%)", va="center", ha="left", fontsize=9.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max_tot + 1.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Jumlah Sampel Uji", fontsize=11, fontweight="bold")
    ax.set_ylabel("Subtipe Ansambel (Kelas Aktual)", fontsize=11, fontweight="bold")
    ax.set_title("Analisis Ketepatan Prediksi per Subtipe Ansambel (Hold-Out Test, n = 20)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(save_path)


# Bangkitkan seluruh 6 grafik evaluasi secara berurutan ke EVAL_FIGURES_DIR
def generate_all_evaluation_plots(
    pipeline,
    metrics_dict,
    df_predictions,
    cv_results_df,
    figures_dir=EVAL_FIGURES_DIR,
):
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_names = get_feature_names()
    saved_paths = [
        plot_confusion_matrix(metrics_dict["confusion_matrix"], out_dir / "01_confusion_matrix.png"),
        plot_cv_vs_holdout(metrics_dict, out_dir / "02_cv_vs_holdout.png"),
        plot_per_class_metrics(metrics_dict, out_dir / "03_per_class_metrics.png"),
        plot_gridsearch_results(cv_results_df, out_dir / "04_gridsearch_tuning.png"),
        plot_feature_importances(pipeline, feature_names, out_dir / "05_feature_importances.png"),
        plot_subtype_analysis(df_predictions, out_dir / "06_akurasi_per_subtipe.png"),
    ]
    return saved_paths
