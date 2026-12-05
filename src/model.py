from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import (
    CV_FOLDS,
    CV_SCORING,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    RF_MAX_FEATURES,
    RF_PARAM_GRID,
)
from src.features import get_feature_names


# Muat fitur latih 320x27 beserta array label dan groups (file_id) untuk GroupKFold
def load_train_features(processed_dir=PROCESSED_DIR):
    train_csv = Path(processed_dir) / "train_features.csv"
    df_train_feat = pd.read_csv(train_csv)
    feature_names = get_feature_names()
    X_train = df_train_feat[feature_names].copy()
    y_train = df_train_feat["label"].to_numpy(dtype=np.int64)
    groups = df_train_feat["file_id"].astype(str).to_numpy()
    return X_train, y_train, groups, df_train_feat


# Bangun Pipeline scikit-learn berisi RobustScaler dan RandomForestClassifier
def build_pipeline(random_state=RANDOM_STATE, max_features=RF_MAX_FEATURES):
    return Pipeline([
        ("scaler", RobustScaler()),
        ("rf", RandomForestClassifier(max_features=max_features, random_state=random_state)),
    ])


# Jalankan GridSearchCV berbasis GroupKFold 10 lipatan dan refit otomatis pada f1_macro
def run_grid_search(
    X_train,
    y_train,
    groups,
    param_grid=RF_PARAM_GRID,
    cv_folds=CV_FOLDS,
    refit_metric=CV_SCORING,
):
    cv = GroupKFold(n_splits=cv_folds)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    grid_search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit=refit_metric,
        n_jobs=-1,
        return_train_score=True,
    )
    grid_search.fit(X_train, y_train, groups=groups)
    return grid_search


# Susun ringkasan seluruh kombinasi hyperparameter diurutkan berdasarkan rank_test_f1_macro
def extract_cv_summary(grid_search):
    cv_df = pd.DataFrame(grid_search.cv_results_)
    selected_cols = [
        "rank_test_f1_macro",
        "param_rf__n_estimators",
        "param_rf__max_depth",
        "param_rf__min_samples_leaf",
        "mean_train_f1_macro",
        "mean_test_f1_macro",
        "std_test_f1_macro",
        "mean_test_accuracy",
        "mean_test_precision_macro",
        "mean_test_recall_macro",
    ]
    summary_df = (
        cv_df[selected_cols]
        .sort_values("rank_test_f1_macro", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )
    return summary_df


# Simpan Pipeline terbaik ke models/ dan tabel hasil CV ke results/
def save_model_artifacts(grid_search, cv_summary_df, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    models_out = Path(models_dir)
    results_out = Path(results_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    results_out.mkdir(parents=True, exist_ok=True)
    model_path = models_out / "rf_pipeline.joblib"
    cv_csv_path = results_out / "cv_grid_results.csv"
    joblib.dump(grid_search.best_estimator_, model_path)
    cv_summary_df.to_csv(cv_csv_path, index=False)
    return model_path, cv_csv_path
