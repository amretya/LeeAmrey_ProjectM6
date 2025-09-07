import argparse
import json
import sys
from pathlib import Path
from typing import Tuple, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier


# ----------------------------
# Paths & Utilities
# ----------------------------
def project_root() -> Path:
    """Return the first parent containing data/raw, or current dir."""
    cwd = Path.cwd()
    for p in [cwd, *cwd.parents]:
        if (p / "data" / "raw").exists():
            return p
    return cwd


ROOT = project_root()
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PRED_DIR = OUTPUTS_DIR / "predictions"
for d in [DATA_PROCESSED, MODELS_DIR, METRICS_DIR, PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def read_any(p: Path) -> pd.DataFrame:
    """Robust CSV/Excel reader with delimiter sniffing and BOM cleaning."""
    suf = p.suffix.lower()
    if suf in [".xlsx", ".xls"]:
        df = pd.read_excel(p)
    else:
        try:
            df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
        except Exception:
            best = None
            for sep in [";", ",", "\t"]:
                try:
                    tmp = pd.read_csv(p, sep=sep, engine="python", encoding="utf-8-sig")
                    if best is None or tmp.shape[1] > best.shape[1]:
                        best = tmp
                except Exception:
                    continue
            if best is None:
                raise
            df = best
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.replace("\r", "", regex=False)
        .str.replace("\n", "", regex=False)
        .str.strip()
    )
    return df


def load_raw_students(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mats = sorted(data_dir.glob("student-mat*"))
    pors = sorted(data_dir.glob("student-por*"))
    if not mats and not pors:
        raise FileNotFoundError(f"No student-mat* or student-por* found under {data_dir}")
    dfm = read_any(mats[0]) if mats else pd.DataFrame()
    dfp = read_any(pors[0]) if pors else pd.DataFrame()
    return dfm, dfp


def merge_and_label(dfm: pd.DataFrame, dfp: pd.DataFrame) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if not dfm.empty:
        tmp = dfm.copy()
        tmp["subject"] = "math"
        frames.append(tmp)
    if not dfp.empty:
        tmp = dfp.copy()
        tmp["subject"] = "por"
        frames.append(tmp)
    df = pd.concat(frames, ignore_index=True)
    # Label: High weekend alcohol use (Walc >= 4)
    if "Walc" not in df.columns:
        raise ValueError("Column 'Walc' not found in the dataset.")
    df["HighWalc"] = (df["Walc"].astype(float) >= 4).astype(int)
    return df


FORBIDDEN_COLS = {"Walc", "HighWalc", "G1", "G2", "G3"}


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"Medu", "Fedu"}.issubset(out.columns):
        out["ParentEdu"] = out["Medu"].astype(float) + out["Fedu"].astype(float)
    if {"goout", "freetime"}.issubset(out.columns):
        out["OutSocial"] = out["goout"].astype(float) * out["freetime"].astype(float)
    if "address" in out.columns:
        out["IsUrban"] = (
            out["address"].astype(str).str.upper().str.strip().eq("U").astype(int)
        )
    return out


def split_X_y(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if "HighWalc" not in df.columns:
        raise ValueError("Target column 'HighWalc' not present.")
    X = df.drop(columns=[c for c in FORBIDDEN_COLS if c in df.columns], errors="ignore")
    y = df["HighWalc"].astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    pp = ColumnTransformer(
        transformers=[("num", numeric, num_cols), ("cat", categorical, cat_cols)],
        remainder="drop",
    )
    return pp


def fit_models(X_train, y_train, try_rf=True):
    base = Pipeline(steps=[("clf", LogisticRegression(max_iter=2000))])
    base_cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    base_cal.fit(X_train, y_train)

    models = [("logistic", base_cal)]

    if try_rf:
        rf = RandomForestClassifier(
            n_estimators=400, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
        )
        rf_cal = CalibratedClassifierCV(rf, method="isotonic", cv=3)
        rf_cal.fit(X_train, y_train)
        models.append(("rf", rf_cal))

    return models


def choose_best_model(models, X_val, y_val):
    best_name, best_model, best_ap = None, None, -np.inf
    for name, model in models:
        proba = model.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, proba)  # PR-AUC
        if ap > best_ap:
            best_name, best_model, best_ap = name, model, ap
    return best_name, best_model, best_ap


def tune_threshold(y_true, proba) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    best_f1, best_t = -1.0, 0.5
    for t in thresholds:
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return float(best_t)


def save_threshold(t: float):
    with open(MODELS_DIR / "threshold.json", "w") as f:
        json.dump({"threshold": float(t)}, f)


def load_threshold(default: float = 0.5) -> float:
    try:
        with open(MODELS_DIR / "threshold.json", "r") as f:
            obj = json.load(f)
        thr = float(obj["threshold"] if isinstance(obj, dict) else obj)
        if 0 < thr < 1:
            return thr
    except Exception:
        pass
    return float(default)


# ----------------------------
# Commands
# ----------------------------
def cmd_prepare():
    dfm, dfp = load_raw_students(DATA_RAW)
    df = merge_and_label(dfm, dfp)
    df.to_csv(DATA_PROCESSED / "students_merged.csv", index=False, encoding="utf-8")
    print(f"Saved processed dataset to {DATA_PROCESSED/'students_merged.csv'} (shape={df.shape})")


def cmd_train(no_rf: bool = False):
    processed_path = DATA_PROCESSED / "students_merged.csv"
    if processed_path.exists():
        df = read_any(processed_path)
    else:
        print("Processed dataset not found; generating from raw...")
        dfm, dfp = load_raw_students(DATA_RAW)
        df = merge_and_label(dfm, dfp)

    df_fe = feature_engineering(df)
    X, y = split_X_y(df_fe)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    models = fit_models(X_train_p, y_train, try_rf=(not no_rf))
    best_name, best_model, best_ap = choose_best_model(models, X_test_p, y_test)

    proba_test = best_model.predict_proba(X_test_p)[:, 1]
    best_t = tune_threshold(y_test, proba_test)
    save_threshold(best_t)

    y_pred_test = (proba_test >= best_t).astype(int)
    acc = accuracy_score(y_test, y_pred_test)
    f1 = f1_score(y_test, y_pred_test, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_test)
    report = classification_report(y_test, y_pred_test, target_names=["Low/Med", "High"])

    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(best_model, MODELS_DIR / "model.joblib")

    metrics = {
        "model": best_name,
        "pr_auc_test": float(best_ap),
        "threshold": float(best_t),
        "accuracy_test": float(acc),
        "f1_test": float(f1),
        "confusion_matrix": cm.tolist(),
        "class_report": report,
    }
    with open(METRICS_DIR / "latest.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Best model: {best_name} (PR-AUC={best_ap:.3f})")
    print(f"Tuned threshold: {best_t:.3f}")
    print(f"Accuracy (test): {acc:.3f} | F1 (test): {f1:.3f}")
    print("Confusion matrix (test):")
    print(cm)
    print("Classification report (test):")
    print(report)


def cmd_predict(input_path: str, output_path: str):
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "model.joblib")
    thr = load_threshold(default=0.5)
    print(f"Using threshold: {thr:.3f}")

    df = read_any(Path(input_path))
    df_fe = feature_engineering(df)

    try:
        X_p = preprocessor.transform(df_fe)
    except Exception as e:
        raise e

    proba = model.predict_proba(X_p)[:, 1]
    pred = (proba >= thr).astype(int)

    out_df = df.copy()
    out_df["prob_HighWalc"] = proba
    out_df["pred_HighWalc"] = pred

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_p, index=False, encoding="utf-8")
    print(f"Wrote predictions to {out_p} (n={len(out_df)})")


def cmd_retrain(accuracy_threshold: float):
    processed_path = DATA_PROCESSED / "students_merged.csv"
    if processed_path.exists():
        df = read_any(processed_path)
    else:
        dfm, dfp = load_raw_students(DATA_RAW)
        df = merge_and_label(dfm, dfp)
    df_fe = feature_engineering(df)
    X, y = split_X_y(df_fe)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "model.joblib")
    thr = load_threshold(default=0.5)

    X_test_p = preprocessor.transform(X_test)
    proba = model.predict_proba(X_test_p)[:, 1]
    y_pred = (proba >= thr).astype(int)
    acc = accuracy_score(y_test, y_pred)
    print(f"Current accuracy (test) at thr={thr:.3f}: {acc:.3f}")

    if acc < accuracy_threshold:
        print("Accuracy below threshold -> retraining...")
        cmd_train(no_rf=False)
    else:
        print("Accuracy meets threshold. No retraining performed.")


def cmd_runall():
    """Run prepare → train → predict → retrain in sequence."""
    print("=== Step 1: Prepare ===")
    cmd_prepare()
    print("\n=== Step 2: Train ===")
    cmd_train(no_rf=False)
    print("\n=== Step 3: Predict ===")
    cmd_predict(
        input_path=str(DATA_PROCESSED / "students_merged.csv"),
        output_path=str(PRED_DIR / "batch_predictions.csv"),
    )
    print("\n=== Step 4: Retrain (forced) ===")
    cmd_retrain(accuracy_threshold=0.99)


# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Student Alcohol Risk Pipeline (SDG 3)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare", help="Create processed dataset from raw")
    p_train = sub.add_parser("train", help="Train model(s) and save artifacts/metrics")
    p_train.add_argument("--no-rf", action="store_true", help="Disable RandomForest candidate")
    p_predict = sub.add_parser("predict", help="Batch prediction on a CSV")
    p_predict.add_argument("--input", required=True, help="Input CSV path")
    p_predict.add_argument("--output", required=True, help="Output CSV path")
    p_retrain = sub.add_parser("retrain", help="Evaluate & retrain if accuracy is below threshold")
    p_retrain.add_argument("--accuracy-threshold", type=float, required=True)
    sub.add_parser("runall", help="Run prepare → train → predict → retrain")

    args = parser.parse_args()

    if args.cmd == "prepare":
        cmd_prepare()
    elif args.cmd == "train":
        cmd_train(no_rf=args.no_rf)
    elif args.cmd == "predict":
        cmd_predict(input_path=args.input, output_path=args.output)
    elif args.cmd == "retrain":
        cmd_retrain(accuracy_threshold=args.accuracy_threshold)
    elif args.cmd == "runall":
        cmd_runall()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
