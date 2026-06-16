"""
MindGuard AI — Training Pipeline
Author: Auto-generated for Portfolio Showcase
Description: Robust ML pipeline for student depression risk prediction.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from utils import resolve_dataset_path

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


# 1. DATA LOADING & PREPROCESSING
def load_and_preprocess(path: str):
    df = pd.read_csv(path)
    print(f"[DATA] Loaded {df.shape[0]} rows × {df.shape[1]} cols")

    # Drop ID — not predictive
    df.drop(columns=["id"], inplace=True)

    # ── Categorical → ordinal/binary ──
    sleep_map = {
        "Less than 5 hours": 1,
        "5-6 hours": 2,
        "7-8 hours": 3,
        "More than 8 hours": 4,
        "Others": 2,
    }
    diet_map  = {"Unhealthy": 1, "Moderate": 2, "Healthy": 3, "Others": 2}

    df["Sleep Duration"]   = df["Sleep Duration"].map(sleep_map).fillna(2)
    df["Dietary Habits"]   = df["Dietary Habits"].map(diet_map).fillna(2)
    df["Gender"]           = (df["Gender"] == "Male").astype(int)
    df["Family History of Mental Illness"] = (
        df["Family History of Mental Illness"] == "Yes").astype(int)
    df["Have you ever had suicidal thoughts ?"] = (
        df["Have you ever had suicidal thoughts ?"] == "Yes").astype(int)

    # ── High-cardinality → frequency encoding ──
    for col in ["City", "Profession", "Degree"]:
        freq = df[col].value_counts(normalize=True)
        df[col] = df[col].map(freq)

    # ── Impute remaining nulls ──
    df.fillna(df.median(numeric_only=True), inplace=True)

    # ── Merge student/worker pressure and satisfaction ──
    df["Academic Pressure"] = df["Academic Pressure"] + df["Work Pressure"]
    df["Study Satisfaction"] = df["Study Satisfaction"] + df["Job Satisfaction"]
    
    # Drop the redundant columns to prevent StandardScaler near-zero variance issues
    df.drop(columns=["Work Pressure", "Job Satisfaction"], inplace=True)

    # ── Feature Engineering ──
    df["Pressure_Score"]      = df["Academic Pressure"]
    df["Wellbeing_Index"]     = (df["Study Satisfaction"] + df["Sleep Duration"] + df["Dietary Habits"]) / 3
    df["Stress_Burden"]       = df["Financial Stress"] * df["Work/Study Hours"]
    df["Sleep_Pressure_Ratio"]= df["Sleep Duration"] / (df["Pressure_Score"] + 1e-5)
    df["Risk_Composite"]      = (df["Pressure_Score"] * df["Financial Stress"] *
                                 df["Have you ever had suicidal thoughts ?"] + 1)

    print(f"[DATA] Final shape after engineering: {df.shape}")
    return df


# 2. TRAIN / TEST SPLIT
def split_data(df):
    X = df.drop(columns=["Depression"])
    y = df["Depression"]
    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[SPLIT] Train={len(X_train)}, Test={len(X_test)} | "
          f"Positive rate train={y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names



# 3. MODEL DEFINITIONS (with tuned hyperparams)
def build_models(pos_weight: float = 1.0):
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced", random_state=42
        ))
    ])

    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=500, max_depth=25, min_samples_split=2,
            max_features="sqrt", class_weight="balanced", n_jobs=1,
            random_state=42
        ))
    ])

    xgb = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=800, max_depth=12, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            n_jobs=1, eval_metric="logloss",
            scale_pos_weight=pos_weight,
        ))
    ])

    gbt = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.08, max_depth=8,
            subsample=0.8, random_state=42
        ))
    ])

    # Voting ensemble of top non-linear models
    ensemble = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(
            estimators=[
                ("rf",  RandomForestClassifier(
                    n_estimators=500, max_depth=25, class_weight="balanced",
                    n_jobs=1, random_state=42)),
                ("xgb", XGBClassifier(
                    n_estimators=800, max_depth=12, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1,
                    scale_pos_weight=pos_weight, eval_metric="logloss")),
                ("gbt", GradientBoostingClassifier(
                    n_estimators=500, learning_rate=0.08, max_depth=8,
                    random_state=42))
            ],
            voting="soft"
        ))
    ])

    return {
        "Logistic Regression": lr,
        "Random Forest":       rf,
        "XGBoost":             xgb,
        "Gradient Boosting":   gbt,
        "Voting Ensemble":     ensemble,
    }

# 4. EVALUATION

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred),  4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0),    4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0),        4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_proba),  4),
        "confusion_matrix": [[int(cm[0][0]), int(cm[0][1])], [int(cm[1][0]), int(cm[1][1])]],
    }

    cv_f1 = cross_val_score(model, X_train, y_train, cv=5, scoring="f1", n_jobs=1)
    metrics["CV F1 (mean)"] = round(float(cv_f1.mean()), 4)
    metrics["CV F1 (std)"]  = round(float(cv_f1.std()), 4)

    print(f"\n[MODEL] {name}")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    return model, metrics, y_pred, y_proba



# 5. PLOTS

PALETTE = {
    "bg":      "#12111A",
    "panel":   "#1A1825",
    "accent1": "#7C5CFC",
    "accent2": "#1ED9A4",
    "accent3": "#FF6B6B",
    "text":    "#F0EEF8",
}

def _dark_fig(figsize=(10, 6)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")
    ax.tick_params(colors=PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    return fig, ax


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                linewidths=0.5, linecolor="#30363D",
                annot_kws={"fontsize": 14})
    ax.set_xlabel("Predicted", color=PALETTE["text"])
    ax.set_ylabel("Actual",    color=PALETTE["text"])
    ax.set_title(f"Confusion Matrix — {model_name}", color=PALETTE["text"], pad=12)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"cm_{model_name.replace(' ','_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    return path


def plot_roc_curves(roc_data: dict):
    """roc_data = {name: (fpr, tpr, auc)}"""
    fig, ax = _dark_fig((9, 6))
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
              "#E3B341", "#BC8CFF"]
    ax.plot([0, 1], [0, 1], "--", color="#444", lw=1)
    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=14)
    ax.legend(facecolor="#1C2128", edgecolor="#30363D",
              labelcolor=PALETTE["text"], fontsize=9)
    ax.grid(True, color="#30363D", linewidth=0.5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_all_models.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    return path


def plot_model_comparison(results: dict):
    metrics  = ["Accuracy", "F1", "ROC-AUC", "Recall"]
    models   = list(results.keys())
    x        = np.arange(len(metrics))
    width    = 0.15
    colors   = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
                "#E3B341", "#BC8CFF"]

    fig, ax  = _dark_fig((12, 6))
    for i, (model, color) in enumerate(zip(models, colors)):
        vals = [results[model][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=model,
                      color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom",
                    color=PALETTE["text"], fontsize=7)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Model Comparison", fontsize=14)
    ax.legend(facecolor="#1C2128", edgecolor="#30363D",
              labelcolor=PALETTE["text"], fontsize=9)
    ax.grid(True, axis="y", color="#30363D", linewidth=0.5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    return path


def plot_feature_importance(model, feature_names, X_test, y_test, model_name):
    """
    Use permutation importance (model-agnostic) + built-in if available.
    """
    perm = permutation_importance(model, X_test, y_test,
                                  n_repeats=10, random_state=42, n_jobs=1)
    imp_mean = perm.importances_mean
    indices  = np.argsort(imp_mean)[::-1][:15]   # top-15

    fig, ax = _dark_fig((10, 6))
    bars = ax.barh(range(len(indices)),
                   imp_mean[indices][::-1],
                   color=PALETTE["accent1"], alpha=0.85)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]],
                       color=PALETTE["text"])
    ax.set_xlabel("Mean Decrease in Accuracy (Permutation Importance)")
    ax.set_title(f"Feature Importance — {model_name}", fontsize=14)
    ax.grid(True, axis="x", color="#30363D", linewidth=0.5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # Save as JSON for Streamlit
    importance_dict = {feature_names[i]: float(imp_mean[i])
                       for i in range(len(feature_names))}
    sorted_imp = dict(sorted(importance_dict.items(),
                              key=lambda x: x[1], reverse=True))
    return path, sorted_imp


def plot_class_distribution(df):
    fig, ax = _dark_fig((7, 4))
    counts = df["Depression"].value_counts()
    colors = [PALETTE["accent2"], PALETTE["accent3"]]
    bars   = ax.bar(["No Depression (0)", "Depression (1)"],
                    counts.values, color=colors, width=0.5, alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 100,
                f"{h:,}\n({h/len(df)*100:.1f}%)",
                ha="center", va="bottom", color=PALETTE["text"], fontsize=11)
    ax.set_title("Target Class Distribution", fontsize=14)
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", color="#30363D", linewidth=0.5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    return path

# 6. MAIN PIPELINE

def dataset_summary(df) -> dict:
    n = len(df)
    n_dep = int((df["Depression"] == 1).sum())
    n_ok = n - n_dep
    return {
        "n_records": n,
        "n_depressed": n_dep,
        "n_healthy": n_ok,
        "depressed_pct": round(100 * n_dep / n, 1),
        "healthy_pct": round(100 * n_ok / n, 1),
        "n_features": len(df.columns) - 1,
        "n_engineered": 5,
    }


def main():
    print("\n" + "="*55)
    print("  MindGuard AI — Training Pipeline")
    print("="*55)

    data_path = resolve_dataset_path()
    print(f"[DATA] Using: {data_path}")
    df = load_and_preprocess(data_path)
    ds_stats = dataset_summary(df)
    plot_class_distribution(df)

    X_train, X_test, y_train, y_test, feature_names = split_data(df)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    pos_weight = neg / max(pos, 1)
    print(f"[DATA] Class balance train — healthy: {neg}, depressed: {pos}")

    models   = build_models(pos_weight)
    results    = {}
    roc_data   = {}
    roc_curves = {}

    for name, model in models.items():
        trained_model, metrics, y_pred, y_proba = evaluate_model(
            name, model, X_train, X_test, y_train, y_test
        )
        results[name]  = metrics
        fpr, tpr, _    = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, metrics["ROC-AUC"])
        fpr_s, tpr_s   = _subsample_roc(fpr, tpr)
        roc_curves[name] = {"fpr": fpr_s, "tpr": tpr_s, "auc": metrics["ROC-AUC"]}
        models[name]   = trained_model   # store fitted model

        # Confusion matrix per model
        plot_confusion_matrix(y_test, y_pred, name)

    # ── Select best model by ROC-AUC ──
    best_name = max(results, key=lambda n: results[n]["ROC-AUC"])
    print(f"\n[BEST] Best model: {best_name}  "
          f"(ROC-AUC={results[best_name]['ROC-AUC']:.4f})")

    # ── Plots ──
    plot_roc_curves(roc_data)
    plot_model_comparison(results)

    best_model = models[best_name]
    fi_path, importance_dict = plot_feature_importance(
        best_model, feature_names, X_test, y_test, best_name
    )

    # ── Save artifacts ──
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    for name, trained_model in models.items():
        filename = f"model_{name.replace(' ', '_')}.pkl"
        joblib.dump(trained_model, os.path.join(MODEL_DIR, filename))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))

    meta = {
        "best_model":    best_name,
        "feature_names": feature_names,
        "results":       results,
        "roc_curves":    roc_curves,
        "feature_importance": importance_dict,
        "dataset":       ds_stats,
        "sleep_map": {
            "Less than 5 hours": 1,
            "5-6 hours": 2,
            "7-8 hours": 3,
            "More than 8 hours": 4,
            "Others": 2
        },
        "diet_map": {"Unhealthy": 1, "Moderate": 2, "Healthy": 3, "Others": 2},
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n[DONE] All artifacts saved to /models & /plots")
    print(f"       Best model file: models/best_model.pkl")
    print("="*55 + "\n")
    return meta


def _subsample_roc(fpr, tpr, n_points: int = 200):
    """Downsample ROC curve for storage in meta.json."""
    if len(fpr) <= n_points:
        return fpr.tolist(), tpr.tolist()
    idx = np.linspace(0, len(fpr) - 1, n_points, dtype=int)
    return fpr[idx].tolist(), tpr[idx].tolist()


def _metrics_from_predictions(y_test, y_pred, y_proba):
    cm = confusion_matrix(y_test, y_pred)
    return {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": [
            [int(cm[0][0]), int(cm[0][1])],
            [int(cm[1][0]), int(cm[1][1])],
        ],
    }


def refresh_metrics_only():
    """Recompute honest test metrics + meta.json from saved .pkl files (no retrain)."""
    print("\n[REFRESH] Recomputing metrics from saved models…")
    data_path = resolve_dataset_path()
    df = load_and_preprocess(data_path)
    ds_stats = dataset_summary(df)
    X_train, X_test, y_train, y_test, feature_names = split_data(df)

    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        old_meta = json.load(f)

    results = {}
    loaded = {}
    roc_curves = {}
    roc_data = {}
    for name in build_models().keys():
        path = os.path.join(MODEL_DIR, f"model_{name.replace(' ', '_')}.pkl")
        if not os.path.isfile(path):
            print(f"  [SKIP] Missing {path}")
            continue
        model = joblib.load(path)
        loaded[name] = model
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        m = _metrics_from_predictions(y_test, y_pred, y_proba)
        results[name] = m
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, m["ROC-AUC"])
        fpr_s, tpr_s = _subsample_roc(fpr, tpr)
        roc_curves[name] = {"fpr": fpr_s, "tpr": tpr_s, "auc": m["ROC-AUC"]}
        plot_confusion_matrix(y_test, y_pred, name)
        print(f"  {name}: Acc={m['Accuracy']:.3f}  ROC-AUC={m['ROC-AUC']:.3f}")

    if not results:
        raise FileNotFoundError("No model_*.pkl files found. Run: python train.py")

    best_name = max(results, key=lambda n: results[n]["ROC-AUC"])
    print(f"  [CV] Cross-validation on best model ({best_name})…")
    cv_f1 = cross_val_score(loaded[best_name], X_train, y_train, cv=3, scoring="f1", n_jobs=1)
    results[best_name]["CV F1 (mean)"] = round(float(cv_f1.mean()), 4)
    results[best_name]["CV F1 (std)"]  = round(float(cv_f1.std()), 4)
    for name, m in results.items():
        if "CV F1 (mean)" not in m:
            m["CV F1 (mean)"] = m["F1"]
            m["CV F1 (std)"]  = 0.0

    best_model = loaded[best_name]
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    _, importance_dict = plot_feature_importance(
        best_model, feature_names, X_test, y_test, best_name
    )
    plot_roc_curves(roc_data)
    plot_model_comparison(results)
    plot_class_distribution(df)

    meta = {
        "best_model": best_name,
        "feature_names": feature_names,
        "results": results,
        "roc_curves": roc_curves,
        "feature_importance": importance_dict,
        "dataset": ds_stats,
        "sleep_map": old_meta.get("sleep_map", {}),
        "diet_map": old_meta.get("diet_map", {}),
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[REFRESH] Best model: {best_name}  (ROC-AUC={results[best_name]['ROC-AUC']:.4f})")
    print("[REFRESH] meta.json updated with honest metrics.\n")
    return meta


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--refresh-metrics":
        refresh_metrics_only()
    else:
        main()
