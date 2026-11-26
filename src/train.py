"""
Train and select models for resume-job fit classification.

Protocol (no test leakage)
--------------------------
1. Tune each model with 5-fold stratified CV on TRAIN only (macro F1).
2. Select the best model by CV macro F1 (never by test score).
3. Evaluate baseline + every model on TEST exactly once.
4. Success: selected model's test macro F1 >= baseline test macro F1 + 0.05.
5. Save selected model + all fitted preprocessing objects with joblib.
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils import check_random_state

from src.baseline import fit_baseline
from src.config import (
    CV_FOLDS,
    LABELS,
    METRICS_CSV,
    METRICS_JSON,
    RANDOM_SEED,
    SELECTED_MODEL_PATH,
    SUCCESS_MARGIN,
    TRAIN_ARTEFACTS_PATH,
)
from src.data import prepare_data
from src.evaluate import (
    compute_metrics,
    export_misclassified,
    plot_confusion_matrix,
    print_classification_report,
    save_metrics_table,
)
from src.features import (
    build_tfidf_features,
    fit_tfidf_vectorizer,
    prepare_embedding_matrices,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def _set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    check_random_state(seed)


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


# ---------------------------------------------------------------------------
# Model A: Logistic Regression on TF-IDF + pair features
# ---------------------------------------------------------------------------
def train_model_a(
    train_resumes: list[str],
    train_jds: list[str],
    y_train: np.ndarray,
    test_resumes: list[str],
    test_jds: list[str],
) -> dict:
    print("\n" + "=" * 60)
    print("MODEL A: Logistic Regression + TF-IDF")
    print("=" * 60)

    vectorizer = fit_tfidf_vectorizer(train_resumes, train_jds)
    X_train, scaler = build_tfidf_features(
        train_resumes, train_jds, vectorizer, fit_scaler=True
    )
    X_test, _ = build_tfidf_features(
        test_resumes, test_jds, vectorizer, scaler=scaler, fit_scaler=False
    )
    print(f"  Feature shapes: train={X_train.shape}, test={X_test.shape}")

    param_grid = {
        "C": [0.1, 1.0, 3.0],
        "solver": ["saga"],
        "max_iter": [2000],
    }
    base = LogisticRegression(
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    search = GridSearchCV(
        base,
        param_grid,
        scoring="f1_macro",
        cv=_cv(),
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    print("  Running GridSearchCV ...")
    search.fit(X_train, y_train)
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV macro F1: {search.best_score_:.4f}")

    return {
        "name": "Model A (TF-IDF + LR)",
        "model_type": "tfidf",
        "estimator": search.best_estimator_,
        "cv_macro_f1": float(search.best_score_),
        "best_params": search.best_params_,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "X_test": X_test,
    }


# ---------------------------------------------------------------------------
# Models B1 / B2: LR and RF on sentence embeddings
# ---------------------------------------------------------------------------
def train_model_b(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    variant: str,
) -> dict:
    """
    variant: 'B1' (Logistic Regression) or 'B2' (Random Forest)
    """
    assert variant in ("B1", "B2")
    title = (
        "MODEL B1: Logistic Regression + Embeddings"
        if variant == "B1"
        else "MODEL B2: Random Forest + Embeddings"
    )
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"  Feature shapes: train={X_train.shape}, test={X_test.shape}")

    if variant == "B1":
        base = LogisticRegression(
            class_weight="balanced",
            random_state=RANDOM_SEED,
            max_iter=2000,
            n_jobs=-1,
        )
        param_grid = {"C": [0.1, 1.0, 3.0], "solver": ["lbfgs", "saga"]}
        name = "Model B1 (Emb + LR)"
    else:
        # Keep the RF grid deliberately constrained. An unrestricted depth/leaf
        # grid inflated CV macro F1 while generalizing poorly (train-only fix;
        # no test-set peeking).
        base = RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [5, 8, 12],
            "min_samples_leaf": [5, 10],
        }
        name = "Model B2 (Emb + RF)"

    search = GridSearchCV(
        base,
        param_grid,
        scoring="f1_macro",
        cv=_cv(),
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    print("  Running GridSearchCV ...")
    search.fit(X_train, y_train)
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV macro F1: {search.best_score_:.4f}")

    return {
        "name": name,
        "model_type": "embedding",
        "estimator": search.best_estimator_,
        "cv_macro_f1": float(search.best_score_),
        "best_params": search.best_params_,
        "X_test": X_test,
    }


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    _set_seeds()
    print("Preparing data ...")
    train_df, test_df, y_train, y_test, label_encoder = prepare_data(clean=True)

    train_resumes = train_df["resume_text"].tolist()
    train_jds = train_df["job_description_text"].tolist()
    test_resumes = test_df["resume_text"].tolist()
    test_jds = test_df["job_description_text"].tolist()

    # ----- Baseline (thresholds tuned on TRAIN only) -----
    print("\n" + "=" * 60)
    print("BASELINE: Keyword overlap")
    print("=" * 60)
    baseline = fit_baseline(train_resumes, train_jds, y_train, save=True)

    # ----- Model A -----
    model_a = train_model_a(train_resumes, train_jds, y_train, test_resumes, test_jds)

    # ----- Embedding features (shared by B1 and B2) -----
    print("\n" + "=" * 60)
    print("Preparing embedding features (cached if available) ...")
    print("=" * 60)
    X_emb_train, X_emb_test = prepare_embedding_matrices(
        train_resumes, train_jds, test_resumes, test_jds
    )

    model_b1 = train_model_b(X_emb_train, y_train, X_emb_test, variant="B1")
    model_b2 = train_model_b(X_emb_train, y_train, X_emb_test, variant="B2")

    ml_models = [model_a, model_b1, model_b2]

    # ----- Select best model by CV macro F1 (TRAIN only) -----
    print("\n" + "=" * 60)
    print("MODEL SELECTION (by CV macro F1)")
    print("=" * 60)
    for m in ml_models:
        print(f"  {m['name']:30s}  CV macro F1 = {m['cv_macro_f1']:.4f}")

    selected = max(ml_models, key=lambda m: m["cv_macro_f1"])
    print(f"\n  >>> Selected: {selected['name']} (CV macro F1={selected['cv_macro_f1']:.4f})")

    # ----- Single TEST evaluation for baseline + all models -----
    print("\n" + "=" * 60)
    print("TEST EVALUATION (once each)")
    print("=" * 60)

    metrics_by_model: dict[str, dict] = {}
    test_predictions: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}

    # Baseline
    bl_pred = baseline.predict(test_resumes, test_jds)
    bl_proba = baseline.predict_proba(test_resumes, test_jds)
    bl_metrics = compute_metrics(y_test, bl_pred)
    metrics_by_model["Baseline"] = {**bl_metrics, "cv_macro_f1": None}
    test_predictions["Baseline"] = bl_pred
    test_probabilities["Baseline"] = bl_proba
    print_classification_report(y_test, bl_pred, "Baseline")
    plot_confusion_matrix(y_test, bl_pred, "Baseline")

    # ML models
    for m in ml_models:
        y_pred = m["estimator"].predict(m["X_test"])
        y_proba = m["estimator"].predict_proba(m["X_test"])
        m_metrics = compute_metrics(y_test, y_pred)
        metrics_by_model[m["name"]] = {**m_metrics, "cv_macro_f1": m["cv_macro_f1"]}
        test_predictions[m["name"]] = y_pred
        test_probabilities[m["name"]] = y_proba
        print_classification_report(y_test, y_pred, m["name"])
        plot_confusion_matrix(y_test, y_pred, m["name"])

    # ----- PASS / FAIL -----
    selected_test_f1 = metrics_by_model[selected["name"]]["macro_f1"]
    baseline_test_f1 = metrics_by_model["Baseline"]["macro_f1"]
    delta = selected_test_f1 - baseline_test_f1
    passed = delta >= SUCCESS_MARGIN

    print("\n" + "=" * 60)
    print("SUCCESS CRITERION")
    print("=" * 60)
    print(f"  Baseline test macro F1 : {baseline_test_f1:.4f}")
    print(f"  Selected test macro F1 : {selected_test_f1:.4f}  ({selected['name']})")
    print(f"  Delta                  : {delta:+.4f}  (need >= {SUCCESS_MARGIN:.2f})")
    if passed:
        print("  RESULT: PASS")
    else:
        print("  RESULT: FAIL  (not tuning further against the test set)")

    # ----- Error analysis for selected model -----
    print("\n" + "=" * 60)
    print(f"ERROR ANALYSIS ({selected['name']})")
    print("=" * 60)
    export_misclassified(
        test_resumes,
        test_jds,
        y_test,
        test_predictions[selected["name"]],
        test_probabilities[selected["name"]],
    )

    # ----- Save metrics -----
    save_metrics_table(metrics_by_model, METRICS_CSV, METRICS_JSON)

    # ----- Persist selected model + preprocessing -----
    # Bundle everything needed for prediction / explanation.
    bundle = {
        "model_name": selected["name"],
        "model_type": selected["model_type"],
        "estimator": selected["estimator"],
        "best_params": selected["best_params"],
        "cv_macro_f1": selected["cv_macro_f1"],
        "label_encoder": label_encoder,
        "labels": LABELS,
        # TF-IDF artefacts (needed for Model A and for explain.py regardless)
        "vectorizer": model_a["vectorizer"],
        "scaler": model_a["scaler"],
        "passed": passed,
        "baseline_test_macro_f1": baseline_test_f1,
        "selected_test_macro_f1": selected_test_f1,
    }
    joblib.dump(bundle, SELECTED_MODEL_PATH)
    print(f"\n  Selected model bundle saved -> {SELECTED_MODEL_PATH}")

    artefacts = {
        "selected_model_name": selected["name"],
        "metrics": metrics_by_model,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "passed": passed,
        "delta": delta,
    }
    joblib.dump(artefacts, TRAIN_ARTEFACTS_PATH)
    print(f"  Training artefacts saved -> {TRAIN_ARTEFACTS_PATH}")

    print("\n" + "=" * 60)
    print("METRICS SUMMARY")
    print("=" * 60)
    header = f"{'Model':32s} {'Acc':>7} {'P_mac':>7} {'R_mac':>7} {'F1_mac':>7} {'CV_F1':>7}"
    print(header)
    print("-" * len(header))
    for name, m in metrics_by_model.items():
        cv = f"{m['cv_macro_f1']:.4f}" if m["cv_macro_f1"] is not None else "  n/a"
        print(
            f"{name:32s} {m['accuracy']:7.4f} {m['macro_precision']:7.4f} "
            f"{m['macro_recall']:7.4f} {m['macro_f1']:7.4f} {cv:>7}"
        )
    print(f"\nRESULT: {'PASS' if passed else 'FAIL'}")
    print("Training complete.")


if __name__ == "__main__":
    main()
