"""
Train and select models for resume-job fit classification.

Protocol (no test leakage)
--------------------------
1. Tune each model with 5-fold stratified CV on TRAIN only (macro F1). Folds are
   grouped by job description: no test posting appears in the training split, so
   validation folds must hold unseen postings too. Model A refits its vectorizer
   and scaler inside every fold.
2. Select the best model by CV macro F1 (never by test score).
3. Evaluate baseline + every model on TEST after the selection is made.
4. Success: selected model's test macro F1 >= baseline test macro F1 + 0.05.
5. Save selected model + all fitted preprocessing objects with joblib.
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from src.baseline import fit_baseline, majority_class
from src.config import (
    ALL_MODELS_PATH,
    CV_FOLDS,
    LABELS,
    METRICS_CSV,
    N_JOBS,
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
    save_per_class_metrics,
    write_error_analysis,
)
from src.features import (
    TfidfPairFeatures,
    fit_tfidf_vectorizer,
    load_embedding_model,
    pairs_frame,
    prepare_embedding_matrices,
)

warnings.filterwarnings("ignore", category=FutureWarning)

MAJORITY_NAME = "Always No Fit (reference)"


def _set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    check_random_state(seed)


def params_on_grid_edge(best_params: dict, param_grid: dict) -> list[str]:
    """Numeric parameters whose chosen value is the smallest or largest tried."""
    edges = []
    for key, value in best_params.items():
        numeric = [v for v in param_grid.get(key, []) if isinstance(v, (int, float))]
        if len(numeric) > 1 and isinstance(value, (int, float)) and value in (min(numeric), max(numeric)):
            edges.append(f"{key}={value}")
    return edges


def _report_search(search: GridSearchCV, param_grid: dict) -> None:
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV macro F1: {search.best_score_:.4f}")
    edges = params_on_grid_edge(search.best_params_, param_grid)
    if edges:
        print(f"  NOTE: on the edge of the search grid: {', '.join(edges)}")


def _cv(train_jds: list[str], y_train: np.ndarray) -> list:
    """5 stratified folds in which a job description never spans two folds."""
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    groups = np.unique(np.asarray(train_jds, dtype=object), return_inverse=True)[1]
    return list(splitter.split(np.zeros(len(y_train)), y_train, groups))


# ---------------------------------------------------------------------------
# Model A: Logistic Regression on TF-IDF + pair features
# ---------------------------------------------------------------------------
def train_model_a(
    train_resumes: list[str],
    train_jds: list[str],
    y_train: np.ndarray,
    folds: list,
) -> dict:
    print("\n" + "=" * 60)
    print("MODEL A: Logistic Regression + TF-IDF")
    print("=" * 60)

    pipeline = Pipeline(
        [
            ("features", TfidfPairFeatures()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    solver="saga",
                    max_iter=2000,
                ),
            ),
        ]
    )
    param_grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}
    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="f1_macro",
        cv=folds,
        n_jobs=N_JOBS,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    print("  Running GridSearchCV ...")
    search.fit(pairs_frame(train_resumes, train_jds), y_train)
    _report_search(search, param_grid)

    return {
        "name": "Model A (TF-IDF + LR)",
        "model_type": "tfidf",
        "estimator": search.best_estimator_,
        "cv_macro_f1": float(search.best_score_),
        "best_params": search.best_params_,
    }


# ---------------------------------------------------------------------------
# Models B1 / B2: LR and RF on sentence embeddings
# ---------------------------------------------------------------------------
def train_model_b(
    X_train: np.ndarray,
    y_train: np.ndarray,
    folds: list,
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
    print(f"  Feature shape: {X_train.shape}")

    if variant == "B1":
        # Scaling puts the embedding, difference and product blocks on one scale,
        # so a single regularization strength suits all of them.
        base = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                random_state=RANDOM_SEED,
                max_iter=3000,
            )),
        ])
        param_grid = {"clf__C": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03]}
        name = "Model B1 (Emb + LR)"
    else:
        base = RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,  # the grid search already runs folds in parallel
        )
        param_grid = {
            "n_estimators": [300],
            "max_depth": [3, 5, 8],
            "min_samples_leaf": [10, 30, 100],
            "max_features": ["sqrt", 0.1],
        }
        name = "Model B2 (Emb + RF)"

    search = GridSearchCV(
        base,
        param_grid,
        scoring="f1_macro",
        cv=folds,
        n_jobs=N_JOBS,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    print("  Running GridSearchCV ...")
    search.fit(X_train, y_train)
    _report_search(search, param_grid)

    return {
        "name": name,
        "model_type": "embedding",
        "estimator": search.best_estimator_,
        "cv_macro_f1": float(search.best_score_),
        "best_params": search.best_params_,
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

    folds = _cv(train_jds, y_train)

    # ----- Model A -----
    model_a = train_model_a(train_resumes, train_jds, y_train, folds)

    # ----- Embedding features (shared by B1 and B2) -----
    print("\n" + "=" * 60)
    print("Preparing embedding features (cached if available) ...")
    print("=" * 60)
    embedder = load_embedding_model()
    X_emb_train = prepare_embedding_matrices(train_resumes, train_jds, "train", embedder)

    model_b1 = train_model_b(X_emb_train, y_train, folds, variant="B1")
    model_b2 = train_model_b(X_emb_train, y_train, folds, variant="B2")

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
    print("TEST EVALUATION")
    print("=" * 60)
    X_test = {
        "tfidf": pairs_frame(test_resumes, test_jds),
        "embedding": prepare_embedding_matrices(test_resumes, test_jds, "test", embedder),
    }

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

    # Reference only: always predict the most frequent TRAIN label. It shows how
    # much accuracy is available without learning anything; it is not a contender.
    majority_pred = np.full(len(y_test), majority_class(y_train), dtype=int)
    metrics_by_model[MAJORITY_NAME] = {
        **compute_metrics(y_test, majority_pred),
        "cv_macro_f1": None,
    }
    test_predictions[MAJORITY_NAME] = majority_pred

    # ML models
    for m in ml_models:
        y_pred = m["estimator"].predict(X_test[m["model_type"]])
        y_proba = m["estimator"].predict_proba(X_test[m["model_type"]])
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
    write_error_analysis(
        test_resumes,
        test_jds,
        y_test,
        test_predictions[selected["name"]],
        test_probabilities[selected["name"]],
        selected["name"],
    )

    # ----- Save metrics -----
    save_metrics_table(metrics_by_model, METRICS_CSV, METRICS_JSON)
    save_per_class_metrics(y_test, test_predictions)

    # ----- Persist selected model + preprocessing -----
    # The explanation needs a TF-IDF vectorizer fitted on TRAIN. When Model A is
    # selected, reuse the one inside its pipeline instead of storing a second copy.
    if selected["model_type"] == "tfidf":
        vectorizer = selected["estimator"].named_steps["features"].vectorizer_
    else:
        vectorizer = fit_tfidf_vectorizer(train_resumes, train_jds, verbose=True)

    # Bundle everything needed for prediction / explanation.
    bundle = {
        "model_name": selected["name"],
        "model_type": selected["model_type"],
        "estimator": selected["estimator"],
        "best_params": selected["best_params"],
        "cv_macro_f1": selected["cv_macro_f1"],
        "label_encoder": label_encoder,
        "labels": LABELS,
        # Used by explain.py whichever model is selected.
        "vectorizer": vectorizer,
        "passed": passed,
        "baseline_test_macro_f1": baseline_test_f1,
        "selected_test_macro_f1": selected_test_f1,
    }
    joblib.dump(bundle, SELECTED_MODEL_PATH)
    print(f"\n  Selected model bundle saved -> {SELECTED_MODEL_PATH}")

    # Every ML model, so the swap test can check the embedding models too
    # (Model A's vocabulary contains almost no names, so it barely sees a swap).
    joblib.dump(
        {
            m["name"]: {
                "model_type": m["model_type"],
                "estimator": m["estimator"],
                "best_params": m["best_params"],
            }
            for m in ml_models
        },
        ALL_MODELS_PATH,
    )
    print(f"  All trained models saved -> {ALL_MODELS_PATH}")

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
