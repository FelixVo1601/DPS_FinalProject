"""
Evaluation helpers: metrics, confusion-matrix plots, and error analysis.

Used by train.py (single test evaluation) and can also be run standalone
via `python -m src.evaluate` after training artefacts exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import ERRORS_CSV, LABELS, REPORTS_DIR


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return accuracy + macro precision / recall / F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path | None = None,
) -> Path:
    """Plot and save a confusion-matrix PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(LABELS)),
        yticks=np.arange(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        ylabel="True label",
        xlabel="Predicted label",
        title=f"Confusion Matrix - {model_name}",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # Annotate cells
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    if save_path is None:
        safe = model_name.lower().replace(" ", "_")
        save_path = REPORTS_DIR / f"cm_{safe}.png"
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  Confusion matrix saved -> {save_path}")
    return save_path


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    print(f"\n--- Classification report: {model_name} ---")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=3, zero_division=0))


def export_misclassified(
    resumes: list[str],
    jds: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    save_path: Path = ERRORS_CSV,
    snippet_len: int = 180,
) -> pd.DataFrame:
    """
    Export misclassified test pairs to CSV and highlight Potential Fit <-> Good Fit confusions.
    """
    mask = y_true != y_pred
    rows = []
    for i in np.where(mask)[0]:
        conf = float(y_proba[i].max()) if y_proba is not None else None
        rows.append({
            "index": int(i),
            "true_label": LABELS[int(y_true[i])],
            "pred_label": LABELS[int(y_pred[i])],
            "confidence": conf,
            "resume_snippet": resumes[i][:snippet_len],
            "jd_snippet": jds[i][:snippet_len],
        })

    df = pd.DataFrame(rows)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Misclassified pairs ({len(df)}) saved -> {save_path}")

    # Highlight Potential Fit vs Good Fit confusions
    pf_gf = df[
        ((df["true_label"] == "Potential Fit") & (df["pred_label"] == "Good Fit"))
        | ((df["true_label"] == "Good Fit") & (df["pred_label"] == "Potential Fit"))
    ]
    print(f"\n  Potential Fit <-> Good Fit confusions: {len(pf_gf)}")
    examples = pf_gf.head(8)
    for _, row in examples.iterrows():
        print(f"\n  [{row['true_label']} -> {row['pred_label']}] conf={row['confidence']:.3f}"
              if row["confidence"] is not None
              else f"\n  [{row['true_label']} -> {row['pred_label']}]")
        print(f"    Resume: {row['resume_snippet'][:120]}...")
        print(f"    JD:     {row['jd_snippet'][:120]}...")

    return df


def save_metrics_table(metrics_by_model: dict[str, dict], csv_path, json_path) -> pd.DataFrame:
    """Write metrics dict to CSV and JSON."""
    rows = []
    for name, m in metrics_by_model.items():
        rows.append({"model": name, **m})
    df = pd.DataFrame(rows)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_by_model, f, indent=2)
    print(f"  Metrics saved -> {csv_path}")
    print(f"  Metrics saved -> {json_path}")
    return df


# ---------------------------------------------------------------------------
# Allow: python -m src.evaluate
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import joblib

    from src.config import METRICS_CSV, METRICS_JSON, TRAIN_ARTEFACTS_PATH
    from src.data import prepare_data

    if not TRAIN_ARTEFACTS_PATH.exists():
        print("No training artefacts found. Run `python -m src.train` first.")
        raise SystemExit(1)

    artefacts = joblib.load(TRAIN_ARTEFACTS_PATH)
    selected_name = artefacts["selected_model_name"]
    print(f"Selected model: {selected_name}")
    print(f"Test macro F1 (selected): {artefacts['metrics'][selected_name]['macro_f1']:.4f}")

    # Re-print Potential Fit / Good Fit error examples
    train_df, test_df, y_train, y_test, _ = prepare_data(clean=True)
    y_pred = artefacts["test_predictions"][selected_name]
    y_proba = artefacts.get("test_probabilities", {}).get(selected_name)

    export_misclassified(
        test_df["resume_text"].tolist(),
        test_df["job_description_text"].tolist(),
        y_test,
        y_pred,
        y_proba,
    )
    print("evaluate.py OK")
