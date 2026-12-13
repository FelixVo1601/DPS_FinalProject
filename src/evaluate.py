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
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.config import ERROR_ANALYSIS_MD, ERRORS_CSV, LABELS, PER_CLASS_CSV, REPORTS_DIR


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


def write_error_analysis(
    resumes: list[str],
    jds: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    save_path: Path = ERROR_ANALYSIS_MD,
) -> str:
    """
    Write reports/error_analysis.md from the selected model's TEST predictions.

    Every number is recomputed, so the file stays correct after retraining.
    Resume and posting text is not quoted: the dataset has no stated licence.
    Row numbers refer to the test split and to reports/misclassified.csv.
    """
    from src.baseline import overlap_score  # local import avoids a cycle

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = y_true != y_pred
    n, n_wrong = len(y_true), int(wrong.sum())
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    rows = []
    for i, label in enumerate(LABELS):
        cells = ["—" if j == i else str(cm[i, j]) for j in range(len(LABELS))]
        rows.append(f"| {label} ({cm[i].sum()}) | " + " | ".join(cells)
                    + f" | {cm[i, i]} ({cm[i, i] / cm[i].sum():.0%}) |")
    pg = int(cm[1, 2] + cm[2, 1])

    frame = pd.DataFrame({"jd": jds, "resume": resumes, "correct": ~wrong, "true": y_true})
    per_jd = frame.groupby("jd")["correct"].agg(["mean", "size"])
    per_jd["errors"] = per_jd["size"] - per_jd["mean"] * per_jd["size"]
    hardest = per_jd.sort_values("mean").head(max(1, len(per_jd) // 4))
    hardest_share = hardest["errors"].sum() / max(n_wrong, 1)

    frame["overlap"] = [overlap_score(r, j) for r, j in zip(resumes, jds)]
    overlap_means = {LABELS[k]: frame.loc[frame["true"] == k, "overlap"].mean() for k in range(3)}
    frame["length"] = frame["resume"].str.split().str.len()
    quartile = pd.qcut(frame["length"], 4, labels=False, duplicates="drop")
    length_acc = frame.groupby(quartile)["correct"].mean()

    top = np.sort(y_proba, axis=1)
    margin = top[:, -1] - top[:, -2]
    close_calls = float((margin[wrong] < 0.10).mean()) if n_wrong else 0.0

    confused = np.flatnonzero(((y_true == 1) & (y_pred == 2)) | ((y_true == 2) & (y_pred == 1)))
    confused = confused[np.argsort(-y_proba[confused].max(axis=1))][:8]
    examples = "\n".join(
        f"| {i} | {LABELS[y_true[i]]} → {LABELS[y_pred[i]]} | "
        + " / ".join(f"{y_proba[i, k]:.0%}" for k in range(3)) + " |"
        for i in confused
    )

    md = f"""# Error analysis

Generated by `python -m src.train` (or `python -m src.evaluate`) from the selected
model's predictions on the TEST split. Do not edit the numbers by hand.

Selected model: **{model_name}**, {n:,} test pairs over {len(per_jd)} job descriptions.
It gets {n_wrong:,} pairs wrong (accuracy {1 - n_wrong / n:.1%}).

## Where the errors go

| True label | predicted {LABELS[0]} | predicted {LABELS[1]} | predicted {LABELS[2]} | correct |
|---|---|---|---|---|
{chr(10).join(rows)}

**{LABELS[1]} vs. {LABELS[2]}:** {pg} errors, {pg / max(n_wrong, 1):.0%} of all errors
({cm[2, 1]} {LABELS[2]} pairs called {LABELS[1]}, {cm[1, 2]} the other way).

## Patterns

- **Shared keywords barely track the label.** Mean share of a posting's words found in
  the resume: {', '.join(f'{k} {v:.1%}' for k, v in overlap_means.items())}.
- **Errors cluster in some postings.** Accuracy per job description runs from
  {per_jd['mean'].min():.0%} to {per_jd['mean'].max():.0%} (median {per_jd['mean'].median():.0%}).
  The hardest quarter of postings ({len(hardest)} of {len(per_jd)}) accounts for
  {hardest_share:.0%} of all errors.
- **Many errors are close calls:** {close_calls:.0%} of wrong predictions had the top two
  classes within 10 percentage points of each other.
- **Resume length matters little:** accuracy across the four length quarters is
  {', '.join(f'{v:.0%}' for v in length_acc)}.

## Most confident {LABELS[1]} ↔ {LABELS[2]} errors

Probabilities are No Fit / Potential Fit / Good Fit. Look rows up in
`reports/misclassified.csv` (written locally, not committed, because it quotes the data).

| Test row | True → predicted | Probabilities |
|---|---|---|
{examples}

## Likely causes

These are interpretations from reading examples, not measured results.

1. **Labels that are hard to explain.** Some pairs look implausible when read (for
   example a QA lead labelled a Potential Fit for a computer-vision role). How the
   labels were made is undocumented.
2. **Postings padded with company and benefits text**, which crowds out requirements.
3. **No sense of seniority or years of experience** in word-based features.
4. **Every test posting is new.** The model has seen the test resumes with other
   postings, but never these postings, and many predictions are close to a tie.
"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(md, encoding="utf-8")
    print(f"  Error analysis saved -> {save_path}")
    return md


def save_per_class_metrics(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    csv_path: Path = PER_CLASS_CSV,
) -> pd.DataFrame:
    """
    Precision, recall, F1 and support for every class and every model.

    Macro scores hide which class a model fails on; Good Fit recall in
    particular is the number the error analysis discusses.
    """
    rows = []
    for name, y_pred in predictions.items():
        p, r, f, s = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(len(LABELS))), zero_division=0
        )
        for i, label in enumerate(LABELS):
            rows.append({
                "model": name,
                "class": label,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            })
    df = pd.DataFrame(rows)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"  Per-class metrics saved -> {csv_path}")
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

    test_resumes = test_df["resume_text"].tolist()
    test_jds = test_df["job_description_text"].tolist()
    export_misclassified(test_resumes, test_jds, y_test, y_pred, y_proba)
    if y_proba is not None:
        write_error_analysis(test_resumes, test_jds, y_test, y_pred, y_proba, selected_name)
    if "test_predictions" in artefacts:
        save_per_class_metrics(y_test, artefacts["test_predictions"])
    print("evaluate.py OK")
