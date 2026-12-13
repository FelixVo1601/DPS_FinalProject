"""
Keyword-overlap baseline (no machine learning).

Score = share of the job description's unique non-stopword terms that also
appear in the resume. Two thresholds (chosen on TRAIN only via grid search over
quantiles of the training scores, maximizing macro F1) map the score to
No Fit / Potential Fit / Good Fit.

A majority-class reference ("always No Fit") is also provided, so the report
can show how much accuracy alone is worth on this imbalanced dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import f1_score

from src.config import BASELINE_PATH, LABELS, RANDOM_SEED
from src.tokens import tokenize

STOPWORDS = frozenset(ENGLISH_STOP_WORDS)


def _unique_content_terms(text: str) -> set[str]:
    """Return unique non-stopword tokens from cleaned lowercase text."""
    return {t for t in tokenize(text) if t not in STOPWORDS}


def overlap_score(resume_text: str, jd_text: str) -> float:
    """
    Fraction of JD unique content terms that appear in the resume.

    Returns 0.0 if the JD has no content terms.
    """
    jd_terms = _unique_content_terms(jd_text)
    if not jd_terms:
        return 0.0
    resume_terms = _unique_content_terms(resume_text)
    shared = jd_terms & resume_terms
    return len(shared) / len(jd_terms)


@dataclass
class BaselineClassifier:
    """
    Three-way classifier driven by two thresholds on the overlap score.

    Prediction rule
    ---------------
    score < t_low          → No Fit (0)
    t_low <= score < t_high → Potential Fit (1)
    score >= t_high        → Good Fit (2)
    """

    t_low: float
    t_high: float
    labels: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.labels is None:
            self.labels = list(LABELS)
        if not (0.0 <= self.t_low < self.t_high <= 1.0):
            raise ValueError(f"Invalid thresholds: t_low={self.t_low}, t_high={self.t_high}")

    def score(self, resume_text: str, jd_text: str) -> float:
        return overlap_score(resume_text, jd_text)

    def predict_one(self, resume_text: str, jd_text: str) -> int:
        s = self.score(resume_text, jd_text)
        if s < self.t_low:
            return 0  # No Fit
        if s < self.t_high:
            return 1  # Potential Fit
        return 2  # Good Fit

    def predict(self, resumes: list[str] | np.ndarray, jds: list[str] | np.ndarray) -> np.ndarray:
        return np.array(
            [self.predict_one(r, j) for r, j in zip(resumes, jds)],
            dtype=int,
        )

    def predict_proba(self, resumes: list[str] | np.ndarray, jds: list[str] | np.ndarray) -> np.ndarray:
        """
        Soft probabilities derived from distance to thresholds.
        Not calibrated — only for a crude confidence display.
        """
        probs = []
        for r, j in zip(resumes, jds):
            s = self.score(r, j)
            # Soft assignment based on how close the score is to each band centre
            centres = np.array([self.t_low / 2, (self.t_low + self.t_high) / 2, (self.t_high + 1) / 2])
            dist = np.abs(centres - s)
            soft = 1.0 / (dist + 1e-6)
            soft = soft / soft.sum()
            probs.append(soft)
        return np.asarray(probs)


def threshold_candidates(scores: np.ndarray, n_grid: int = 41) -> np.ndarray:
    """
    Candidate thresholds at evenly spaced quantiles of the training scores.

    Overlap scores sit in a narrow band (mean about 0.18), so an even grid over
    [0, 1] would put most candidates where no score lies. Quantiles put every
    candidate where the data actually is.
    """
    qs = np.quantile(scores, np.linspace(0.0, 1.0, n_grid))
    # Keep thresholds strictly inside (0, 1] so the classifier's check passes.
    return np.unique(np.clip(qs, 1e-6, 1.0))


def tune_thresholds(
    resumes: list[str] | np.ndarray,
    jds: list[str] | np.ndarray,
    y_true: np.ndarray,
    n_grid: int = 41,
) -> BaselineClassifier:
    """
    Grid-search two thresholds on TRAINING data only, maximizing macro F1.

    Parameters
    ----------
    resumes, jds : training texts (already cleaned)
    y_true       : integer labels
    n_grid       : number of quantiles of the training scores to try
    """
    print("Computing overlap scores on training data ...")
    scores = np.array([overlap_score(r, j) for r, j in zip(resumes, jds)])
    print(f"  Score stats - min={scores.min():.3f}, mean={scores.mean():.3f}, max={scores.max():.3f}")

    candidates = threshold_candidates(scores, n_grid)
    best_f1 = -1.0
    best_pair = (float(candidates[0]), float(candidates[-1]))

    print(f"Grid-searching thresholds ({len(candidates)} quantile candidates, TRAIN only) ...")
    for i, t_low in enumerate(candidates):
        for t_high in candidates[i + 1 :]:
            pred = np.where(scores < t_low, 0, np.where(scores < t_high, 1, 2))
            f1 = f1_score(y_true, pred, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (float(t_low), float(t_high))

    clf = BaselineClassifier(t_low=best_pair[0], t_high=best_pair[1])
    print(f"  Best thresholds: t_low={clf.t_low:.3f}, t_high={clf.t_high:.3f}  (train macro F1={best_f1:.4f})")
    return clf


def fit_baseline(
    resumes: list[str] | np.ndarray,
    jds: list[str] | np.ndarray,
    y_true: np.ndarray,
    save: bool = True,
) -> BaselineClassifier:
    """Tune thresholds on train and optionally save the baseline to disk."""
    np.random.seed(RANDOM_SEED)
    clf = tune_thresholds(resumes, jds, y_true)
    if save:
        joblib.dump(clf, BASELINE_PATH)
        print(f"  Saved baseline -> {BASELINE_PATH}")
    return clf


def majority_class(y_train: np.ndarray) -> int:
    """The most frequent training label (No Fit on this dataset)."""
    return int(np.bincount(np.asarray(y_train, dtype=int)).argmax())


def load_baseline() -> BaselineClassifier:
    """Load a previously saved baseline classifier."""
    return joblib.load(BASELINE_PATH)


# ---------------------------------------------------------------------------
# Allow: python -m src.baseline
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.metrics import classification_report

    from src.data import prepare_data

    train_df, test_df, y_train, y_test, _ = prepare_data(clean=True)

    clf = fit_baseline(
        train_df["resume_text"].tolist(),
        train_df["job_description_text"].tolist(),
        y_train,
        save=True,
    )

    # Quick peek on TRAIN only (not used for selection of ML models)
    train_pred = clf.predict(
        train_df["resume_text"].tolist(),
        train_df["job_description_text"].tolist(),
    )
    print("\n--- Train classification report (baseline) ---")
    print(classification_report(y_train, train_pred, target_names=LABELS, digits=3))
    print("Baseline module OK. (Test evaluation happens later in train/evaluate.)")
