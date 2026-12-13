"""
Predict resume-job fit for a single (resume, JD) pair.

Loads the CV-selected model saved by train.py and builds the correct
feature type (TF-IDF or embeddings) depending on which model won.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np

from src.cleaning import clean_text
from src.config import LABELS, SELECTED_MODEL_PATH
from src.explain import explain_terms
from src.features import (
    build_embedding_features,
    embed_texts,
    load_embedding_model,
    pairs_frame,
)


@lru_cache(maxsize=1)
def load_model_bundle() -> dict[str, Any]:
    """Load the saved selected-model bundle (cached in-process)."""
    if not SELECTED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {SELECTED_MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(SELECTED_MODEL_PATH)


@lru_cache(maxsize=1)
def _get_embedding_model():
    """Lazy-load sentence-transformers model (only needed if Model B won)."""
    return load_embedding_model()


def _features_embedding(resume: str, jd: str) -> np.ndarray:
    model = _get_embedding_model()
    r_emb = embed_texts([resume], model=model)
    j_emb = embed_texts([jd], model=model)
    return build_embedding_features(r_emb, j_emb)


def model_inputs(model_type: str, resume_text: str, jd_text: str):
    """The input a saved estimator of `model_type` expects, for CLEANED text."""
    if model_type == "tfidf":
        # The saved estimator is a pipeline that builds its own features.
        return pairs_frame([resume_text], [jd_text])
    if model_type == "embedding":
        return _features_embedding(resume_text, jd_text)
    raise ValueError(f"Unknown model_type: {model_type}")


def predict_fit(
    resume_text: str,
    jd_text: str,
    *,
    already_clean: bool = False,
) -> dict[str, Any]:
    """
    Predict fit label, class probabilities, and matched/missing terms.

    Parameters
    ----------
    resume_text, jd_text : str
        Raw or cleaned text.
    already_clean : bool
        If False (default), apply the same cleaning/PII removal used in training.

    Returns
    -------
    dict with keys:
        label          : str  ("No Fit" | "Potential Fit" | "Good Fit")
        confidence     : dict[str, float]  class -> probability
        matched_terms  : list[str]
        missing_terms  : list[str]
        model_name     : str
    """
    bundle = load_model_bundle()

    if not already_clean:
        resume_text = clean_text(resume_text)
        jd_text = clean_text(jd_text)

    X = model_inputs(bundle["model_type"], resume_text, jd_text)
    estimator = bundle["estimator"]
    pred_id = int(estimator.predict(X)[0])
    proba = estimator.predict_proba(X)[0]

    confidence = {LABELS[i]: float(proba[i]) for i in range(len(LABELS))}
    matched, missing = explain_terms(resume_text, jd_text, bundle["vectorizer"])

    return {
        "label": LABELS[pred_id],
        "confidence": confidence,
        "matched_terms": matched,
        "missing_terms": missing,
        "model_name": bundle["model_name"],
    }


# ---------------------------------------------------------------------------
# Allow: python -m src.predict
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_resume = (
        "Data analyst with 3 years of experience in Python, SQL, pandas, "
        "and Tableau. Built ETL pipelines and dashboards for e-commerce."
    )
    sample_jd = (
        "We need a Data Analyst proficient in Python, SQL, and data visualization. "
        "Experience with Tableau or Power BI required. Knowledge of statistics a plus."
    )

    result = predict_fit(sample_resume, sample_jd)
    print(f"Model : {result['model_name']}")
    print(f"Label : {result['label']}")
    print("Confidence:")
    for k, v in result["confidence"].items():
        print(f"  {k:15s}: {v:.3f}")
    print(f"Matched: {result['matched_terms']}")
    print(f"Missing: {result['missing_terms']}")
    print("predict.py OK")
