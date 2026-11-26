"""
Matched / missing term explanation for a resume-JD pair.

Uses the TF-IDF vectorizer fitted on TRAINING data only.
For a given pair, take the JD's highest-weighted TF-IDF terms (up to 20):
  - "matched"  = term appears in the resume
  - "missing"  = term does not appear in the resume
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import TOP_JD_TERMS


def get_jd_top_terms(
    jd_text: str,
    vectorizer: TfidfVectorizer,
    top_k: int = TOP_JD_TERMS,
) -> list[str]:
    """
    Return the JD's top-k terms ranked by TF-IDF weight (descending).

    Multi-word n-grams from the vectorizer vocabulary are included.
    """
    vec = vectorizer.transform([jd_text])
    row = vec.toarray().ravel()
    if row.max() == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    top_idx = row.argsort()[::-1][:top_k]
    terms = [feature_names[i] for i in top_idx if row[i] > 0]
    return terms


def matched_and_missing_terms(
    resume_text: str,
    jd_text: str,
    vectorizer: TfidfVectorizer,
    top_k: int = TOP_JD_TERMS,
) -> tuple[list[str], list[str]]:
    """
    Split the JD's top TF-IDF terms into matched vs missing relative to the resume.

    A term is "matched" if it appears as a substring in the (cleaned) resume text.
    This works for both unigrams and bigrams produced by the vectorizer.

    Returns
    -------
    matched, missing : list[str]
    """
    top_terms = get_jd_top_terms(jd_text, vectorizer, top_k=top_k)
    resume_lower = resume_text.lower()

    matched: list[str] = []
    missing: list[str] = []
    for term in top_terms:
        if term in resume_lower:
            matched.append(term)
        else:
            missing.append(term)
    return matched, missing


# ---------------------------------------------------------------------------
# Allow: python -m src.explain
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import joblib

    from src.cleaning import clean_text
    from src.config import SELECTED_MODEL_PATH

    if not SELECTED_MODEL_PATH.exists():
        print("No saved model. Run `python -m src.train` first.")
        raise SystemExit(1)

    bundle = joblib.load(SELECTED_MODEL_PATH)
    vectorizer = bundle["vectorizer"]

    sample_resume = clean_text(
        "Experienced data analyst with Python, SQL, Tableau, and machine learning. "
        "Built dashboards and predictive models for retail clients."
    )
    sample_jd = clean_text(
        "Looking for a Data Scientist skilled in Python, TensorFlow, deep learning, "
        "SQL, cloud (AWS), and communication skills. PhD preferred."
    )

    matched, missing = matched_and_missing_terms(sample_resume, sample_jd, vectorizer)
    print("Matched terms:", matched)
    print("Missing terms:", missing)
    print("explain.py OK")
