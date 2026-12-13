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

# Words that appear in postings but name no requirement. They are hidden from the
# lists shown to the student only: Model A's features are not affected.
FILLER = frozenset("""
    abilities ability able applicant applicants apply base benefits best bonus
    candidate candidates career careers company compensation competitive day
    description diverse eligible employee employees employer employment equal
    excellent experience experienced field gender good great helpful holidays https
    inclusive including job jobs join knowledge live ll location long looking need
    needed opportunities opportunity paid pay plus position preferred previous
    proficient protected qualifications range relevant required requirements
    responsibilities responsibility role roles salary seeking sick skill skills
    strong team term time today values way work working www year years
""".split()) | frozenset("""
    401k accommodation accommodations affirmative citizenship dental disabilities
    disability eeo genetic hiring hourly inc llc marital orientation parental perks
    pto religion reimbursement retirement sexual tuition vacation veteran
    veterans wellness
""".split())
# The second group is pay, benefits and equal-opportunity wording, which the error
# analysis found crowding out real requirements. Words that also name skills or
# fields ("vision" as in computer vision, "race" as in race condition, "medical",
# "insurance", "action") are deliberately left out, because a pair containing a
# filler word is hidden too.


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


def _is_requirement(term: str) -> bool:
    """False for filler, bare numbers, and word pairs containing either."""
    return not any(word in FILLER or word.isdigit() for word in term.split())


def explain_terms(
    resume_text: str,
    jd_text: str,
    vectorizer: TfidfVectorizer,
    top_k: int = TOP_JD_TERMS,
) -> tuple[list[str], list[str]]:
    """
    The matched / missing lists shown to the student.

    Same ranking and matching as matched_and_missing_terms, but filler is removed
    before the top-k cut, so real terms move up into the freed places.
    """
    ranked = get_jd_top_terms(jd_text, vectorizer, top_k=len(vectorizer.vocabulary_))
    terms = [t for t in ranked if _is_requirement(t)][:top_k]
    present = set(vectorizer.build_analyzer()(resume_text))
    return [t for t in terms if t in present], [t for t in terms if t not in present]


def matched_and_missing_terms(
    resume_text: str,
    jd_text: str,
    vectorizer: TfidfVectorizer,
    top_k: int = TOP_JD_TERMS,
) -> tuple[list[str], list[str]]:
    """
    Split the JD's top TF-IDF terms into matched vs missing relative to the resume.

    A term is "matched" only if the resume contains it as a whole word (or whole
    word pair). The resume goes through the vectorizer's own analyzer, so "ad"
    does not match "adapt" and bigrams are built the same way on both sides.

    Returns
    -------
    matched, missing : list[str]
    """
    top_terms = get_jd_top_terms(jd_text, vectorizer, top_k=top_k)
    present = set(vectorizer.build_analyzer()(resume_text))

    matched = [t for t in top_terms if t in present]
    missing = [t for t in top_terms if t not in present]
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

    matched, missing = explain_terms(sample_resume, sample_jd, vectorizer)
    print("Matched terms:", matched)
    print("Missing terms:", missing)
    print("explain.py OK")
