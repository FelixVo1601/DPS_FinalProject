"""Run with: python -m pytest"""

import numpy as np
import pytest

from src.baseline import majority_class, threshold_candidates
from src.cleaning import clean_text
from src.config import LABELS, SELECTED_MODEL_PATH
from src.evaluate import write_error_analysis
from src.explain import FILLER, explain_terms, matched_and_missing_terms
from src.features import (
    TfidfPairFeatures,
    build_embedding_features,
    chunk_text,
    fit_tfidf_vectorizer,
    load_embedding_model,
    pairs_frame,
)
from src.swap_test import SCHOOL_RE, identity_vocabulary_coverage
from src.tokens import tokenize
from src.train import _cv, params_on_grid_edge

RESUME = ("software developer with python, c++ and sql. adapted legacy services, "
          "defined rest apis and used git and docker.")
JD = "ad service developer: python, c++, c#, docker, kubernetes and fine sql."


def test_technical_terms_are_kept():
    assert tokenize("C++, C#, .NET, Node.js; improvement.participate") == [
        "c++", "c#", ".net", "node.js", "improvement", "participate"]


def test_terms_match_whole_words_only():
    vectorizer = fit_tfidf_vectorizer([RESUME, JD], [RESUME, JD])
    matched, missing = matched_and_missing_terms(RESUME, JD, vectorizer)
    assert {"python", "c++", "docker", "sql"} <= set(matched)
    # "ad", "fine" and "service" only occur inside adapted, defined and services.
    assert not {"ad", "fine", "service"} & set(matched)


def test_filler_is_hidden_from_the_student_but_not_from_the_model():
    jd = "need python and sql required, knowledge of docker a plus. great salary, 401 benefits."
    vectorizer = fit_tfidf_vectorizer([jd, RESUME], [jd, RESUME])
    matched, missing = explain_terms(RESUME, jd, vectorizer)
    shown = matched + missing
    assert {"python", "sql", "docker"} <= set(shown)
    assert not {word for term in shown for word in term.split()} & (FILLER | {"401"})
    assert len(shown) <= 20
    # Model A's coverage feature still uses the unfiltered terms it was trained on.
    assert "salary" in sum(matched_and_missing_terms(RESUME, jd, vectorizer), [])


@pytest.mark.parametrize("pii", [
    "416-555-0199", "(416) 555-0199", "+1 416 555 0199", "+44 20 7946 0958", "jane@x.com"])
def test_pii_is_removed(pii):
    assert clean_text(f"call {pii} today") == "call today"


@pytest.mark.parametrize("text", ["08/2014-05/2015", "account 123456789012345", "2010 - 2013"])
def test_other_numbers_are_kept(text):
    assert clean_text(text) == text


def test_cv_folds_never_share_a_job_description():
    jds = [f"job {i % 20}" for i in range(200)]
    y = [i % 3 for i in range(200)]
    for train_idx, valid_idx in _cv(jds, y):
        assert not {jds[i] for i in train_idx} & {jds[i] for i in valid_idx}


def test_model_a_features_are_fitted_only_on_the_rows_given():
    X = pairs_frame(["python sql developer"] * 2 + ["unseenword unseenword"],
                    ["python developer"] * 2 + ["unseenword job"])
    features = TfidfPairFeatures().fit(X.iloc[:2])
    assert "unseenword" not in features.vectorizer_.vocabulary_
    assert features.transform(X).shape[0] == 3


def test_chunks_fit_the_embedding_model():
    model = load_embedding_model()
    text = "developed internationalization microservices with kubernetes and postgresql. " * 200
    chunks = chunk_text(text.strip(), model.tokenizer, model.max_seq_length - 2)
    assert len(chunks) > 1
    assert all(len(model.tokenizer(c)["input_ids"]) <= model.max_seq_length for c in chunks)
    assert set(" ".join(chunks).split()) == set(text.split())  # no word cut in half


@pytest.mark.parametrize("before, after", [
    ("Computer Science EngineeringKakatiya University", "Computer Science EngineeringX"),
    ("Studied at University of Cincinnati Bachelor", "Studied at X Bachelor"),
    ("Bachelor of Arts, Economics Marshall University", "Bachelor of Arts, Economics X"),
])
def test_school_swap_leaves_other_content_alone(before, after):
    assert SCHOOL_RE.sub("X", before) == after


def test_baseline_candidates_lie_where_the_scores_are():
    scores = np.random.default_rng(0).uniform(0.10, 0.30, 500)
    candidates = threshold_candidates(scores)
    assert scores.min() <= candidates.min() and candidates.max() <= scores.max()
    assert np.all(np.diff(candidates) > 0)
    assert len(candidates) > 30  # the old even grid had 5 points in [0.10, 0.30]


def test_majority_class_is_most_frequent_label():
    assert majority_class(np.array([0, 0, 0, 1, 2, 2])) == 0


def test_embedding_features_compare_the_two_texts():
    r = np.array([[1.0, 0.0], [0.0, 2.0]])
    j = np.array([[1.0, 0.0], [2.0, 0.0]])
    X = build_embedding_features(r, j)
    assert X.shape == (2, 4 * 2 + 1)  # resume, jd, |diff|, product, cosine
    assert X[:, -1] == pytest.approx([1.0, 0.0])  # identical, then orthogonal
    assert X[0, 4:6] == pytest.approx([0.0, 0.0])  # no difference for identical texts


def test_benefits_wording_is_hidden_but_skill_phrases_are_kept():
    jd = ("computer vision engineer: pytorch, medical imaging, race conditions. dental, "
          "401k, pto, tuition reimbursement. eeo employer: religion, veteran status.")
    vectorizer = fit_tfidf_vectorizer([jd, RESUME], [jd, RESUME])
    # Many terms tie on weight here, so look at all of them, not the top 20.
    matched, missing = explain_terms(RESUME, jd, vectorizer, top_k=500)
    shown = matched + missing
    assert {"computer vision", "medical imaging", "race conditions", "pytorch"} <= set(shown)
    assert not {"dental", "401k", "pto", "tuition", "eeo", "religion", "veteran"} & set(shown)


def test_grid_edge_is_reported():
    grid = {"C": [0.01, 0.1, 1.0], "solver": ["lbfgs", "saga"]}
    assert params_on_grid_edge({"C": 0.01, "solver": "lbfgs"}, grid) == ["C=0.01"]
    assert params_on_grid_edge({"C": 0.1, "solver": "saga"}, grid) == []


def test_swap_vocabulary_coverage_counts_only_known_words():
    vectorizer = fit_tfidf_vectorizer(["university toronto python"] * 2, ["python"] * 2)
    coverage = identity_vocabulary_coverage(vectorizer)
    assert set(coverage["in_vocabulary"]) == {"university", "toronto"}
    assert 0 < coverage["share_in_vocabulary"] < 1


def test_error_analysis_is_written_from_predictions(tmp_path):
    rng = np.random.default_rng(1)
    n = 60
    y_true = np.arange(n) % 3
    y_pred = np.where(rng.random(n) < 0.6, y_true, (y_true + 1) % 3)
    proba = np.full((n, 3), 0.2)
    proba[np.arange(n), y_pred] = 0.6
    resumes = [f"python developer {i}" for i in range(n)]
    jds = [f"posting {i % 6} python sql" for i in range(n)]
    path = tmp_path / "errors.md"
    md = write_error_analysis(resumes, jds, y_true, y_pred, proba, "Test model", save_path=path)
    assert path.read_text(encoding="utf-8") == md
    assert f"It gets {int((y_true != y_pred).sum())} pairs wrong" in md
    assert "over 6 job descriptions" in md


@pytest.mark.skipif(not SELECTED_MODEL_PATH.exists(), reason="run python -m src.train first")
def test_saved_model_predicts():
    from src.predict import predict_fit

    result = predict_fit(RESUME, JD)
    assert result["label"] in LABELS
    assert sum(result["confidence"].values()) == pytest.approx(1.0)
    assert "python" in result["matched_terms"]
