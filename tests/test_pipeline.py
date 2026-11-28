"""Run with: python -m pytest"""

import pytest

from src.cleaning import clean_text
from src.config import LABELS, SELECTED_MODEL_PATH
from src.explain import FILLER, explain_terms, matched_and_missing_terms
from src.features import (
    TfidfPairFeatures,
    chunk_text,
    fit_tfidf_vectorizer,
    load_embedding_model,
    pairs_frame,
)
from src.swap_test import SCHOOL_RE
from src.tokens import tokenize
from src.train import _cv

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


@pytest.mark.skipif(not SELECTED_MODEL_PATH.exists(), reason="run python -m src.train first")
def test_saved_model_predicts():
    from src.predict import predict_fit

    result = predict_fit(RESUME, JD)
    assert result["label"] in LABELS
    assert sum(result["confidence"].values()) == pytest.approx(1.0)
    assert "python" in result["matched_terms"]
