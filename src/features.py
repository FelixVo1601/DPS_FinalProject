"""
Feature engineering for resume-job fit models.

Model A (TF-IDF):
  resume TF-IDF + JD TF-IDF + pair features
  (cosine similarity, shared-term count, share of JD top-20 terms in resume)
  Implemented as a scikit-learn transformer so that cross-validation refits the
  vectorizer and scaler inside every training fold.

Model B (embeddings):
  [resume embedding, JD embedding, |difference|, element-wise product, cosine]
  Long texts are split into chunks that fit the model's token limit (with a small
  overlap), embedded, then averaged. Embeddings are cached under data/.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.config import (
    CHUNK_OVERLAP_TOKENS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CACHE_TEST,
    EMBEDDING_CACHE_TRAIN,
    EMBEDDING_MODEL_NAME,
    RANDOM_SEED,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from src.explain import matched_and_missing_terms
from src.tokens import tokenize


# ===========================================================================
# TF-IDF features (Model A)
# ===========================================================================

def fit_tfidf_vectorizer(
    resumes: list[str],
    jds: list[str],
    verbose: bool = False,
) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on the TRAINING resume + JD text given to it.

    During cross-validation this is only the training part of each fold.
    """
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )
    vectorizer.fit(list(resumes) + list(jds))
    if verbose:
        print(f"  TF-IDF vocab size: {len(vectorizer.vocabulary_):,}")
    return vectorizer


def pairs_frame(resumes: list[str], jds: list[str]) -> pd.DataFrame:
    """The input format of TfidfPairFeatures."""
    return pd.DataFrame({"resume": list(resumes), "jd": list(jds)})


def _transform_unique(vectorizer: TfidfVectorizer, texts: pd.Series) -> sparse.csr_matrix:
    """Vectorize each distinct text once; the dataset repeats texts many times."""
    codes, unique = pd.factorize(texts)
    return vectorizer.transform(unique)[codes]


class TfidfPairFeatures(BaseEstimator, TransformerMixin):
    """[resume_tfidf | jd_tfidf | cosine, shared-term count, JD top-term coverage]."""

    def fit(self, X: pd.DataFrame, y=None) -> "TfidfPairFeatures":
        self.vectorizer_ = fit_tfidf_vectorizer(X["resume"], X["jd"])
        self.scaler_ = StandardScaler().fit(self._pair_features(X)[2])
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        resume_mat, jd_mat, pair = self._pair_features(X)
        pair_sparse = sparse.csr_matrix(self.scaler_.transform(pair))
        return sparse.hstack([resume_mat, jd_mat, pair_sparse], format="csr")

    def _pair_features(self, X: pd.DataFrame):
        resume_mat = _transform_unique(self.vectorizer_, X["resume"])
        jd_mat = _transform_unique(self.vectorizer_, X["jd"])
        # TF-IDF rows are L2-normalized, so the dot product is the cosine.
        cosine = np.asarray(resume_mat.multiply(jd_mat).sum(axis=1)).ravel()

        tokens: dict[str, set[str]] = {}
        coverage_cache: dict[tuple[str, str], float] = {}
        shared, coverage = [], []
        for resume, jd in zip(X["resume"], X["jd"]):
            for text in (resume, jd):
                if text not in tokens:
                    tokens[text] = set(tokenize(text))
            shared.append(len(tokens[resume] & tokens[jd]))
            if (resume, jd) not in coverage_cache:
                matched, missing = matched_and_missing_terms(resume, jd, self.vectorizer_)
                total = len(matched) + len(missing)
                coverage_cache[(resume, jd)] = len(matched) / total if total else 0.0
            coverage.append(coverage_cache[(resume, jd)])

        return resume_mat, jd_mat, np.column_stack([cosine, shared, coverage])


# ===========================================================================
# Embedding features (Model B)
# ===========================================================================

def chunk_text(
    text: str,
    tokenizer,
    max_tokens: int,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """
    Split text into overlapping chunks of at most `max_tokens` word pieces.

    all-MiniLM-L6-v2 truncates at 256 word pieces. Counting words is not enough:
    a 200-word resume chunk is usually longer than that.
    """
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )["offset_mapping"]
    if len(offsets) <= max_tokens:
        return [text]

    def starts_word(i: int) -> bool:
        return offsets[i][0] == 0 or text[offsets[i][0] - 1].isspace()

    chunks = []
    start = 0
    while True:
        end = min(start + max_tokens, len(offsets))
        if end < len(offsets):
            cut = end
            while cut > start + 1 and not starts_word(cut):
                cut -= 1
            if cut > start + 1:
                end = cut
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == len(offsets):
            return chunks
        start = max(end - overlap, start + 1)
        while start < end and not starts_word(start):
            start += 1


def load_embedding_model():
    """Lazy-load the sentence-transformers model, preferring the local copy."""
    from sentence_transformers import SentenceTransformer

    print(f"  Loading embedding model '{EMBEDDING_MODEL_NAME}' ...")
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)  # first use: download


def embed_texts(
    texts: list[str],
    model=None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """
    Embed a list of texts with chunking + mean pooling.

    Returns
    -------
    np.ndarray of shape (n_texts, embedding_dim)
    """
    if model is None:
        model = load_embedding_model()

    unique = list(dict.fromkeys(texts))
    max_tokens = model.max_seq_length - 2  # room for [CLS] and [SEP]
    chunked = [chunk_text(t, model.tokenizer, max_tokens) for t in unique]

    chunk_embs = model.encode(
        [c for chunks in chunked for c in chunks],
        batch_size=batch_size,
        show_progress_bar=len(unique) > 1,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    # Average chunks belonging to the same text
    vectors = {}
    start = 0
    for text, chunks in zip(unique, chunked):
        vectors[text] = chunk_embs[start : start + len(chunks)].mean(axis=0)
        start += len(chunks)
    return np.vstack([vectors[t] for t in texts]).astype(np.float32)


def build_embedding_features(
    resume_embs: np.ndarray,
    jd_embs: np.ndarray,
) -> np.ndarray:
    """
    Stack [resume | jd | |resume - jd| | resume * jd | cosine] into a dense matrix.

    The difference and product terms are the usual way to let a classifier
    compare two texts dimension by dimension; with only the two embeddings side
    by side, a linear model cannot express "how close are they" except through
    the single cosine value. The comparison terms use unit-length vectors so
    that long and short texts are on the same scale.
    """
    r_norm = resume_embs / (np.linalg.norm(resume_embs, axis=1, keepdims=True) + 1e-9)
    j_norm = jd_embs / (np.linalg.norm(jd_embs, axis=1, keepdims=True) + 1e-9)
    cos = np.sum(r_norm * j_norm, axis=1, keepdims=True)

    return np.hstack(
        [resume_embs, jd_embs, np.abs(r_norm - j_norm), r_norm * j_norm, cos]
    ).astype(np.float32)


def _cache_key(resumes: list[str], jds: list[str]) -> str:
    """Changes whenever the texts, the model or the chunking change."""
    digest = hashlib.sha256(f"{EMBEDDING_MODEL_NAME}|tokens|{CHUNK_OVERLAP_TOKENS}".encode())
    for text in (*resumes, *jds):
        digest.update(text.encode("utf-8", "replace"))
        digest.update(b"\0")
    return digest.hexdigest()


def get_or_create_embeddings(
    resumes: list[str],
    jds: list[str],
    cache_path: Path,
    model=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (resume_embs, jd_embs), loading from cache_path if it still matches.
    Otherwise compute, save, and return.
    """
    cache_path = Path(cache_path)
    key = _cache_key(resumes, jds)
    if cache_path.exists():
        data = np.load(cache_path)
        if "key" in data and str(data["key"]) == key:
            print(f"  Loading cached embeddings from {cache_path} ...")
            return data["resume_embs"], data["jd_embs"]
        print(f"  Cache {cache_path.name} is out of date; recomputing ...")

    if model is None:
        model = load_embedding_model()

    print(f"  Embedding {len(resumes):,} resumes ...")
    resume_embs = embed_texts(resumes, model=model)
    print(f"  Embedding {len(jds):,} job descriptions ...")
    jd_embs = embed_texts(jds, model=model)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, resume_embs=resume_embs, jd_embs=jd_embs, key=key)
    print(f"  Cached embeddings -> {cache_path}")
    return resume_embs, jd_embs


def prepare_embedding_matrices(
    resumes: list[str],
    jds: list[str],
    split: str,
    model=None,
) -> np.ndarray:
    """Embedding feature matrix for one split ('train' or 'test'), using the disk cache."""
    np.random.seed(RANDOM_SEED)
    cache = {"train": EMBEDDING_CACHE_TRAIN, "test": EMBEDDING_CACHE_TEST}[split]
    r_embs, j_embs = get_or_create_embeddings(resumes, jds, cache, model=model)
    features = build_embedding_features(r_embs, j_embs)
    print(f"  Embedding feature shape ({split}): {features.shape}")
    return features


# ---------------------------------------------------------------------------
# Allow: python -m src.features  (smoke test on a tiny sample)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data import prepare_data

    train_df, _, _, _, _ = prepare_data(clean=True)
    sample = train_df.head(200)

    print("\n=== TF-IDF smoke test ===")
    X = pairs_frame(sample["resume_text"], sample["job_description_text"])
    print(f"  TF-IDF feature matrix: {TfidfPairFeatures().fit_transform(X).shape}")

    print("\n=== Embedding smoke test (20 pairs) ===")
    model = load_embedding_model()
    r_emb = embed_texts(sample["resume_text"].tolist()[:20], model=model)
    j_emb = embed_texts(sample["job_description_text"].tolist()[:20], model=model)
    print(f"  Embedding feature matrix: {build_embedding_features(r_emb, j_emb).shape}")
    print("features.py OK")
