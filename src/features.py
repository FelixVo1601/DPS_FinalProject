"""
Feature engineering for resume-job fit models.

Model A (TF-IDF):
  resume TF-IDF + JD TF-IDF + pair features
  (cosine similarity, shared-term count, share of JD top-20 terms in resume)

Model B (embeddings):
  [resume embedding, JD embedding, cosine similarity]
  Long texts are chunked (~200 words, small overlap), embedded, then averaged.
  Embeddings are cached under data/ so re-runs are fast.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.config import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CACHE_TEST,
    EMBEDDING_CACHE_TRAIN,
    EMBEDDING_MODEL_NAME,
    RANDOM_SEED,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TOP_JD_TERMS,
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


# ===========================================================================
# TF-IDF features (Model A)
# ===========================================================================

def fit_tfidf_vectorizer(
    resumes: list[str],
    jds: list[str],
) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on TRAINING resume + JD text only.

    Fitting on both sides of each training pair is fine (no test leakage)
    and gives the vectorizer exposure to vocabulary from both document types.
    """
    corpus = list(resumes) + list(jds)
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )
    vectorizer.fit(corpus)
    print(f"  TF-IDF vocab size: {len(vectorizer.vocabulary_):,}")
    return vectorizer


def _shared_term_count(resume: str, jd: str) -> int:
    """Count unique alphanumeric tokens shared between resume and JD."""
    r_terms = set(TOKEN_RE.findall(resume.lower()))
    j_terms = set(TOKEN_RE.findall(jd.lower()))
    return len(r_terms & j_terms)


def _jd_top_term_coverage(
    resume: str,
    jd_vec: sparse.spmatrix,
    feature_names: np.ndarray,
    top_k: int = TOP_JD_TERMS,
) -> float:
    """
    Share of the JD's top-k TF-IDF-weighted terms that appear in the resume.

    jd_vec is a 1 x n_features sparse row for this JD.
    """
    row = jd_vec.toarray().ravel()
    if row.max() == 0:
        return 0.0

    # Indices of the top-k non-zero weights
    top_idx = np.argsort(row)[::-1][:top_k]
    top_terms = [feature_names[i] for i in top_idx if row[i] > 0]
    if not top_terms:
        return 0.0

    resume_lower = resume.lower()
    # For multi-word n-grams, check substring presence
    matched = sum(1 for t in top_terms if t in resume_lower)
    return matched / len(top_terms)


def build_tfidf_features(
    resumes: list[str],
    jds: list[str],
    vectorizer: TfidfVectorizer,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
) -> tuple[sparse.csr_matrix, StandardScaler]:
    """
    Build Model A feature matrix.

    Features = [resume_tfidf | jd_tfidf | pair_features]
    where pair_features = [cosine_sim, shared_term_count, jd_top_term_coverage]
    and the 3 pair features are StandardScaler'd.

    Parameters
    ----------
    fit_scaler : bool
        If True, fit the scaler on these pair features (TRAIN only).
        If False, transform with the provided fitted scaler.
    """
    resume_mat = vectorizer.transform(resumes)
    jd_mat = vectorizer.transform(jds)
    feature_names = vectorizer.get_feature_names_out()

    n = len(resumes)
    # Cosine similarity between matching resume/JD rows (element-wise)
    # Computing row-by-row avoids a huge dense n x n matrix
    cos_sims = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cos_sims[i] = float(cosine_similarity(resume_mat[i], jd_mat[i])[0, 0])

    shared_counts = np.array(
        [_shared_term_count(r, j) for r, j in zip(resumes, jds)],
        dtype=np.float64,
    )
    top_cov = np.array(
        [
            _jd_top_term_coverage(r, jd_mat[i], feature_names)
            for i, (r, _) in enumerate(zip(resumes, jds))
        ],
        dtype=np.float64,
    )

    pair = np.column_stack([cos_sims, shared_counts, top_cov])

    if fit_scaler:
        scaler = StandardScaler()
        pair_scaled = scaler.fit_transform(pair)
    else:
        if scaler is None:
            raise ValueError("scaler must be provided when fit_scaler=False")
        pair_scaled = scaler.transform(pair)

    pair_sparse = sparse.csr_matrix(pair_scaled)
    X = sparse.hstack([resume_mat, jd_mat, pair_sparse], format="csr")
    return X, scaler


# ===========================================================================
# Embedding features (Model B)
# ===========================================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """
    Split text into overlapping word chunks.

    all-MiniLM-L6-v2 truncates at 256 word pieces; chunking preserves
    information from long resumes / JDs that would otherwise be cut off.
    """
    words = text.split()
    if not words:
        return [""]
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_size]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if start + chunk_size >= len(words):
            break
    return chunks


def _load_embedding_model():
    """Lazy-load the sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    print(f"  Loading embedding model '{EMBEDDING_MODEL_NAME}' ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return model


def embed_texts(
    texts: list[str],
    model=None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    desc: str = "Embedding",
) -> np.ndarray:
    """
    Embed a list of texts with chunking + mean pooling.

    Returns
    -------
    np.ndarray of shape (n_texts, embedding_dim)
    """
    if model is None:
        model = _load_embedding_model()

    # Prefer the newer API name; fall back for older sentence-transformers.
    if hasattr(model, "get_embedding_dimension"):
        dim = model.get_embedding_dimension()
    else:
        dim = model.get_sentence_embedding_dimension()
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)

    # Build a flat list of (text_index, chunk) so we can batch-encode
    all_chunks: list[str] = []
    chunk_owners: list[int] = []  # which text each chunk belongs to
    for i, text in enumerate(texts):
        chunks = chunk_text(text)
        all_chunks.extend(chunks)
        chunk_owners.extend([i] * len(chunks))

    # Batch encode all chunks
    chunk_embs = model.encode(
        all_chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    # Average chunks belonging to the same text
    counts = np.zeros(len(texts), dtype=np.float32)
    for emb, owner in zip(chunk_embs, chunk_owners):
        embeddings[owner] += emb
        counts[owner] += 1.0

    # Avoid division by zero for empty texts
    counts = np.maximum(counts, 1.0)
    embeddings = embeddings / counts[:, None]
    return embeddings


def build_embedding_features(
    resume_embs: np.ndarray,
    jd_embs: np.ndarray,
) -> np.ndarray:
    """
    Stack [resume_emb | jd_emb | cosine_similarity] into a dense feature matrix.
    """
    # Row-wise cosine similarity
    # Both sides are L2-normalized for the cosine computation only
    r_norm = resume_embs / (np.linalg.norm(resume_embs, axis=1, keepdims=True) + 1e-9)
    j_norm = jd_embs / (np.linalg.norm(jd_embs, axis=1, keepdims=True) + 1e-9)
    cos = np.sum(r_norm * j_norm, axis=1, keepdims=True).astype(np.float32)

    return np.hstack([resume_embs, jd_embs, cos]).astype(np.float32)


def get_or_create_embeddings(
    resumes: list[str],
    jds: list[str],
    cache_path: Path,
    model=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (resume_embs, jd_embs), loading from cache_path if it exists.
    Otherwise compute, save, and return.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"  Loading cached embeddings from {cache_path} ...")
        data = np.load(cache_path)
        return data["resume_embs"], data["jd_embs"]

    if model is None:
        model = _load_embedding_model()

    print(f"  Embedding {len(resumes):,} resumes ...")
    resume_embs = embed_texts(resumes, model=model, desc="Resumes")
    print(f"  Embedding {len(jds):,} job descriptions ...")
    jd_embs = embed_texts(jds, model=model, desc="JDs")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, resume_embs=resume_embs, jd_embs=jd_embs)
    print(f"  Cached embeddings -> {cache_path}")
    return resume_embs, jd_embs


def prepare_embedding_matrices(
    train_resumes: list[str],
    train_jds: list[str],
    test_resumes: list[str],
    test_jds: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build train and test embedding feature matrices, using disk cache.
    """
    np.random.seed(RANDOM_SEED)
    model = _load_embedding_model()

    train_r, train_j = get_or_create_embeddings(
        train_resumes, train_jds, EMBEDDING_CACHE_TRAIN, model=model
    )
    test_r, test_j = get_or_create_embeddings(
        test_resumes, test_jds, EMBEDDING_CACHE_TEST, model=model
    )

    X_train = build_embedding_features(train_r, train_j)
    X_test = build_embedding_features(test_r, test_j)
    print(f"  Embedding feature shapes: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test


# ---------------------------------------------------------------------------
# Allow: python -m src.features  (smoke test on a tiny sample)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data import prepare_data

    train_df, test_df, y_train, y_test, _ = prepare_data(clean=True)

    # --- TF-IDF smoke test (first 200 rows) ---
    n = 200
    resumes = train_df["resume_text"].tolist()[:n]
    jds = train_df["job_description_text"].tolist()[:n]

    print("\n=== TF-IDF smoke test ===")
    vec = fit_tfidf_vectorizer(resumes, jds)
    X, scaler = build_tfidf_features(resumes, jds, vec, fit_scaler=True)
    print(f"  TF-IDF feature matrix: {X.shape}")

    # --- Embedding smoke test (first 20 rows — keep it fast) ---
    print("\n=== Embedding smoke test (20 pairs) ===")
    model = _load_embedding_model()
    r_emb = embed_texts(resumes[:20], model=model)
    j_emb = embed_texts(jds[:20], model=model)
    X_emb = build_embedding_features(r_emb, j_emb)
    print(f"  Embedding feature matrix: {X_emb.shape}")
    print("features.py OK")
