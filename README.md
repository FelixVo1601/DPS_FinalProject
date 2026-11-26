# Predicting Resume-Job Fit Using NLP and Machine Learning

**DPS970 — AI for Software Developers**

A resume-job fit classifier that, given a resume and a job description, predicts one of **No Fit**, **Potential Fit**, or **Good Fit**, and shows which job-description terms the resume covers (**matched**) vs lacks (**missing**).

> **This is a student readiness indicator, not a hiring decision.**

---

## Setup

```bash
# From the project root
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

**Teammates / quick start:** trained artefacts under `models/` are committed.
You can skip training and go straight to the app:

```bash
streamlit run app.py
```

Only run `python -m src.train` if you want to reproduce training from scratch
(downloads the HF dataset into `data/` and may rebuild embedding caches).

---

## How to run (in order)

```bash
# Optional — only if re-training from scratch
python -m src.train

# Optional — error analysis / swap test (need train artefacts + dataset)
python -m src.evaluate
python -m src.swap_test

# Launch the Streamlit app (uses models/selected_model.joblib)
streamlit run app.py
```

Optional smoke tests:

```bash
python -m src.data
python -m src.baseline
python -m src.features
python -m src.predict
```

---

## Project structure

```
├── README.md
├── requirements.txt
├── app.py                 # Streamlit UI
├── data/                  # HF dataset cache + embedding cache
├── models/                # saved model + preprocessing (joblib)
├── reports/               # metrics, confusion matrices, error CSV, swap test
├── notebooks/             # optional EDA
└── src/
    ├── config.py          # seed=42, labels, paths, chunk size
    ├── data.py            # load dataset, label encoding
    ├── cleaning.py        # lowercase, whitespace, email/phone PII removal
    ├── features.py        # TF-IDF, pair features, chunked embeddings
    ├── baseline.py        # keyword-overlap baseline + threshold grid search
    ├── train.py           # CV tuning, model selection, one-shot test eval
    ├── evaluate.py        # metrics, confusion matrices, error analysis
    ├── explain.py         # matched / missing JD terms
    ├── swap_test.py       # bias/fairness name-school swap test
    └── predict.py         # predict_fit(resume, jd)
```

---

## Evaluation protocol

1. **Tune** each ML model with **5-fold stratified CV on the TRAIN split only** (scoring = macro F1).
2. **Select** the best model by **CV macro F1** (never by test score).
3. **Evaluate** the baseline and every model on the **TEST split exactly once**.
4. Baseline thresholds are also chosen on **TRAIN only**.
5. Success criterion: selected model's test macro F1 is at least **0.05** higher than the baseline's test macro F1.

Random seed: **42** everywhere.

---

## Results

| Model | Accuracy | Macro P | Macro R | Macro F1 | CV macro F1 |
|-------|----------|---------|---------|----------|-------------|
| Baseline | 0.400 | 0.341 | 0.334 | 0.328 | n/a |
| Model A (TF-IDF + LR) | 0.507 | 0.488 | 0.473 | **0.469** | **0.659** |
| Model B1 (Emb + LR) | 0.460 | 0.435 | 0.429 | 0.429 | 0.640 |
| Model B2 (Emb + RF) | 0.534 | 0.543 | 0.437 | 0.431 | 0.638 |

**Selected model (by CV macro F1):** Model A (TF-IDF + LR)  
**Success criterion:** selected test macro F1 (0.469) − baseline (0.328) = **+0.141** (need ≥ 0.05)  
**PASS / FAIL:** **PASS**

Note: Model B2’s RF grid was constrained on train-only grounds (shallower trees / larger leaves) so CV no longer favored an overfit forest.

Confusion matrices and the full metrics table are written to `reports/`.

**Swap test (50 pairs, seed=42):** 3/50 predictions changed (**6.0%**) after name/school substitution. See `reports/swap_test.json` and the method/limitations notes in `src/swap_test.py`.

---

## Dataset

- Hugging Face: [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)
- 8,000 pairs — 6,241 train / 1,759 test
- Columns: `resume_text`, `job_description_text`, `label`
- Train label distribution: No Fit 50.4%, Potential Fit 24.9%, Good Fit 24.7% (imbalanced)
- Cached locally under `data/hf_cache/`

**Licence:** The Hugging Face dataset card does not currently list a clear licence field (`license` is empty in the dataset metadata). Cite the dataset as `cnamuangtoun/resume-job-description-fit` and re-check the [dataset card](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) before redistribution.

---

## Privacy

- The Streamlit app processes uploads **in memory only**; nothing is written to disk or sent to external APIs at prediction time.
- Training and inference both strip **emails and phone numbers** via `src/cleaning.py`. Names and addresses are kept (needed for the fairness swap test).

---

## Limitations

- Label creation is **undocumented** on the dataset card, so metrics reflect agreement with these labels — **not** real hiring outcomes.
- Role coverage is limited (mostly software / data / accounting / business-analyst style roles).
- Clean dataset text differs from messy real-world PDFs (scanned pages, odd layouts).
- Models may encode bias; the swap test in `reports/swap_test.json` is a simple name/school check with known heuristic limits.
- Out of scope: interview questions, LLM resume rewrites, job search/recommendation, user profiles, external API calls at prediction time.
