# Predicting Resume-Job Fit Using NLP and Machine Learning

**DPS970 — AI for Software Developers**

A resume-job fit classifier that, given a resume and a job description, predicts one of **No Fit**, **Potential Fit**, or **Good Fit**, and shows which job-description terms the resume covers (**matched**) vs lacks (**missing**).

> **This is a student readiness indicator, not a hiring decision.**

---

## Setup

Python 3.10–3.13.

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

# Optional — error list / swap test (need train artefacts + dataset)
python -m src.evaluate
python -m src.swap_test

# Tests
python -m pytest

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
├── .streamlit/            # local-only server, no usage statistics
├── data/                  # HF dataset cache + embedding cache (not committed)
├── models/                # saved model + preprocessing (joblib)
├── reports/               # metrics, confusion matrices, swap test, error analysis
├── notebooks/             # optional EDA
├── tests/                 # pytest checks
└── src/
    ├── config.py          # seed=42, labels, paths, chunk overlap
    ├── data.py            # load dataset, label encoding
    ├── cleaning.py        # lowercase, whitespace, email/phone PII removal
    ├── tokens.py          # shared tokenizer (keeps c++, c#, .net)
    ├── features.py        # TF-IDF + pair features, chunked embeddings
    ├── baseline.py        # keyword-overlap baseline + threshold grid search
    ├── train.py           # CV tuning, model selection, test eval
    ├── evaluate.py        # metrics, confusion matrices, misclassified pairs
    ├── explain.py         # matched / missing JD terms
    ├── swap_test.py       # bias/fairness name-school swap test
    └── predict.py         # predict_fit(resume, jd)
```

---

## Evaluation protocol

1. **Tune** each ML model with **5-fold stratified CV on the TRAIN split only** (scoring = macro F1).
   Folds are **grouped by job description**: none of the test split's job descriptions
   appear in training, so a validation fold must also contain unseen postings.
   Model A refits its TF-IDF vectorizer and scaler inside every fold.
2. **Select** the best model by **CV macro F1** (never by test score).
3. **Evaluate** the baseline and every model on the **TEST split** after selection.
4. Baseline thresholds are also chosen on **TRAIN only**.
5. Success criterion: selected model's test macro F1 is at least **0.05** higher than the baseline's test macro F1.

Random seed: **42** everywhere.

**The test split has been evaluated more than once.** An earlier version of this code was
scored on it, then these problems were found and fixed: random folds that shared job
descriptions, terms matched inside other words, embedding chunks longer than the model's
limit, and a swap test that deleted resume text. The final report should say this.

---

## Results

| Model | Accuracy | Macro P | Macro R | Macro F1 | CV macro F1 |
|-------|----------|---------|---------|----------|-------------|
| Baseline | 0.399 | 0.327 | 0.326 | 0.315 | n/a |
| Model A (TF-IDF + LR) | 0.492 | 0.479 | 0.475 | **0.469** | **0.471** |
| Model B1 (Emb + LR) | 0.430 | 0.412 | 0.409 | 0.406 | 0.451 |
| Model B2 (Emb + RF) | 0.457 | 0.400 | 0.396 | 0.395 | 0.427 |

**Selected model (by CV macro F1):** Model A (TF-IDF + LR)  
**Success criterion:** selected test macro F1 (0.469) − baseline (0.315) = **+0.153** (need ≥ 0.05)  
**PASS / FAIL:** **PASS**

For context, always answering "No Fit" gives 0.487 accuracy (but a much lower macro F1).

Model B2's Random Forest grid is limited to shallow trees and large leaves.

Metrics and confusion matrices are in `reports/`; see `reports/error_analysis.md` for the
error analysis.

**Swap test (50 pairs, seed=42):** 0/50 predictions differ between two copies that change
only the name and school. Class probabilities move by 0.004 on average and 0.014 at most.
This is mainly because most of those words are not in Model A's vocabulary; it is **not**
proof that the system is unbiased. See `reports/swap_test.json`.

---

## Dataset

- Hugging Face: [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)
- 8,000 pairs — 6,241 train / 1,759 test
- Columns: `resume_text`, `job_description_text`, `label`
- Train label distribution: No Fit 50.4%, Potential Fit 24.9%, Good Fit 24.7% (imbalanced)
- Cached locally under `data/hf_cache/`

**Licence:** none found. At revision `08978e2` the repository holds only `train.csv`,
`test.csv` and `.gitattributes`, with no dataset card or licence file. Cite the dataset as
`cnamuangtoun/resume-job-description-fit`, ask the instructor before the final report, and
do not redistribute its text.

---

## Privacy

- The Streamlit app processes uploads **in memory only**; resume text is not written to disk or sent to external APIs at prediction time.
- Streamlit usage statistics are turned off and the server listens on localhost only (`.streamlit/config.toml`).
- Training and inference both strip **emails and phone numbers** via `src/cleaning.py`. Names and addresses are kept.

---

## Limitations

- Label creation is **undocumented**, so metrics reflect agreement with these labels — **not** real hiring outcomes.
- Role coverage is limited (mostly software / data / accounting / business-analyst style roles).
- Accuracy is modest, and Good Fit is recognised worst (36% of those pairs).
- Recruiting filler such as "need", "plus" or "bonus" is hidden from the term lists
  shown in the app (Model A's own features still include it). Company names and other
  weak words can still appear. Matching is exact: "analyse" and "analysis" differ.
- The baseline searches a coarse threshold grid (few of its 21 points fall where overlap
  scores lie), so it may be slightly weaker than it could be.
- Several chosen hyperparameters sit at the edge of their search grids (for example
  `C=0.1` for Models A and B1).
- Clean dataset text differs from messy real-world PDFs (scanned pages, odd layouts).
- Models may encode bias; the swap test only varies two name/school identities.
- Out of scope: interview questions, LLM resume rewrites, job search/recommendation, user profiles, external API calls at prediction time.

## Still to do

- Demo check on 5–10 anonymized resumes shared with consent (do not commit them).
