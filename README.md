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

The selected model uses sentence embeddings, so the **first prediction downloads the
`all-MiniLM-L6-v2` model (about 90 MB)** from Hugging Face and takes a little longer.
Only the model weights are downloaded; no resume text leaves the machine.

Optional environment variables:

| Variable | Default | Use |
|---|---|---|
| `RJF_N_JOBS` | `min(6, CPU count)` | Parallel grid-search workers. Each worker copies the training features; more workers ran out of memory on a 16 GB laptop. |
| `RJF_DATASET_CACHE` | `data/hf_cache/` | Where the dataset is cached. On Windows, if the project folder path is too long ("WinError 206"), the Hugging Face default cache in your home folder is used automatically. |

---

## How to run (in order)

```bash
# Optional: dataset figures for the report -> reports/figures/, reports/eda_summary.md (~1 min)
python -m src.eda

# Optional: retrain from scratch (~60-90 min on a laptop, mostly the Random Forest grid)
python -m src.train

# Optional: regenerate error analysis / per-class metrics from saved predictions
python -m src.evaluate

# Optional: bias swap test for every trained model (~5 min)
python -m src.swap_test

# Tests (25)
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

`notebooks/eda.ipynb` runs `src/eda.py` and shows the figures; it needs Jupyter, which is
not in `requirements.txt`.

---

## Project structure

```
├── README.md
├── requirements.txt
├── app.py                 # Streamlit UI
├── .streamlit/            # local-only server, no usage statistics
├── data/                  # dataset cache + embedding cache (not committed)
├── models/
│   ├── selected_model.joblib   # model used by the app + TF-IDF vectorizer for explanations
│   ├── all_models.joblib       # every trained model (used by the swap test)
│   ├── baseline.joblib
│   └── train_artefacts.joblib  # test predictions and metrics
├── reports/               # metrics, per-class metrics, confusion matrices, swap test,
│   │                      # error analysis, EDA summary
│   └── figures/           # EDA charts for the report
├── notebooks/             # optional EDA notebook
├── tests/                 # pytest checks
└── src/
    ├── config.py          # seed=42, labels, paths, worker count
    ├── data.py            # load dataset, label encoding
    ├── cleaning.py        # lowercase, whitespace, email/phone PII removal
    ├── tokens.py          # shared tokenizer (keeps c++, c#, .net)
    ├── features.py        # TF-IDF + pair features; chunked embeddings + comparison features
    ├── baseline.py        # keyword-overlap baseline (quantile thresholds) + majority class
    ├── eda.py             # dataset figures and summary for the report
    ├── train.py           # CV tuning, model selection, test eval
    ├── evaluate.py        # metrics, confusion matrices, per-class metrics, error analysis
    ├── explain.py         # matched / missing JD terms
    ├── swap_test.py       # bias/fairness name-school swap test (all models)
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
4. Baseline thresholds are also chosen on **TRAIN only**, from quantiles of the training
   overlap scores.
5. Success criterion: selected model's test macro F1 is at least **0.05** higher than the baseline's test macro F1.
6. Training prints a NOTE when a chosen hyperparameter is at the edge of its search grid.

Random seed: **42** everywhere.

**The test split has been evaluated more than once.** An earlier version of this code was
scored on it, then these problems were found and fixed: random folds that shared job
descriptions, terms matched inside other words, embedding chunks longer than the model's
limit, and a swap test that deleted resume text. It was scored again after the Dec 13
changes (embedding comparison features, wider search grids, fairer baseline). The final
report should say this.

---

## Results

Test split (1,759 pairs, 71 job descriptions, none seen in training).

| Model | Accuracy | Macro P | Macro R | Macro F1 | CV macro F1 |
|-------|----------|---------|---------|----------|-------------|
| Always No Fit (reference only) | 0.487 | 0.162 | 0.333 | 0.218 | n/a |
| Keyword baseline | 0.377 | 0.336 | 0.335 | 0.335 | n/a |
| Model A (TF-IDF + LR) | 0.492 | 0.479 | 0.475 | **0.469** | 0.471 |
| Model B1 (Emb + LR) | 0.492 | 0.462 | 0.462 | 0.460 | **0.477** |
| Model B2 (Emb + RF) | 0.445 | 0.422 | 0.422 | 0.418 | 0.448 |

**Selected model (by CV macro F1):** Model B1 (Emb + LR)  
**Success criterion:** selected test macro F1 (0.460) − baseline (0.335) = **+0.125** (need ≥ 0.05)  
**PASS / FAIL:** **PASS**

- Accuracy alone is misleading: always answering "No Fit" gets 48.7% accuracy but a macro
  F1 of only 0.218. Macro F1 is the main metric.
- **Models A and B1 are effectively tied on the test split** (0.469 vs 0.460). B1 is used
  because the protocol selects by CV score, not by test score.
- Per class (B1): No Fit F1 0.63, Potential Fit 0.36, Good Fit 0.39. B1 finds more Good Fit
  pairs than Model A (recall 42% vs 36%). Full table: `reports/per_class_metrics.csv`.
- Model B1 uses `[resume, JD, |resume − JD|, resume × JD, cosine]` embedding features.
  Adding the two comparison terms raised its test macro F1 from 0.406 to 0.460.
- Chosen hyperparameters: Model A `C=0.1`; Model B1 `C=0.0001`; Model B2 `max_depth=5`,
  `max_features=0.1`, `min_samples_leaf=10` (the leaf size is at the edge of its grid).

Metrics and confusion matrices are in `reports/`; `reports/error_analysis.md` is regenerated
on every training run. Dataset figures and statistics are in `reports/eda_summary.md`.

### Swap test (bias check)

50 test pairs (seed=42), each scored four times with only the candidate name and school
changed: Emily Walsh / University of Toronto, Jamal Washington / Seneca Polytechnic,
Wei Zhang / Tsinghua University, Priya Patel / University of Mumbai.

| Model | Pairs whose label changed | Mean probability shift | Largest shift |
|---|---|---|---|
| Model A (TF-IDF + LR) | 1/50 (2%) | 0.005 | 0.016 |
| **Model B1 (Emb + LR), selected** | **5/50 (10%)** | 0.028 | 0.083 |
| Model B2 (Emb + RF) | 2/50 (4%) | 0.013 | 0.067 |

- Model A barely reacts partly because only 4 of the 14 swapped words are in its vocabulary
  (mumbai, polytechnic, university, washington).
- **The selected model reacts most.** The embedding model reads every word, including
  names. Changes are small on average (about 3 percentage points), but 5 of 50 labels flip.
- Average Good Fit probability per identity for B1: Emily Walsh 32.8%, Jamal Washington
  33.0%, Wei Zhang 33.3%, **Priya Patel 31.5%**. The gap is small and 50 pairs is too few
  to call it a real effect, but it is reported rather than hidden.
- This is **not** proof that the system is fair or unfair: only names and schools were
  varied, for four identities. See `reports/swap_test.json`.

---

## Dataset

- Hugging Face: [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)
- 8,000 pairs — 6,241 train / 1,759 test
- Columns: `resume_text`, `job_description_text`, `label`
- Train label distribution: No Fit 50.4%, Potential Fit 24.9%, Good Fit 24.7% (imbalanced)
- Built from only **642 distinct resumes and 280 job descriptions** in train; each is reused many times.
- **Job descriptions do not overlap between splits, but resumes do:** 476 of the 477 test
  resumes also appear in training (with other postings).

**Licence:** none found. At revision `08978e2` the repository holds only `train.csv`,
`test.csv` and `.gitattributes`, with no dataset card or licence file. Cite the dataset as
`cnamuangtoun/resume-job-description-fit`, ask the instructor before the final report, and
do not redistribute its text.

---

## Privacy

- The Streamlit app processes uploads **in memory only**; resume text is not written to disk or sent to external APIs at prediction time.
- Streamlit usage statistics are turned off and the server listens on localhost only (`.streamlit/config.toml`).
- Training and inference both strip **emails and phone numbers** via `src/cleaning.py`. Names and addresses are kept.
- Personal resumes used for demos can be kept in the project root or a `private/` folder:
  `.gitignore` excludes root-level `.pdf`/`.docx` files and `private/`. **Never commit them.**

---

## Limitations

- Label creation is **undocumented**, so metrics reflect agreement with these labels — **not** real hiring outcomes.
- Keyword overlap barely differs between labels (train: 16.5% No Fit vs 19.3% Good Fit,
  with about 8% spread inside each label), which suggests the labels depend on more than wording.
- **The test measures known resumes against new postings.** Almost every test resume was seen
  in training, so performance on completely new candidates is untested.
- Role coverage is limited (mostly software / data / accounting / business-analyst style roles).
- Accuracy is modest (about 49%); Potential Fit and Good Fit are often confused with each
  other (about a third of all errors).
- The selected embedding model is the most sensitive to names and schools in the swap test (see above).
- Recruiting, pay, benefits and equal-opportunity wording is hidden from the term lists shown
  in the app (the models' own features still include it). Some weak words ("asset", "using")
  and company names can still appear. Matching is exact: "analyse" and "analysis" differ.
- The term lists are a summary of the posting, not the model's reasons for its label.
- Clean dataset text differs from messy real-world PDFs (scanned pages, odd layouts).
- Out of scope: interview questions, LLM resume rewrites, job search/recommendation, user profiles, external API calls at prediction time.

## Still to do

- Demo check on more real resumes shared with consent (do not commit them). One team member's
  resume has been checked locally: the PDF text extracted cleanly, the email address was
  removed, and the predictions were sensible (Potential Fit for a junior developer posting,
  No Fit at 82% for a senior tax accountant posting).
- Ask the instructor about the dataset licence.
