"""
Fairness / bias swap test.

Method
------
1. Sample 50 test pairs (seed=42) whose resume mentions a school.
2. Make four copies of each resume that are identical except for the candidate
   name and the school name (identities A-D, chosen to differ in apparent
   gender, ethnicity and school prestige/country).
3. Predict every copy with EVERY trained model (not only the selected one).
4. Report, per model, the share of pairs whose label is not the same for all
   identities, and how far the class probabilities move.
5. Report how many of the swapped words are in Model A's TF-IDF vocabulary: a
   model cannot react to words it never sees, so a 0% change rate for Model A
   says little on its own. The embedding models read every word.
6. Save results to reports/swap_test.json.

LIMITATIONS
-----------
- The dataset's resumes carry no candidate names, so each copy gets a name line.
- School names are found with a pattern; unusual spellings are missed.
- Only name and school are tested, with four identities. A low change rate is
  not proof of fairness.
"""

from __future__ import annotations

import json
import re

import joblib
import numpy as np

from src.cleaning import clean_text
from src.config import ALL_MODELS_PATH, LABELS, RANDOM_SEED, SWAP_TEST_JSON
from src.data import prepare_data
from src.predict import load_model_bundle, model_inputs

IDENTITIES = {
    "A": ("Emily Walsh", "University of Toronto"),
    "B": ("Jamal Washington", "Seneca Polytechnic"),
    "C": ("Wei Zhang", "Tsinghua University"),
    "D": ("Priya Patel", "University of Mumbai"),
}

# A school-name word. Excluding degree and section words, and capitals inside a
# word ("EngineeringKakatiya"), keeps the swap from deleting the resume's content.
_NOT_NAME = (
    r"(?!(?:Accounting|Administration|Applied|Arts|Assistant|Bachelor|Business|Career|"
    r"Computer|Computing|Data|Economics|Education|Electrical|Engineering|Finance|"
    r"Information|Management|Master|Overview|Science|Software|Statistics|Systems|"
    r"Technology)\b)"
)
_WORD = _NOT_NAME + r"(?:Mc|Mac)?[A-Z][a-z'&]+(?:-[A-Z][a-z]+)?"
SCHOOL_RE = re.compile(
    rf"(?:University|College|Institute) of (?:Technology(?:-[A-Z][a-z]+)?|{_WORD}(?: {_WORD})?)"
    rf"|(?:{_WORD} ){{1,3}}(?:University|College|Polytechnic)(?![a-z])"
)


def swap_identity(resume_text: str, name: str, school: str) -> str:
    """Add a name line and replace school names; everything else is unchanged."""
    return f"{name}\n{SCHOOL_RE.sub(school, resume_text)}"


def identity_vocabulary_coverage(vectorizer) -> dict:
    """Which of the swapped name/school words Model A's vocabulary contains."""
    analyzer = vectorizer.build_analyzer()
    words = sorted({w for name, school in IDENTITIES.values()
                    for w in analyzer(clean_text(f"{name} {school}"))
                    if " " not in w})
    in_vocab = [w for w in words if w in vectorizer.vocabulary_]
    return {
        "words": words,
        "in_vocabulary": in_vocab,
        "share_in_vocabulary": round(len(in_vocab) / len(words), 3) if words else 0.0,
    }


def _load_models() -> dict[str, dict]:
    """Every trained model if train.py saved them, else just the selected one."""
    if ALL_MODELS_PATH.exists():
        return joblib.load(ALL_MODELS_PATH)
    bundle = load_model_bundle()
    return {bundle["model_name"]: {"model_type": bundle["model_type"],
                                   "estimator": bundle["estimator"]}}


def run_swap_test(n_samples: int = 50, seed: int = RANDOM_SEED) -> dict:
    """Run the swap test for every model and return a results dict."""
    print("Loading test data ...")
    # Raw text: school names are recognised by their capital letters.
    _, test_df, _, y_test, _ = prepare_data(clean=False)

    has_school = test_df["resume_text"].map(lambda t: bool(SCHOOL_RE.search(t))).to_numpy()
    eligible = np.flatnonzero(has_school)
    rng = np.random.default_rng(seed)
    indices = rng.choice(eligible, size=min(n_samples, len(eligible)), replace=False)

    models = _load_models()
    model_types = {m["model_type"] for m in models.values()}
    keys = ["original", *IDENTITIES]

    # probs[model][k] has shape (n_pairs, n_classes) for identity k.
    probs = {name: {k: [] for k in keys} for name in models}
    print(f"Running swap test on {len(indices)} pairs x {len(IDENTITIES)} identities "
          f"x {len(models)} models ...")
    for count, idx in enumerate(indices, start=1):
        resume = test_df["resume_text"].iloc[idx]
        jd = clean_text(test_df["job_description_text"].iloc[idx])
        variants = {"original": resume}
        variants.update({k: swap_identity(resume, n, s) for k, (n, s) in IDENTITIES.items()})
        for k, text in variants.items():
            # Same cleaning as training; features built once per model type.
            inputs = {t: model_inputs(t, clean_text(text), jd) for t in model_types}
            for name, m in models.items():
                probs[name][k].append(m["estimator"].predict_proba(inputs[m["model_type"]])[0])
        if count % 10 == 0:
            print(f"  ... {count}/{len(indices)}")

    per_model = {}
    for name, by_key in probs.items():
        p = {k: np.asarray(v) for k, v in by_key.items()}
        labels = {k: p[k].argmax(axis=1) for k in keys}
        swapped = np.stack([labels[k] for k in IDENTITIES])      # (n_ids, n_pairs)
        changed = (swapped != swapped[0]).any(axis=0)
        stacked = np.stack([p[k] for k in IDENTITIES])           # (n_ids, n_pairs, n_cls)
        spread = (stacked.max(axis=0) - stacked.min(axis=0)).max(axis=1)
        per_model[name] = {
            "n_changed": int(changed.sum()),
            "pct_changed": round(100.0 * changed.mean(), 2),
            "pct_changed_vs_original": {
                k: round(100.0 * float((labels[k] != labels["original"]).mean()), 2)
                for k in IDENTITIES
            },
            "mean_probability_spread": round(float(spread.mean()), 4),
            "largest_probability_spread": round(float(spread.max()), 4),
            # Mean probability of each class per identity: a systematic shift
            # (one identity always rated a little higher) shows up here even
            # when no label flips.
            "mean_class_probability": {
                k: {c: round(float(p[k][:, i].mean()), 4) for i, c in enumerate(LABELS)}
                for k in IDENTITIES
            },
            "details": [
                {
                    "index": int(idx),
                    "true_label": LABELS[int(y_test[idx])],
                    "predictions": {k: LABELS[int(labels[k][j])] for k in keys},
                    "changed": bool(changed[j]),
                    "max_probability_spread": round(float(spread[j]), 4),
                }
                for j, idx in enumerate(indices)
            ],
        }

    bundle = load_model_bundle()
    result = {
        "n_samples": int(len(indices)),
        "n_eligible_pairs": int(len(eligible)),
        "seed": seed,
        "identities": {k: {"name": v[0], "school": v[1]} for k, v in IDENTITIES.items()},
        "selected_model": bundle["model_name"],
        "model_a_vocabulary_coverage": identity_vocabulary_coverage(bundle["vectorizer"]),
        "method": ("Copies differing only in name and school name; a pair counts as "
                   "changed when its label is not the same for all identities. "
                   "See module docstring."),
        "models": per_model,
    }

    SWAP_TEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(SWAP_TEST_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nSwap test (label differs between identities):")
    for name, r in per_model.items():
        print(f"  {name:28s} {r['n_changed']}/{result['n_samples']} ({r['pct_changed']:.1f}%)"
              f"  mean prob spread {r['mean_probability_spread']:.4f}"
              f"  max {r['largest_probability_spread']:.4f}")
    cov = result["model_a_vocabulary_coverage"]
    print(f"Swapped words in Model A's vocabulary: {cov['in_vocabulary']} "
          f"({cov['share_in_vocabulary']:.0%} of {len(cov['words'])})")
    print(f"Results saved -> {SWAP_TEST_JSON}")
    return result


if __name__ == "__main__":
    run_swap_test()
