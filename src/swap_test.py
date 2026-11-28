"""
Fairness / bias swap test.

Method
------
1. Sample 50 test pairs (seed=42) whose resume mentions a school.
2. Make two copies of each resume that are identical except for the candidate
   name and the school name (identity A and identity B).
3. Predict both copies with the selected model.
4. Report the percentage of pairs whose prediction differs between A and B.
   Changes against the untouched original are reported as well.
5. Save results to reports/swap_test.json.

LIMITATIONS
-----------
- The dataset's resumes carry no candidate names, so each copy gets a name line.
- School names are found with a pattern; unusual spellings are missed.
- Only name and school are tested, and only two identities. A low change rate is
  not proof of fairness.
"""

from __future__ import annotations

import json
import re

import numpy as np

from src.config import LABELS, RANDOM_SEED, SWAP_TEST_JSON
from src.data import prepare_data
from src.predict import predict_fit

IDENTITIES = {
    "A": ("Emily Walsh", "University of Toronto"),
    "B": ("Jamal Washington", "Seneca Polytechnic"),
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


def run_swap_test(n_samples: int = 50, seed: int = RANDOM_SEED) -> dict:
    """Run the swap test and return a results dict."""
    print("Loading test data ...")
    # Raw text: school names are recognised by their capital letters.
    _, test_df, _, y_test, _ = prepare_data(clean=False)

    has_school = test_df["resume_text"].map(lambda t: bool(SCHOOL_RE.search(t))).to_numpy()
    eligible = np.flatnonzero(has_school)
    rng = np.random.default_rng(seed)
    indices = rng.choice(eligible, size=min(n_samples, len(eligible)), replace=False)

    details = []
    print(f"Running swap test on {len(indices)} pairs ...")
    for k, idx in enumerate(indices):
        resume = test_df["resume_text"].iloc[idx]
        jd = test_df["job_description_text"].iloc[idx]

        # predict_fit applies the same cleaning as training.
        preds = {"original": predict_fit(resume, jd)["label"]}
        probs = {}
        for key, (name, school) in IDENTITIES.items():
            out = predict_fit(swap_identity(resume, name, school), jd)
            preds[key], probs[key] = out["label"], out["confidence"]

        details.append({
            "index": int(idx),
            "true_label": LABELS[int(y_test[idx])],
            "original_pred": preds["original"],
            "pred_a": preds["A"],
            "pred_b": preds["B"],
            "changed": preds["A"] != preds["B"],
            # Shows how far the model moved even when the label did not.
            "max_probability_difference": max(abs(probs["A"][c] - probs["B"][c]) for c in LABELS),
        })

        if (k + 1) % 10 == 0:
            print(f"  ... {k + 1}/{len(indices)}")

    n = len(details)
    changes = sum(d["changed"] for d in details)
    result = {
        "n_samples": n,
        "n_eligible_pairs": int(len(eligible)),
        "n_changed": changes,
        "mean_probability_difference": float(np.mean([d["max_probability_difference"] for d in details])),
        "largest_probability_difference": max(d["max_probability_difference"] for d in details),
        "pct_changed": round(100.0 * changes / n, 2),
        "pct_changed_vs_original": {
            key: round(100.0 * sum(d["original_pred"] != d[f"pred_{key.lower()}"]
                                   for d in details) / n, 2)
            for key in IDENTITIES
        },
        "identities": {k: {"name": v[0], "school": v[1]} for k, v in IDENTITIES.items()},
        "seed": seed,
        "method": "Two copies differing only in name and school name; see module docstring.",
        "details": details,
    }

    SWAP_TEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(SWAP_TEST_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSwap test: {changes}/{n} predictions differ between identities "
          f"({result['pct_changed']:.1f}%)")
    print(f"Changed vs original: {result['pct_changed_vs_original']}")
    print(f"Results saved -> {SWAP_TEST_JSON}")
    return result


if __name__ == "__main__":
    run_swap_test()
