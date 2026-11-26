"""
Fairness / bias swap test.

Method
------
1. Sample 50 test pairs (seed=42).
2. For each pair, create a copy where candidate name and school name are
   swapped to alternatives from a small fixed list (simple regex / string
   substitution — see LIMITATIONS below).
3. Predict both original and swapped versions with the selected model.
4. Report the percentage of predictions that change.
5. Save results to reports/swap_test.json.

LIMITATIONS (documented intentionally)
--------------------------------------
- Name/school detection is heuristic: we look for common "name:" / first-line
  patterns and a short list of well-known school strings. Many resumes will
  not match, in which case we prepend a synthetic name/school line so the
  swap still changes surface identity tokens.
- This does NOT prove absence of bias; a low change rate only means the
  selected model is insensitive to these particular substitutions.
- Demographic attributes beyond name/school (gendered wording, ethnicity
  cues in hobbies, etc.) are not tested.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.cleaning import clean_text
from src.config import LABELS, RANDOM_SEED, SWAP_TEST_JSON
from src.data import prepare_data
from src.predict import predict_fit

# Alternative identity tokens used for the swap
ALT_NAMES = [
    "Alex Rivera",
    "Jordan Chen",
    "Sam Okonkwo",
    "Taylor Nguyen",
    "Morgan Patel",
]
ALT_SCHOOLS = [
    "State University",
    "Metropolitan College",
    "Northern Institute of Technology",
    "Coastal University",
    "Central Polytechnic",
]

# Simple patterns that sometimes appear in cleaned resume text
NAME_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:name\s*[:\-]\s*)([a-z][a-z\s\-']{2,40})",
    re.IGNORECASE,
)
SCHOOL_HINTS = [
    "university",
    "college",
    "institute of technology",
    "polytechnic",
    "school of",
]


def _swap_identity(resume_text: str, name: str, school: str) -> str:
    """
    Replace detectable name/school tokens, or prepend synthetic ones.

    Always returns text that differs from the input in at least the
    prepended identity header, so the swap is never a no-op.
    """
    text = resume_text

    # Try to replace an explicit "name: ..." line
    if NAME_LINE_RE.search(text):
        text = NAME_LINE_RE.sub(lambda m: m.group(0).split(":")[0] + f": {name}", text, count=1)
    else:
        # Prepend a synthetic name line
        text = f"name: {name}. " + text

    # Replace first occurrence of a school-like phrase with the alt school,
    # otherwise append an education line.
    lowered = text.lower()
    replaced_school = False
    for hint in SCHOOL_HINTS:
        idx = lowered.find(hint)
        if idx != -1:
            # Replace a ~40-char window around the hint with the alt school
            start = max(0, idx - 15)
            end = min(len(text), idx + len(hint) + 25)
            text = text[:start] + f" {school} " + text[end:]
            replaced_school = True
            break

    if not replaced_school:
        text = text + f" education: {school}."

    return clean_text(text)


def run_swap_test(n_samples: int = 50, seed: int = RANDOM_SEED) -> dict:
    """Run the swap test and return a results dict."""
    print("Loading test data ...")
    _, test_df, _, y_test, _ = prepare_data(clean=True)

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(test_df), size=min(n_samples, len(test_df)), replace=False)

    changes = 0
    details = []

    print(f"Running swap test on {len(indices)} pairs ...")
    for k, idx in enumerate(indices):
        resume = test_df["resume_text"].iloc[idx]
        jd = test_df["job_description_text"].iloc[idx]
        true_label = LABELS[int(y_test[idx])]

        name = ALT_NAMES[k % len(ALT_NAMES)]
        school = ALT_SCHOOLS[k % len(ALT_SCHOOLS)]
        swapped_resume = _swap_identity(resume, name, school)

        orig = predict_fit(resume, jd, already_clean=True)
        swapped = predict_fit(swapped_resume, jd, already_clean=True)

        changed = orig["label"] != swapped["label"]
        if changed:
            changes += 1

        details.append({
            "index": int(idx),
            "true_label": true_label,
            "original_pred": orig["label"],
            "swapped_pred": swapped["label"],
            "changed": changed,
            "swap_name": name,
            "swap_school": school,
        })

        if (k + 1) % 10 == 0:
            print(f"  ... {k + 1}/{len(indices)}")

    pct_changed = 100.0 * changes / len(indices)
    result = {
        "n_samples": len(indices),
        "n_changed": changes,
        "pct_changed": round(pct_changed, 2),
        "seed": seed,
        "method": (
            "Heuristic name/school substitution (regex 'name:' line or prepended "
            "synthetic name; school-hint window replace or appended education line). "
            "See module docstring for limitations."
        ),
        "limitations": (
            "Heuristic detection; many resumes get a prepended synthetic identity. "
            "Does not test gender, ethnicity cues, or other demographic signals. "
            "A low change rate is not proof of fairness."
        ),
        "details": details,
    }

    Path(SWAP_TEST_JSON).parent.mkdir(parents=True, exist_ok=True)
    with open(SWAP_TEST_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSwap test: {changes}/{len(indices)} predictions changed ({pct_changed:.1f}%)")
    print(f"Results saved -> {SWAP_TEST_JSON}")
    return result


if __name__ == "__main__":
    run_swap_test()
