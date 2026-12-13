"""
Exploratory data analysis for the report.

Writes four figures to reports/figures/ and the numbers behind them to
reports/eda_summary.md:

1. label_distribution.png   - label counts in train and test (class imbalance)
2. text_length.png          - resume and job-description word counts
3. pairs_per_posting.png    - how many pairs share one job description
4. overlap_by_label.png     - keyword overlap (the baseline's score) per label

Run with:  python -m src.eda
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import overlap_score
from src.config import EDA_SUMMARY_MD, FIGURES_DIR, LABELS
from src.data import prepare_data

COLORS = {"No Fit": "#c0392b", "Potential Fit": "#d68910", "Good Fit": "#1e8449"}
SPLIT_COLORS = {"Train": "#1f3a5f", "Test": "#8fa8c8"}


def _save(fig, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
    return f"figures/{name}"


def label_distribution(train: pd.DataFrame, test: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    counts = pd.DataFrame({
        "Train": train["label"].value_counts().reindex(LABELS),
        "Test": test["label"].value_counts().reindex(LABELS),
    })
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(LABELS))
    for i, split in enumerate(counts.columns):
        bars = ax.bar(x + (i - 0.5) * 0.38, counts[split], 0.38, label=split,
                      color=SPLIT_COLORS[split])
        ax.bar_label(bars, fmt="%d", fontsize=8, padding=2)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Pairs")
    ax.set_title("Label distribution: No Fit is about half of each split")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "label_distribution.png"), counts


def text_length(train: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    lengths = pd.DataFrame({
        "Resume": train["resume_text"].drop_duplicates().str.split().str.len(),
        "Job description": train["job_description_text"].drop_duplicates().str.split().str.len(),
    })
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col in zip(axes, lengths.columns):
        values = lengths[col].dropna()
        ax.hist(values, bins=40, color="#1f3a5f")
        ax.axvline(values.median(), color="#d68910", linestyle="--",
                   label=f"median {values.median():.0f}")
        ax.set_title(f"{col} length (distinct texts)")
        ax.set_xlabel("Words")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Texts")
    return _save(fig, "text_length.png"), lengths.describe().round(0)


def pairs_per_posting(train: pd.DataFrame, test: pd.DataFrame) -> tuple[str, dict]:
    per_jd = train.groupby("job_description_text").size()
    shared = set(train["job_description_text"]) & set(test["job_description_text"])
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(per_jd, bins=30, color="#1f3a5f")
    ax.set_title("Pairs per job description (train)")
    ax.set_xlabel("Pairs that share one posting")
    ax.set_ylabel("Job descriptions")
    ax.spines[["top", "right"]].set_visible(False)
    shared_resumes = set(train["resume_text"]) & set(test["resume_text"])
    stats = {
        "train_postings": int(per_jd.size),
        "test_postings": int(test["job_description_text"].nunique()),
        "postings_in_both_splits": len(shared),
        "train_resumes": int(train["resume_text"].nunique()),
        "test_resumes": int(test["resume_text"].nunique()),
        "test_resumes_seen_in_train": len(shared_resumes),
        "median_pairs_per_posting": float(per_jd.median()),
        "max_pairs_per_posting": int(per_jd.max()),
    }
    return _save(fig, "pairs_per_posting.png"), stats


def overlap_by_label(train: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    scores = [overlap_score(r, j) for r, j in
              zip(train["resume_text"], train["job_description_text"])]
    frame = pd.DataFrame({"label": train["label"], "overlap": scores})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [frame.loc[frame["label"] == lbl, "overlap"] for lbl in LABELS]
    box = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5)
    ax.set_xticks(range(1, len(LABELS) + 1), LABELS)
    for patch, lbl in zip(box["boxes"], LABELS):
        patch.set_facecolor(COLORS[lbl])
        patch.set_alpha(0.6)
    for median in box["medians"]:
        median.set_color("black")
    ax.set_ylabel("Share of posting terms found in resume")
    ax.set_title("Keyword overlap differs little between labels")
    ax.spines[["top", "right"]].set_visible(False)
    summary = frame.groupby("label")["overlap"].describe()[["mean", "50%", "std"]]
    return _save(fig, "overlap_by_label.png"), summary.reindex(LABELS).round(3)


def _md_table(df: pd.DataFrame) -> str:
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v:g}" if isinstance(v, float) else str(v)
                                                       for v in row]) + " |")
    return "\n".join(lines)


def main() -> None:
    # Raw text for counting words; cleaned text for the overlap score, exactly
    # as the baseline sees it.
    train_raw, test_raw, _, _, _ = prepare_data(clean=False)
    train_clean, _, _, _, _ = prepare_data(clean=True)

    print("Writing EDA figures ...")
    fig_labels, counts = label_distribution(train_raw, test_raw)
    fig_lengths, lengths = text_length(train_raw)
    fig_postings, posting_stats = pairs_per_posting(train_raw, test_raw)
    fig_overlap, overlap = overlap_by_label(train_clean)

    shares = (counts / counts.sum() * 100).round(1)
    counts_table = counts.copy()
    for split in counts.columns:
        counts_table[f"{split} %"] = shares[split]
    counts_table.index.name = "Label"
    lengths.index.name = "Statistic"
    overlap.index.name = "Label"

    posting_note = (", so every test posting is new to the model"
                    if posting_stats["postings_in_both_splits"] == 0 else "")

    no_fit, good_fit = overlap.loc["No Fit", "mean"], overlap.loc["Good Fit", "mean"]
    spread = overlap["std"].mean()
    overlap_text = (
        f"Average overlap goes from {no_fit:.1%} (No Fit) to {good_fit:.1%} (Good Fit), "
        f"a gap of {abs(good_fit - no_fit):.1%}, while the spread inside each label "
        f"(standard deviation about {spread:.1%}) is larger than that gap. The three "
        "distributions overlap heavily, so counting shared keywords cannot separate the "
        "classes. This is the case for learned models, and it also suggests the labels "
        "depend on more than wording (see the limitations on label quality)."
    )

    md = f"""# Dataset summary (EDA)

Generated by `python -m src.eda`. Figures are in `reports/figures/`.

## Labels

{_md_table(counts_table)}

No Fit is about half of each split, so accuracy alone is misleading: always
answering "No Fit" is right about half the time. Macro F1 is the main metric.

![Label distribution]({fig_labels})

## Text length (words, distinct texts in train)

{_md_table(lengths)}

Resumes are long relative to the embedding model's 256 word-piece window, which
is why the embedding features split each text into chunks and average them.

![Text length]({fig_lengths})

## Postings

- {posting_stats['train_postings']} distinct job descriptions in train and {posting_stats['test_postings']} in test; **{posting_stats['postings_in_both_splits']} appear in both**{posting_note}.
- Only {posting_stats['train_resumes']:,} distinct resumes make up the {len(train_raw):,} training pairs: each resume and each posting is reused many times.
- A posting is paired with a median of {posting_stats['median_pairs_per_posting']:.0f} resumes (up to {posting_stats['max_pairs_per_posting']}).
- **Resumes, unlike postings, are shared:** {posting_stats['test_resumes_seen_in_train']} of the {posting_stats['test_resumes']} test resumes also appear in training (with other postings).

So the test split measures how well a model rates **known resumes against new
postings**, not completely unseen candidates. A model can partly learn how a given
resume is usually labelled. Cross-validation folds are grouped by job description
so that validation copies this setting: random folds would let a model see a
posting in training and again in validation, which the test split never allows.
Generalising to brand-new resumes is untested and is listed as a limitation.

![Pairs per posting]({fig_postings})

## Keyword overlap by label

Share of a posting's distinct content words that also appear in the resume
(the keyword baseline's score), training split:

{_md_table(overlap)}

{overlap_text}

![Keyword overlap by label]({fig_overlap})
"""
    EDA_SUMMARY_MD.write_text(md, encoding="utf-8")
    print(f"  Saved {EDA_SUMMARY_MD}")


if __name__ == "__main__":
    main()
