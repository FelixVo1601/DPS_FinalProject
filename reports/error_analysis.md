# Error analysis (draft for team review)

Selected model: **Model A (TF-IDF + Logistic Regression)**, test split of 1,759 pairs over
71 job descriptions. It gets 893 pairs wrong (accuracy 49.2%, macro F1 0.469).

## Where the errors go

| True label | predicted No Fit | predicted Potential Fit | predicted Good Fit | correct |
|---|---|---|---|---|
| No Fit (857) | — | 242 | 141 | 474 (55%) |
| Potential Fit (444) | 141 | — | 74 | 229 (52%) |
| Good Fit (458) | 99 | 196 | — | 163 (36%) |

**Potential Fit vs. Good Fit:** 270 errors, 30% of all errors. The direction is lopsided:
196 Good Fit pairs were called Potential Fit, but only 74 the other way. Good Fit is the
weakest class.

## Patterns

- **Shared keywords do not track the label.** The mean share of a posting's words found in
  the resume is 18.3% for No Fit, 19.1% for Potential Fit and 16.6% for Good Fit. This is
  why the keyword baseline is so weak.
- **Errors cluster in some postings.** Accuracy per job description runs from 12% to 100%
  (median 60%). The 18 hardest of the 71 postings account for 54% of all errors.
- **Resume length makes little difference** (48% to 51% accuracy across the four length
  quarters).

## Examples

Summarised, not quoted, because the dataset has no stated licence. The full list is written
locally to `reports/misclassified.csv` (row numbers below refer to the test split).

| Row | True → predicted | Posting | Resume | What happened |
|---|---|---|---|---|
| 891 | Potential → Good | Computer vision engineer, autonomous trucks | Software QA leader | Near tie (Good 43%, Potential 41%); one weak term matched. |
| 1242 | Potential → Good | Senior Java and cloud architect, 15+ years | QA and Android lead | No top term matched, yet Good 51%. |
| 1622 | Good → Potential | ServiceNow business analyst, 8+ years | Test automation manager | Potential 50%, Good 33%. |
| 1561 | Good → Potential | Same ServiceNow posting | .NET developer | Labelled Good Fit although the role differs. |
| 1594 | Good → No | Engineer, investment management software | Developer and tester | Near tie (No 43%, Potential 42%). |
| 1494 | Good → No | Data role at a pharmaceutical company | Data engineer (ETL, big data) | Top terms are mostly pay and benefits wording. |
| 567 | No → Good | Electrical resident engineer | Not summarised | Matched words are generic (customer, product, engineering). |
| 702 | No → Good | Same Java architect posting | Embedded C/C++ developer | Near three-way tie (39%, 31%, 30%). |

## Likely causes

These are interpretations from reading a few examples, not measured results.

1. **Labels that are hard to explain.** Some pairs look implausible (a QA leader as a
   Potential Fit for computer vision). How the labels were made is undocumented.
2. **Postings padded with company and benefits text**, which crowds out requirements.
3. **No sense of seniority or years of experience** in word-count features.
4. **Weak signal for unseen postings.** Every test posting is new to the model, and many
   predictions are close to a tie.
