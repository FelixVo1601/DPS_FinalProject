"""
Streamlit app: Resume-Job Fit readiness indicator.

This is a student readiness tool, NOT a hiring decision system.
Uploads are processed in memory only and never written to disk.
"""

from __future__ import annotations

import streamlit as st

from src.cleaning import clean_text
from src.config import LABELS
from src.predict import load_model_bundle, predict_fit

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Resume-Job Fit Checker",
    page_icon="📄",
    layout="centered",
)

# Streamlit draws its icons (upload, expander arrows, sidebar toggle) with an
# icon font. If a browser fails to load that font (stale cache, blocked
# request), the icon names such as "keyboard_double_arrow_right" are shown as
# plain text and spill over the labels next to them. Keep every icon inside
# its own square so a missing font can never overlap other text. When the
# font loads normally the icons look exactly the same.
st.markdown(
    """
    <style>
    [data-testid="stIconMaterial"] {
        display: inline-block;
        width: 1em;
        min-width: 1em;
        max-width: 1em;
        overflow: hidden;
        white-space: nowrap;
        text-overflow: clip;
        flex-shrink: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Label colours for the result badge
LABEL_COLORS = {
    "No Fit": "#c0392b",
    "Potential Fit": "#d68910",
    "Good Fit": "#1e8449",
}

MIN_RESUME_CHARS = 80
MIN_JD_CHARS = 40


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_bundle():
    """Load the trained model once and cache it across reruns."""
    return load_model_bundle()


def extract_pdf_text(uploaded_file) -> str:
    """
    Extract text from an uploaded PDF using PyMuPDF.
    Returns empty string if no extractable text (e.g. scanned image PDF).
    Never writes the file to disk.
    """
    import fitz  # PyMuPDF

    data = uploaded_file.read()
    doc = fitz.open(stream=data, filetype="pdf")
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    doc.close()
    return "\n".join(parts).strip()


def validate_inputs(resume: str, jd: str) -> list[str]:
    """Return a list of user-facing error messages (empty = OK)."""
    errors = []
    if not resume or not resume.strip():
        errors.append("Resume text is empty. Paste text or upload a PDF with selectable text.")
    elif len(resume.strip()) < MIN_RESUME_CHARS:
        errors.append(
            f"Resume looks too short ({len(resume.strip())} chars). "
            "Need at least a few sentences of content."
        )
    if not jd or not jd.strip():
        errors.append("Job description is empty. Please paste a job description.")
    elif len(jd.strip()) < MIN_JD_CHARS:
        errors.append(
            f"Job description looks too short ({len(jd.strip())} chars)."
        )
    return errors


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("About")
    st.markdown(
        """
**Student readiness indicator — not a hiring decision.**

This tool estimates how well a resume covers terms in a job description
and predicts one of three fit labels:

- **No Fit**
- **Potential Fit**
- **Good Fit**

### Privacy
- Uploads are processed **in memory only**.
- Nothing is stored, logged, or sent to an external API at prediction time.
- Emails and phone numbers are stripped before scoring (same cleaning as training).

### Limitations
- Trained mainly on software / data / accounting / business-analyst style roles.
- Clean dataset text differs from messy real-world PDFs.
- Labels come from an undocumented dataset process — results reflect agreement
  with those labels, **not** real hiring outcomes.
- Possible bias; see the swap-test report in `reports/`.
        """
    )


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("Resume-Job Fit Checker")
st.caption("A readiness indicator for students preparing job applications.")

# --- Resume input ---
st.subheader("1. Resume")
input_mode = st.radio(
    "How do you want to provide your resume?",
    ["Paste text", "Upload PDF"],
    horizontal=True,
)

resume_raw = ""
if input_mode == "Paste text":
    resume_raw = st.text_area(
        "Paste your resume text",
        height=200,
        placeholder="Paste the full resume text here...",
    )
else:
    uploaded = st.file_uploader("Upload resume PDF", type=["pdf"])
    if uploaded is not None:
        try:
            resume_raw = extract_pdf_text(uploaded)
            if not resume_raw:
                st.error(
                    "Could not extract text from this PDF. "
                    "It may be a scanned/image-only file. "
                    "Try pasting the text instead, or use a PDF with selectable text."
                )
            else:
                with st.expander("Extracted text preview", expanded=False):
                    st.text(resume_raw[:1500] + ("..." if len(resume_raw) > 1500 else ""))
        except Exception as exc:  # noqa: BLE001 - show friendly message
            st.error(f"Failed to read PDF: {exc}")
            resume_raw = ""

# --- Job description input ---
st.subheader("2. Job description")
jd_raw = st.text_area(
    "Paste the job description",
    height=180,
    placeholder="Paste the full job description here...",
)

# --- Predict ---
st.subheader("3. Result")
run = st.button("Check fit", type="primary", use_container_width=True)

if run:
    errors = validate_inputs(resume_raw, jd_raw)
    if errors:
        for e in errors:
            st.warning(e)
    else:
        try:
            # Ensure model is loadable (cached)
            bundle = get_bundle()
            with st.spinner(f"Scoring with {bundle['model_name']} ..."):
                # Cleaning happens inside predict_fit
                result = predict_fit(resume_raw, jd_raw)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            st.stop()

        label = result["label"]
        color = LABEL_COLORS.get(label, "#333")

        st.markdown(
            f"<div style='padding:1rem;border-radius:8px;background:{color};"
            f"color:white;text-align:center;font-size:1.4rem;font-weight:700;'>"
            f"Predicted: {label}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Model: {result['model_name']}")

        # Confidence bars
        st.markdown("**Confidence (class probabilities)**")
        for cls in LABELS:
            st.progress(result["confidence"][cls], text=f"{cls}: {result['confidence'][cls]:.1%}")

        # Matched / missing terms
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Matched terms** (in resume)")
            if result["matched_terms"]:
                st.markdown(
                    " ".join(
                        f"`{t}`" for t in result["matched_terms"]
                    )
                )
            else:
                st.write("_None of the JD's top terms found in the resume._")

        with col2:
            st.markdown("**Missing terms** (not in resume)")
            if result["missing_terms"]:
                st.markdown(
                    " ".join(
                        f"`{t}`" for t in result["missing_terms"]
                    )
                )
            else:
                st.write("_All top JD terms appear in the resume._")

        st.caption(
            "The term lists summarise the job description's most distinctive terms "
            "and whether your resume contains them, as exact words. They are a guide "
            "to what to review, not the model's reasons for the label above: the model "
            "weighs the whole text. Recruiting, pay, benefits and equal-opportunity "
            "wording is left out."
        )

        st.info(
            "Caution: This is a readiness signal for students, not a hiring "
            "recommendation. The model was trained on software/data/accounting/"
            "business-analyst style roles; real PDFs often differ from the clean "
            "dataset text. Always review matched/missing terms yourself."
        )

        # Show that cleaning ran (PII stripped) without dumping full text
        cleaned_preview = clean_text(resume_raw)[:200]
        with st.expander("Cleaning preview (first 200 chars of cleaned resume)"):
            st.code(cleaned_preview, language=None)
