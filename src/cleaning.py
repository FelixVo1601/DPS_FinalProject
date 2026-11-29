"""
Text cleaning utilities for resumes and job descriptions.

Used identically during training and at prediction time (Streamlit app).
Removes emails and phone numbers (PII); names and addresses are kept.
"""

from __future__ import annotations

import re

# Email pattern (simple, covers most common forms)
EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Phone numbers: 10-digit North American, e.g. (123) 456-7890 or +1 123 456 7890,
# and other "+<country code> ..." numbers. Longer digit runs and date ranges are left.
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[\s\-.]?)?(?:\(\d{3}\)\s?|\d{3}[\s\-.]?)\d{3}[\s\-.]?\d{4}(?!\d)"
    r"|(?<![\w+])\+\d{1,3}(?:[\s\-.]?\(?\d{2,5}\)?){2,5}(?!\d)"
)

# Collapse runs of whitespace (spaces, tabs, newlines) into a single space
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str, lowercase: bool = True) -> str:
    """
    Clean a resume or job-description string.

    Steps
    -----
    1. Coerce None / non-string to empty string.
    2. Optionally lower-case (needed for TF-IDF / baseline).
    3. Strip email addresses and phone numbers (PII).
    4. Normalize whitespace to single spaces and strip ends.

    Parameters
    ----------
    text : str
        Raw text.
    lowercase : bool
        If True (default), convert to lowercase.

    Returns
    -------
    str
        Cleaned text.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    if lowercase:
        text = text.lower()

    # Remove PII — replace with a space so neighboring tokens stay separate
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)

    # Normalize whitespace
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_pair(resume_text: str, jd_text: str, lowercase: bool = True) -> tuple[str, str]:
    """Clean a (resume, job description) pair with the same settings."""
    return clean_text(resume_text, lowercase=lowercase), clean_text(jd_text, lowercase=lowercase)
