"""
The one tokenizer used by the baseline, the TF-IDF features and the explanation.

Keeps technical terms such as c++, c#, .net and node.js. A dot joins words only
before a known suffix, because postings often glue sentences together
("improvement.participate").
"""

from __future__ import annotations

import re

TOKEN_PATTERN = (
    r"(?<![a-z0-9])(?:\.net(?![a-z])|[a-z0-9]+[+#]*(?:-[a-z0-9]+[+#]*)*"
    r"(?:\.(?:js|net|io)(?![a-z]))?)"
)
_TOKEN_RE = re.compile(TOKEN_PATTERN)


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens of two or more characters."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]
