"""Rule-based relevance filter: is a job title a *core* ML/AI role?

Core = the main job is building or running ML/AI models (see labels/relevance_gold.csv).
Measured on the 150-posting gold set (v2): precision 0.96, recall 0.92, F1 0.94.
"""
import re

# AI/ML terms in English, German (KI) and French (IA)
_AI = (r"(?:ai|a\.i\.|ml|ai/ml|ml/ai|machine[\s-]?learning|deep[\s-]?learning|llm|"
       r"gen\s?ai|generative\s+ai|nlp|computer\s+vision|ki|ia|agentic\s+ai)")
# optional "/ML" and at most one modifier word between the AI term and the role
_MOD = (r"(?:\s*/\s*\w+)?(?:\s+(?:platform|automation|full[\s-]?stack|fullstack|software|"
        r"research|ops|infrastructure|systems|solutions?))?")

_CORE_ROLE = [
    rf"\b{_AI}{_MOD}\s+(?:engineer|scientist|researcher|developer|specialist)\b",
    r"\b(?:engineer|scientist|researcher)\b[^|]*\b(?:machine learning|deep learning|nlp|computer vision|llm)\b",
    r"\bdata[\s-]?scien(?:ce|tist)",
    r"\bapplied scientist\b",
    r"\bmlops\b",
    r"\bhead of (?:ml|ai|machine learning|data science)\b",
    r"\bing[ée]nieur(?:e)?\s+(?:ia|ml|machine learning)\b",
    r"\b(?:ia|ki)\s+(?:embarqu|engineer)",
]
# training-course ads disguised as jobs
_EXCLUDE = [r"\bprompt engineer", r"\bno experience\b", r"\btrainee ai\b"]

_CORE_RE = re.compile("|".join(_CORE_ROLE), flags=re.IGNORECASE)
_EXCLUDE_RE = re.compile("|".join(_EXCLUDE), flags=re.IGNORECASE)


def is_core_ml_role(title: str | None) -> bool:
    """True if the title describes a core ML/AI role."""
    if not title:
        return False
    return bool(_CORE_RE.search(title)) and not _EXCLUDE_RE.search(title)