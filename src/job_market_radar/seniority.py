"""Seniority labels from job titles (weak labels) + removal of seniority words from features.

Labels come ONLY from the title. Because of that, the seniority words must be removed from
the title before it is used as a model feature, otherwise the model just re-learns this rule
(label leakage).
"""
import re

_ROLE_LEVEL = r"\b({})\b(?=\s*(?:$|[-–,(|/]))"   # roman level at the end of a phrase: "Engineer II"

_LEVEL_PATTERNS = {
    "junior": [
        r"\bjunior\b", r"\bjr\b\.?", r"\bintern(?:ship)?\b", r"\bstage\b", r"\bstagiaire\b",
        r"\balternan(?:ce|t)\b", r"\bapprentic\w*", r"\bwerkstudent\w*", r"\bworking student\b",
        r"\btrainee\w*", r"\bgraduate\b", r"\bentry[\s-]level\b", r"\bpraktik\w*",
        _ROLE_LEVEL.format("i"),
    ],
    "mid": [
        r"\bmedior\b", r"\bmid[\s-]?level\b", r"\bintermediate\b", r"\bconfirm[ée]e?\b",
        _ROLE_LEVEL.format("ii"),
    ],
    "senior": [
        r"\bsenior\b", r"\bsr\b\.?", r"\blead\b", r"\bstaff\b", r"\bprincipal\b", r"\bhead of\b",
        r"\bdirector\b", r"\bmanager\b", r"\bvp\b", r"\bchief\b", r"\bdistinguished\b",
        r"\bteam ?lead\w*", r"\bleiter\w*", r"\bpartner\b", r"\bmanaging\b",
        _ROLE_LEVEL.format("iii|iv"),
    ],
}
_LEVEL_RES = {level: re.compile("|".join(p), re.IGNORECASE) for level, p in _LEVEL_PATTERNS.items()}
# "(Senior) Data Scientist" means "mid OR senior" → ambiguous
_OPTIONAL_SENIOR_RE = re.compile(r"\(\s*(?:senior|sr\.?)\s*\)", re.IGNORECASE)
_ALL_TERMS_RE = re.compile("|".join(p for ps in _LEVEL_PATTERNS.values() for p in ps), re.IGNORECASE)


def seniority_from_title(title: str | None) -> str | None:
    """'junior' / 'mid' / 'senior', or None when the title is unmarked or ambiguous."""
    if not title or _OPTIONAL_SENIOR_RE.search(title):
        return None
    levels = {level for level, rx in _LEVEL_RES.items() if rx.search(title)}
    return levels.pop() if len(levels) == 1 else None


def remove_seniority_terms(title: str | None) -> str:
    """Title with every seniority word removed, safe to use as a model feature."""
    cleaned = _ALL_TERMS_RE.sub(" ", title or "")
    cleaned = re.sub(r"\(\s*\)", " ", cleaned)          # leftover empty brackets
    return re.sub(r"\s+", " ", cleaned).strip(" -–,/|")