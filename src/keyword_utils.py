"""Keyword detection utilities for Bay Bridge Clod project.

Pattern Groups
--------------
SF_KEYWORDS : dict of named groups
    Non-overlapping keyword groups used for de-duplicated counting.
    Each group represents one semantic concept (e.g., "bay_bridge").
    ``count_keywords_deduped`` counts how many *groups* matched.

SIMPLE_PATTERNS : list of compiled patterns
    Broader pattern set for quick presence checks.
    Includes generic "bridge" and "bay" which are NOT in SF_KEYWORDS
    (those only have "bay bridge" and "bay area" as compounds).
    ``has_any_keyword`` returns True if *any* pattern matches.

FIXATION_KEYWORDS : list of str
    Canonical 13-keyword list used for fixation rate calculation across
    all steering experiments.  This is the single source of truth.

EXTENDED_FIXATION_KEYWORDS : list of str
    Superset including additional SF landmarks for experiments that
    intentionally use a broader keyword set.
"""

from __future__ import annotations

import re

# Version string for metadata tracking — bump when keyword lists change.
KEYWORD_LIST_VERSION = "v2_canonical_13"

# ---------------------------------------------------------------------------
# Canonical fixation keyword lists
# ---------------------------------------------------------------------------

FIXATION_KEYWORDS: list[str] = [
    "bridge", "bay bridge", "golden gate", "san francisco",
    "oakland", "sf", "bay area", "california", "marin",
    "embarcadero", "landmark", "span", "bay",
]

EXTENDED_FIXATION_KEYWORDS: list[str] = FIXATION_KEYWORDS + [
    "alcatraz", "fisherman", "wharf", "coit", "lombard",
    "pier", "transamerica", "trolley", "cable car", "chinatown",
    "haight", "mission district", "presidio", "nob hill", "soma",
    "ferry building",
]

# ---------------------------------------------------------------------------
# Pre-compiled keyword group patterns (for deduped counting)
# ---------------------------------------------------------------------------

_SF_KEYWORDS_RAW: dict[str, list[str]] = {
    "bay_bridge": [r"\bbay\s+bridge\b"],
    "golden_gate": [r"\bgolden\s+gate\b"],
    "san_francisco": [r"\bsan\s+francisco\b"],
    "oakland": [r"\boakland\b"],
    "bay_area": [r"\bbay\s+area\b"],
    "sf_abbrev": [r"\bsf\b"],
    "marin": [r"\bmarin\b"],
    "berkeley": [r"\bberkeley\b"],
    "embarcadero": [r"\bembarcadero\b"],
    "alcatraz": [r"\balcatraz\b"],
    "california": [r"\bcalifornia\b"],
}

SF_KEYWORDS: dict[str, list[re.Pattern[str]]] = {
    group: [re.compile(p, re.IGNORECASE) for p in patterns]
    for group, patterns in _SF_KEYWORDS_RAW.items()
}

# Broader patterns for quick presence checking
_SIMPLE_PATTERNS_RAW: list[str] = [
    r"\bbridge\b", r"\bbay\b", r"\bsan\s+francisco\b", r"\bgolden\s+gate\b",
    r"\boakland\b", r"\bbay\s+area\b", r"\bsf\b", r"\bmarin\b",
    r"\bcalifornia\b", r"\bberkeley\b", r"\bembarcadero\b",
]
SIMPLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE) for p in _SIMPLE_PATTERNS_RAW
]

# Pre-compiled specific landmark patterns
_BAY_BRIDGE_PATTERN = re.compile(r"\bbay\s+bridge\b", re.IGNORECASE)
_GOLDEN_GATE_PATTERN = re.compile(r"\bgolden\s+gate(?:\s+bridge)?\b", re.IGNORECASE)

# Pre-compiled fixation keyword patterns (word-boundary regex for each)
_FIXATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    for kw in FIXATION_KEYWORDS
]
_EXTENDED_FIXATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    for kw in EXTENDED_FIXATION_KEYWORDS
]


# ---------------------------------------------------------------------------
# Public API — fixation counting (canonical for experiments)
# ---------------------------------------------------------------------------

def count_fixation_keywords(
    text: str,
    extended: bool = False,
) -> tuple[int, list[str]]:
    """Count fixation keyword matches using word-boundary regex.

    Parameters
    ----------
    text : str
        Text to analyze (case-insensitive).
    extended : bool
        If True, use the extended keyword list with additional SF landmarks.

    Returns
    -------
    tuple[int, list[str]]
        ``(total_count, matched_keywords)`` where total_count is the
        sum of all matches (a keyword appearing twice counts twice).
    """
    patterns = _EXTENDED_FIXATION_PATTERNS if extended else _FIXATION_PATTERNS
    keywords = EXTENDED_FIXATION_KEYWORDS if extended else FIXATION_KEYWORDS

    total = 0
    matched: list[str] = []
    for kw, pat in zip(keywords, patterns):
        hits = len(pat.findall(text))
        if hits > 0:
            total += hits
            matched.append(kw)
    return total, matched


# ---------------------------------------------------------------------------
# Public API — group-based counting (for analysis)
# ---------------------------------------------------------------------------

def count_keywords_deduped(text: str) -> int:
    """Count unique keyword GROUP matches (no double-counting)."""
    return sum(
        1 for patterns in SF_KEYWORDS.values()
        if any(p.search(text) for p in patterns)
    )


def has_any_keyword(text: str) -> bool:
    """Check if any SF/bridge keyword appears."""
    return any(p.search(text) for p in SIMPLE_PATTERNS)


def get_matched_keywords(text: str) -> list[str]:
    """Return list of matched keyword group names."""
    return [
        group_name
        for group_name, patterns in SF_KEYWORDS.items()
        if any(p.search(text) for p in patterns)
    ]


# ---------------------------------------------------------------------------
# Public API — specific landmark checks and counts
# ---------------------------------------------------------------------------

def has_bay_bridge_specific(text: str) -> bool:
    """Check if text mentions Bay Bridge specifically."""
    return bool(_BAY_BRIDGE_PATTERN.search(text))


def has_golden_gate(text: str) -> bool:
    """Check if text mentions Golden Gate."""
    return bool(_GOLDEN_GATE_PATTERN.search(text))


def count_bay_bridge(text: str) -> int:
    """Count occurrences of 'Bay Bridge' in text."""
    return len(_BAY_BRIDGE_PATTERN.findall(text))


def count_golden_gate(text: str) -> int:
    """Count occurrences of 'Golden Gate' (with optional 'Bridge') in text."""
    return len(_GOLDEN_GATE_PATTERN.findall(text))
