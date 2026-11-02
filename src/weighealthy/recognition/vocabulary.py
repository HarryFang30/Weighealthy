"""Map free-form food names to Vocabulary entries."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from rapidfuzz import fuzz, process

UNKNOWN = "unknown"
EXACT_ENOUGH = 75
WORD_OVERLAP_ENOUGH = 90

ALIASES = {
    "egg": "eggs",
    "greens": "mixed greens",
    "salad greens": "mixed greens",
    "spinach": "spinach (raw)",
    "tomato slices": "tomatoes",
}
QUALIFIERS = {
    "chopped",
    "chunks",
    "cubes",
    "diced",
    "fillet",
    "fresh",
    "pieces",
    "shredded",
    "sliced",
    "slices",
    "steamed",
    "wedges",
}


class Vocabulary:
    """The canonical food names that every Food Item maps to."""

    def __init__(self, names: Iterable[str], aliases: Mapping[str, str] = ALIASES) -> None:
        self.names = list(names)
        self._lookup = set(self.names)
        self._aliases = aliases

    def match(self, name: str) -> str:
        """Return the closest entry, or UNKNOWN when nothing is close."""
        name = name.strip().lower()
        if name in self._lookup:
            return name
        if name in self._aliases:
            return self._aliases[name]

        simplified = " ".join(w for w in re.findall(r"[\w()'-]+", name) if w not in QUALIFIERS)
        if simplified in self._lookup:
            return simplified
        if simplified in self._aliases:
            return self._aliases[simplified]

        whole = process.extractOne(
            simplified, self.names, scorer=fuzz.ratio, score_cutoff=EXACT_ENOUGH
        )
        if whole is not None:
            return whole[0]

        # A longer phrase such as "kung pao chicken" contains a simpler entry: take the longest.
        contained = process.extract(
            simplified,
            self.names,
            scorer=fuzz.token_set_ratio,
            score_cutoff=WORD_OVERLAP_ENOUGH,
            limit=None,
        )
        words = set(simplified.split())
        inside = [entry for entry, _, _ in contained if set(entry.split()) <= words]
        return max(inside, key=len) if inside else UNKNOWN
