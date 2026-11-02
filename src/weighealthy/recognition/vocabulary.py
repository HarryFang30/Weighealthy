"""Map free-form food names to Vocabulary entries."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from rapidfuzz import fuzz, process

UNKNOWN = "unknown"
EXACT_ENOUGH = 75
WORD_OVERLAP_ENOUGH = 90

ALIASES = {
    "bean": "white beans",
    "beetroot": "beets",
    "dressing": "salad dressing",
    "green": "mixed greens",
    "salad green": "mixed greens",
    "meat": "beef",
    # The Vocabulary's "pepper" is the seasoning, which models are told not to list.
    "pepper": "bell peppers",
    "green pepper": "bell peppers",
    "red pepper": "bell peppers",
    "sweet pepper": "bell peppers",
    "yellow pepper": "bell peppers",
    "spinach": "spinach (raw)",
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
        simplified = " ".join(w for w in re.findall(r"[\w()'-]+", name) if w not in QUALIFIERS)
        for candidate in (name, simplified):
            for form in (candidate, *_number_variants(candidate)):
                if form in self._aliases:
                    return self._aliases[form]
            for form in (candidate, *_number_variants(candidate)):
                if form in self._lookup:
                    return form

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


def _number_variants(name: str) -> list[str]:
    """The name with its last word in other singular and plural spellings."""
    head, _, word = name.rpartition(" ")
    forms = [word + "s", word + "es"]
    if word.endswith("y"):
        forms.append(word[:-1] + "ies")
    if word.endswith("ies"):
        forms.append(word[:-3] + "y")
    if word.endswith("es"):
        forms.append(word[:-2])
    if word.endswith("s"):
        forms.append(word[:-1])
    return [f"{head} {form}".strip() for form in forms]
