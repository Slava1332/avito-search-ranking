"""Normalize exact-match tokens and define the IDF correction weight."""


from functools import lru_cache
from ranking_features import REDACTED, WORD_PATTERN


CORRECTION_WEIGHT = 0.40


@lru_cache(maxsize=50_000)
def tokens(text):
    normalized = (text or "").lower().replace("ё", "е").replace(REDACTED, " ")
    return frozenset(WORD_PATTERN.findall(normalized))
