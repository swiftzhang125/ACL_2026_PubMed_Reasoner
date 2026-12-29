"""Rank PubMed candidates within a question, using fixed scales across queries."""
from datetime import date
from math import isfinite, log1p

DEFAULTS = dict(citation=.15, reference=.05, recency=.15, full_text=.15)


def weights(**values):
    if any(not isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("Ranking weights must be finite and nonnegative")
    return values


def rank(records, config, year=None):
    year = year or date.today().year
    for index, article in enumerate(records):
        if article.position is None:
            article.position = index + 1
        signals = dict(
            citation=log1p(article.citations or 0) / log1p(1000),
            reference=log1p(article.references or 0) / log1p(100),
            recency=2 ** (-max(0, year - article.year) / 5) if article.year else 0,
            full_text=float(article.body_available if article.body_available is not None
                            else bool(article.pmcid)),
        )
        bonus = sum(config[k] * min(1, signals[k]) for k in config)
        relevance = 10 / (9 + article.position)
        article.ranking = dict(position=article.position, citations=article.citations,
                               references=article.references, year=article.year,
                               pmcid=article.pmcid, body_available=article.body_available,
                               bonus=bonus, score=(.5 * relevance + bonus) / (.5 + sum(config.values())))
    return sorted(records, key=lambda a: (-a.ranking["score"], a.position))
