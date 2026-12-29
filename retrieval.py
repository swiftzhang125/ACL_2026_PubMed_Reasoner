"""Constrained PubMed queries and observable retrieval checks."""
import re


def clean(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def concepts(question, groups):
    bank = {}
    for group in groups:
        if not isinstance(group, list) or not group:
            raise ValueError("Expected a nonempty list of terms")
        terms = []
        for term in group:
            if not isinstance(term, str) or not re.fullmatch(r"[\w /+.-]{1,80}", term):
                continue
            if re.search(r"\b(AND|OR|NOT)\b", term, re.I) or not clean(term):
                continue
            term = re.sub(r"^(?:reduce|decrease|increase|lower|improve|shorten|prolong|prevent|affect|change|diminish|raise)s?\s+", "", term.strip(), flags=re.I)
            terms.append(term)
        if not terms or not isinstance(group[0], str) or clean(terms[0]) not in clean(group[0]) or f" {clean(terms[0])} " not in f" {clean(question)} ":
            raise ValueError("Invalid question anchor")
        bank[terms[0]] = list(dict.fromkeys(terms))[:5]
    if not bank:
        raise ValueError("Missing question concepts")
    return bank


def build_query(bank, selected):
    # Only allow predefined synonyms. The original anchors are mandatory.
    clauses = []
    for anchor, terms in bank.items():
        choices = [anchor] + [t for t in terms[1:] if t in selected]
        clauses.append("(" + " OR ".join(f'"{t}"[tiab]' for t in choices) + ")")
    return " AND ".join(clauses)


def metrics(records, bank):
    rows = [f" {clean(a.title + ' ' + a.abstract)} " for a in records]
    hits = [sum(any(f" {clean(t)} " in row for t in terms)
                for terms in bank.values()) for row in rows]
    n = max(len(rows), 1)
    coverage = sum(hits) / (n * len(bank))
    title_hits = sum(all(any(f" {clean(t)} " in f" {clean(a.title)} " for t in terms)
                         for terms in bank.values()) for a in records)
    alignment = .7 * hits.count(len(bank)) / n + .3 * title_hits / n
    redundancy = 1 - len({clean(a.title) or a.pmid for a in records}) / n
    return dict(coverage=coverage, alignment=alignment, redundancy=redundancy,
                score=(.4 * coverage + .6 * alignment) * (1 - redundancy)
                      * min(1, len(rows) / 5))


def study_type(article, inferred):
    tags = set(article.tags)
    if "Animals" in tags and "Humans" not in tags:
        return "animal"
    if tags & {"Systematic Review", "Meta-Analysis"}:
        return "review"
    if tags & {"Clinical Trial", "Randomized Controlled Trial", "Controlled Clinical Trial"}:
        return "trial"
    if "Observational Study" in tags:
        return "observational"
    return inferred if inferred in {"animal", "review", "trial", "observational"} else "other"


def sufficient(pool, judgment):
    designs = {e["design"] for e in pool}
    directions = {e["direction"] for e in pool}
    return (len({e["pmid"] for e in pool}) >= 3
            and len(designs - {"other"}) >= 2
            and bool(designs & {"trial", "review"})
            and len(directions) == 1 and directions <= {"supports", "opposes", "neutral"}
            and judgment.get("is_sufficient") is True
            and judgment.get("independent") is True
            and judgment.get("adequate_quality") is True
            and judgment.get("contradictions") is False)
