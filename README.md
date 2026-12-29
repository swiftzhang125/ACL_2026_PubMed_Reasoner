# PubMed Reasoner

A 3-stage biomedical QA agent that searches PubMed, refines queries with self-critique, retrieves article evidence with early stopping, and generates an evidence-grounded final answer.

## Ranked retrieval and caffeine case study

The current version validates Boolean queries with ESearch, ranks papers by
PubMed relevance, citations, references, recency and verified PMC access,
and checks study design and conflicting findings before stopping.

Explore the [caffeine case study](case_studies/caffeine/README.md) and
[ranked execution trace](case_studies/caffeine/caffeine_ranked.json).
These are development runs for one question. The published benchmark
results predate these changes.

## Overview

This project implements a multi-stage reasoning pipeline for biomedical question answering over PubMed:

1. **Search with Self-Critic Query Refinement**
   - Converts a natural language biomedical question into a PubMed query
   - Iteratively evaluates and refines the query using self-critique
   - Optimizes for coverage, alignment, and low redundancy

2. **Reflective Article Retrieval with Early Stopping**
   - Retrieves candidate PubMed articles
   - Filters articles by title/abstract relevance
   - Extracts evidence in batches
   - Stops early once enough evidence has been collected

3. **Evidence-Grounded Response Generation**
   - Synthesizes extracted evidence into a coherent summary
   - Generates a final answer grounded in the evidence
   - Returns citations with PMID references

---

## File Structure

```text
pubmed/
├── pubmed_reasoner.py   # Main agent with all 3 stages
├── llm_utils.py         # Chat-model construction (temperature vs. reasoning effort)
├── pubmed_client.py     # PubMed E-utilities API wrapper
├── ranking.py           # Metadata scoring and weights
├── retrieval.py         # Query construction and evidence checks
├── case_studies/        # Example runs and tracing scripts
├── prompts.py           # All prompt templates
├── requirements.txt     # Dependencies
└── main.py              # CLI entry point / demo
```

---

## Quickstart

1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Set the OPENAI_API_KEY environment variable locally. In Bash, enter it
at the hidden prompt to keep it out of shell history.

```bash
read -rsp "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
```

3. Run
```bash
python main.py "Do leukotrienes play a key role in asthma?" \
  --task "Answer yes/no with justification" -v
```

For OpenAI reasoning models (o-series, GPT-5/GPT-6 families), which accept only the default temperature, pass a
reasoning effort instead, e.g. `--model gpt-6-luna --reasoning-effort low`.


# Publication
Please cite our papers if you use our idea or code:

```text
@article{zhang2026pubmed,
  title={PubMed Reasoner: Dynamic Reasoning-based Retrieval for Evidence-Grounded Biomedical Question Answering},
  author={Zhang, Yiqing and Liu, Xiaozhong and Murai, Fabricio},
  journal={arXiv preprint arXiv:2603.27335},
  year={2026}
}
```
# License
This project is licensed under the [Apache License 2.0](LICENSE).

## Evidence sources

This revision adds PMC retrieval. Commit d1f38f6 requests PubMed abstracts.
The release does not establish which full texts or missing-text policy were
used for the published scores. This implementation cannot establish replication.

Search and coarse filtering use PubMed metadata. For each retained record
reached before early stopping, the default extractor uses the PubMed PMCID
to request PMC XML with EFetch. It requires a matching PMID and body paragraphs.
The model receives up to 5,000 abstract characters plus up to 12,000 body
characters (first 4,000 and last 8,000 for longer bodies). Middle sections,
tables and figures may be missed. Citation source pmc_body describes the
input, without asserting that the extracted claim came from the body.

Missing IDs, failed PMC requests and unusable bodies fall back to the abstract.
Records without usable evidence are skipped. Use python main.py --abstract-only
or PubMedReasoner(abstract_only=True) for an abstract comparison. Keep model,
questions and retrieval settings fixed and report source counts alongside scores.
Set NCBI_API_KEY optionally. Run python -m unittest test_pubmed offline.

## Query selection and evidence checks

The model proposes question phrases and synonyms once. The compiler keeps
one mandatory group per concept, combines groups with AND, and combines
alternatives with OR. Only quoted title/abstract terms are emitted. ESearch
translations, counts and warnings are saved in search_history. A search
with warnings or no records cannot win. Ties favor the earlier query.
The critic sees the first ten records and measured scores and chooses
synonyms. A repeated proposal tries all alternatives once before stopping.

Coverage averages the fraction of groups matched per record. Alignment
weights complete matches in title plus abstract at 70% and title alone at
30%. Redundancy measures repeated normalized titles. The lexical component uses
(0.4 × coverage + 0.6 × alignment) × unique title fraction × min(1, n/5).
These are lexical heuristics. The critic's separate estimates guide revision
and do not override ranking. The initial concept selection still needs review.

Screening defaults to human studies. PubMed publication types and species
tags supplement title/abstract classification. Extraction requires a direct
outcome. Early stopping requires three distinct PMIDs, two known designs
including a trial or systematic review, consistent direction, and positive
model checks for independence, quality and sufficiency without contradictions.
These thresholds are provisional. Animal-only questions and single-design
evidence sets may exhaust all batches. Exhaustion with evidence still produces
a qualified answer. Inspect sufficiency in the returned result.

Run `python -m unittest test_pubmed test_retrieval test_ranking` offline.
For a paid live comparison, follow the [case study instructions](case_studies/caffeine/README.md).

## Paper ranking

Run the CLI with an exported OPENAI_API_KEY. The following example uses
the defaults. Python callers can pass citation_weight, reference_weight,
recency_weight and full_text_weight to PubMedReasoner.

```bash
.venv/bin/python main.py "Does caffeine reduce sleep duration?" \
  --citation-weight 0.15 --reference-weight 0.05 \
  --recency-weight 0.15 --full-text-weight 0.15 --verbose
```

Ranking applies within each query's max_articles PubMed relevance window.
Increase that window to consider more papers. PubMed order has weight 0.5
with a score of 10/(9 + one-based position). Add the weighted signals below
and divide by the total weight. Ties preserve PubMed order.

| Signal | Source and scaling |
|---|---|
| Citations | Incoming PubMed ELink cited-in links, log1p scaled to 1 at 1,000 |
| References | PubMed XML bibliography length or outgoing ELink references, log1p scaled to 1 at 100 |
| Recency | Publication year, halving every five years |
| Full text | PMC body paragraphs successfully fetched and matched by PMID |

Counts are incomplete and database-specific. Missing counts and failed
lookups earn zero bonus. Publication year uses journal date first, then
article date or MedlineDate. PMC checks add network time before screening.
The agent caches body passages within the run. Abstract-only mode disables
the full-text weight. Set all four weights to zero for legacy ordering.

The critic sees ranked snippets. The query score multiplies the lexical
score by 0.8 + 0.2 × mean normalized metadata bonus over the top ten.
Screening, evidence batches, sufficiency input, synthesis input and final
citations preserve paper ranking among accepted records. Study design and
contradiction checks remain separate. Metadata cannot establish study validity.

In caffeine_ranked.json, search_and_fetch shows original PubMed order.
Inspect the final event's search_history[].ranking for sorted PMIDs, original
positions, counts, year, verified body status and scores. The final citations
carry the same metadata. Run python -m unittest test_ranking offline.
