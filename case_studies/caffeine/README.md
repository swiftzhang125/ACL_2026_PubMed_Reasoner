# Does caffeine reduce sleep duration?

These saved traces show how retrieval decisions changed during development.
Each JSON file contains the question and a chronological list of events.

| Run | What to inspect |
|---|---|
| [Original](caffeine_run.json) | The critic drifted from sleep duration to sleep disorders and introduced a date restriction. |
| [Validation failure](caffeine_validation_failure.json) | PubMed rejected directional phrases. This run motivated stripping directional verbs. |
| [Improved](caffeine_improved.json) | Mandatory outcome terms and query scoring preserved the narrower query. Four evidence records produced a qualified answer. |
| [Ranked](caffeine_ranked.json) | Citation counts, references, recency and verified PMC access changed paper order. Six citations survived screening and extraction. |

In the ranked run, the initial query scored 0.793 and the expanded query
scored 0.748. PMID 37767430 moved from fourth to second place. The
agent processed two batches and flagged unresolved contradictory evidence.
These scores describe retrieval, not the probability that an answer is correct.

Compare raw PubMed order in `search_and_fetch` with the sorted records under
`final.search_history[].ranking`. See `final.sufficiency` for each stopping
decision and `final.citations` for the evidence used in synthesis.

## Run the current version

Follow the [repository quickstart](../../README.md#quickstart) and run from
the repository root with OPENAI_API_KEY exported. This calls OpenAI and
NCBI and incurs model usage charges.

```bash
python -m case_studies.caffeine.trace_caffeine
```

New traces go into the ignored local_runs directory. The runner preserves
the four archived examples. Results can change with model outputs, PubMed
indexing and citation counts.
