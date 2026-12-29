"""
PubMed Reasoner: 3-stage biomedical QA agent implementing the paper's pipeline.
"""

import json
from retrieval import build_query, concepts, metrics, study_type, sufficient
import logging
from ranking import DEFAULTS, rank, weights

from llm_utils import make_llm

from prompts import (
    COARSE_FILTER_PROMPT,
    EVIDENCE_EXTRACTION_PROMPT,
    QA_PROMPT,
    CONCEPT_PROMPT,
    REFLECTIVE_SUFFICIENCY_PROMPT,
    SELF_CRITIC_PROMPT,
    SUMMARY_PROMPT,
)

from pubmed_client import Article, PubMedClient

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    """Extract and parse JSON from LLM output, handling markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        # Strip ```json ... ``` wrapper
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


class PubMedReasoner:
    ranking_weights = dict.fromkeys(DEFAULTS, 0)

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_self_critic_iterations: int = 3,
        max_articles: int = 20,
        batch_size: int = 5,
        pubmed_api_key: str | None = None,
        reasoning_effort: str | None = None,
        abstract_only: bool = False,
        citation_weight: float = DEFAULTS["citation"],
        reference_weight: float = DEFAULTS["reference"],
        recency_weight: float = DEFAULTS["recency"],
        full_text_weight: float = DEFAULTS["full_text"],
    ):
        self.ranking_weights = weights(citation=citation_weight, reference=reference_weight,
                                       recency=recency_weight, full_text=full_text_weight)
        if abstract_only:
            self.ranking_weights["full_text"] = 0
        self.passages = {}
        self.llm = make_llm(model, temperature, reasoning_effort)
        self.abstract_only = abstract_only
        self.pubmed = PubMedClient(api_key=pubmed_api_key)

        self.max_self_critic_iterations = max_self_critic_iterations
        self.max_articles = max_articles
        self.batch_size = batch_size


    # ------------------------------------------------------------
    # Stage 1: Search with Self-Critic Query Refinement
    # ------------------------------------------------------------

    def _generate_initial_query(self, question: str, context: str = "") -> dict:
        """Generate initial PubMed query from natural language question."""
        chain = CONCEPT_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "context": context or "None",
        })
        return _parse_json(result.content)


    def _self_critic_refine(
        self,
        question: str,
        search_meta: str,
        search_history: str,
    ) -> dict:
        """Run self-critic to evaluate and refine the query."""
        chain = SELF_CRITIC_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "search_meta": search_meta or "None",
            "search_history": search_history or "None",
        })
        return _parse_json(result.content)


    def search_with_self_critic(
        self,
        question: str,
        context: str = "",
    ) -> tuple[list, list[Article]]:
        """
        Stage 1: Generate and iteratively refine PubMed query.

        Returns the optimized query and the final set of retrieved articles.
        """
        logger.info("=== Stage 1: Search with Self-Critic Query Refinement ===")

        plan = self._generate_initial_query(question, context)
        bank = concepts(question, plan["groups"])
        self.animal_question = plan.get("animal_question") is True
        self.history = []
        self.passages = {}
        self.sufficiency = []
        selected = []
        seen = set()
        candidates = []
        for step in range(self.max_self_critic_iterations + 1):
            query = build_query(bank, selected)
            if query in seen:
                break
            seen.add(query)
            records = self.pubmed.search_and_fetch(query, max_results=self.max_articles)
            config = self.ranking_weights
            if any(config.values()):
                self.pubmed.enrich(records, config)
                for article in records:
                    if article.pmcid and config["full_text"]:
                        if article.pmid not in self.passages:
                            self.passages[article.pmid] = self.pubmed.evidence_text(article)
                        article.body_available = self.passages[article.pmid][0] == "pmc_body"
                records = rank(records, config)
            measured = metrics(records[:10], bank)
            if records and any(config.values()):
                top = records[:10]
                quality = sum(a.ranking["bonus"] for a in top) / (len(top) * sum(config.values()))
                measured["metadata"] = quality
                measured["lexical"] = measured["score"]
                measured["score"] *= .8 + .2 * quality
            validation = self.pubmed.validation
            row = dict(query=query, validation=validation, measured=measured,
                       ranking=[dict(pmid=a.pmid, **(a.ranking or {})) for a in records])
            self.history.append(row)
            logger.info("Query %s scores %s", query, measured)
            if records and not validation["issues"]:
                candidates.append((measured["score"], query, records))
            if step == self.max_self_critic_iterations:
                break
            snippets = [(a.title, a.abstract[:900]) for a in records[:10]]
            critic = self._self_critic_refine(
                question, json.dumps([bank, row, snippets]), json.dumps([r["query"] for r in self.history]))
            row["critic"] = critic
            selected = critic.get("selected") or []
            if not isinstance(selected, list):
                selected = []
            if build_query(bank, selected) in seen:
                selected = [t for terms in bank.values() for t in terms]
        if not candidates:
            return query, []
        _, best, articles = max(candidates, key=lambda item: item[0])
        logger.info("Selected query %s", best)
        return best, articles

    def _coarse_filter(
        self,
        question: str,
        articles: list[Article],
    ) -> list[Article]:
        """Filter articles by title/abstract relevance."""
        if not articles:
            return []

        articles_str = "\n\n".join(
            f"PMID: {a.pmid}\nTitle: {a.title}\nAbstract: {a.abstract[:900]}"
            for a in articles
        )

        chain = COARSE_FILTER_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "articles_str": articles_str,
        })

        parsed = _parse_json(result.content)
        decisions = parsed if isinstance(parsed, list) else parsed.get("decisions", [])
        if isinstance(decisions, dict):
            decisions = [dict(d, pmid=k) for k, d in decisions.items() if isinstance(d, dict)]
        by_id = {str(d.get("pmid")): d for d in decisions if isinstance(d, dict)}
        self.designs = {}
        filtered = []
        for article in articles:
            decision = by_id.get(article.pmid, {})
            design = study_type(article, decision.get("design"))
            animal = design == "animal" or decision.get("design") == "animal"
            if decision.get("keep") is not True or animal != self.animal_question:
                continue
            if not animal and decision.get("human") is not True:
                continue
            self.designs[article.pmid] = design
            filtered.append(article)
        if any(self.ranking_weights.values()):
            filtered = rank(filtered, self.ranking_weights)
        else:
            filtered.sort(key=lambda a: self.designs[a.pmid] not in {"review", "trial"})
        logger.info(
            f"Coarse filter: {len(filtered)}/{len(articles)} articles retained"
        )
        return filtered


    def _extract_evidence(
        self,
        question: str,
        article: Article,
    ) -> dict | None:
        """Extract evidence from a single article."""
        source, text = self.passages.get(article.pmid) or self.pubmed.evidence_text(article, self.abstract_only)
        if not text:
            return None
        chain = EVIDENCE_EXTRACTION_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "pmid": article.pmid,
            "title": article.title,
            "article_text": text,
            "source": source,
        })

        parsed = _parse_json(result.content)
        if (parsed.get("aligned") is True and parsed.get("direct") is True
                and parsed.get("evidence")):
            return {
                "pmid": article.pmid,
                "title": article.title,
                "evidence": parsed["evidence"],
                "design": self.designs[article.pmid],
                "ranking": article.ranking,
                "direction": parsed.get("direction", "unclear"),
                "limitations": parsed.get("limitations", ""),
                "source": source,
                "pmcid": article.pmcid,
            }
        return None


    def _check_sufficiency(
        self,
        question: str,
        evidence_pool: list[dict],
        context: str = "",
    ) -> bool:
        """Check if accumulated evidence is sufficient to answer the question."""
        if not evidence_pool:
            return False

        search_results_str = "\n\n".join(
            f"[PMID:{e['pmid']}] {json.dumps(e)}" for e in evidence_pool
        )

        chain = REFLECTIVE_SUFFICIENCY_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "search_results_str": search_results_str,
            "context": context or "None",
        })

        parsed = _parse_json(result.content)
        is_sufficient = sufficient(evidence_pool, parsed)
        self.sufficiency.append(dict(judgment=parsed, stop=is_sufficient, size=len(evidence_pool)))
        logger.info(
            f"Sufficiency check: {is_sufficient} - {parsed.get('rationale', '')}"
        )
        return is_sufficient


    def reflective_retrieval(
        self,
        question: str,
        articles: list[Article],
        context: str = "",
    ) -> list[dict]:
        """
        Stage 2: Reflective article retrieval with early stopping.

        Returns the curated evidence pool.
        """
        logger.info("\n=== Stage 2: Reflective Article Retrieval ===")

        # Coarse filtering
        filtered = self._coarse_filter(question, articles)

        # Process in batches with early stopping
        evidence_pool: list[dict] = []

        for batch_idx in range(0, len(filtered), self.batch_size):
            batch = filtered[batch_idx : batch_idx + self.batch_size]
            batch_num = batch_idx // self.batch_size + 1
            logger.info(
                f"\n--- Processing batch {batch_num} "
                f"({len(batch)} articles) ---"
            )

            # Extract evidence from each article in the batch
            for article in batch:
                evidence = self._extract_evidence(question, article)
                if evidence:
                    evidence_pool.append(evidence)
                    logger.info(
                        f"  Extracted evidence from PMID:{article.pmid}"
                    )

            # Check if we have sufficient evidence
            if self._check_sufficiency(question, evidence_pool, context):
                logger.info(
                    f"Early stopping at batch {batch_num} - "
                    f"sufficient evidence ({len(evidence_pool)} pieces)"
                )
                break

        logger.info(f"Total evidence collected: {len(evidence_pool)} pieces")
        return evidence_pool
    


    # ------------------------------------------------------------
    # Stage 3: Evidence-Grounded Response Generation
    # ------------------------------------------------------------

    def _generate_summary(self, evidence_pool: list[dict]) -> str:
        """Generate summary-of-evidence from the evidence pool."""
        raw_sources = "\n\n".join(
            f"[PMID:{e['pmid']}] {json.dumps(e)}" for e in evidence_pool
        )

        chain = SUMMARY_PROMPT | self.llm
        result = chain.invoke({"raw_sources": raw_sources})
        parsed = _parse_json(result.content)

        return parsed.get("verified_sources", "")


    def _generate_response(
        self,
        question: str,
        summary: str,
        task_instruction: str = "",
        context: str = "",
    ) -> dict:
        """Generate final evidence-grounded response."""
        chain = QA_PROMPT | self.llm
        result = chain.invoke({
            "natural_language_question": question,
            "task_instruction": task_instruction
            or "Provide a comprehensive answer with supporting evidence.",
            "context": context or "None",
            "sources": summary,
        })
        return _parse_json(result.content)


    def generate_response(
        self,
        question: str,
        evidence_pool: list[dict],
        task_instruction: str = "",
        context: str = "",
    ) -> dict:
        """
        Stage 3: Evidence-grounded response generation.

        Returns dict with 'answer', 'rationale', 'citations'.
        """
        logger.info("\n=== Stage 3: Evidence-Grounded Response Generation ===")

        # Summary-of-Evidence
        summary = self._generate_summary(evidence_pool)
        logger.info(f"Summary of Evidence: {summary[:200]}...")

        # Final response
        response = self._generate_response(
            question, summary, task_instruction, context
        )

        # Attach citation list
        citations = [
            {key: e.get(key, "") for key in ("pmid", "title", "source", "pmcid", "ranking")}
            for e in evidence_pool
        ]

        response["citations"] = citations
        response["summary_of_evidence"] = summary

        return response
    

    # ------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------

    def run(
        self,
        question: str,
        task_instruction: str = "",
        context: str = "",
    ) -> dict:
        """
        Run the full PubMed Reasoner pipeline.

        Args:
            question: The biomedical question to answer.
            task_instruction: Optional task specification (e.g., "answer yes/no").
            context: Optional additional context.

        Returns:
            dict with 'answer', 'rationale', 'citations', 'summary_of_evidence',
            and 'query'.
        """

        # Stage 1
        query, articles = self.search_with_self_critic(question, context)

        # Stage 2
        evidence_pool = self.reflective_retrieval(question, articles, context)

        audit = dict(ranking_weights=self.ranking_weights, search_history=self.history, sufficiency=self.sufficiency)
        if not evidence_pool:
            logger.warning("No eligible evidence.")
            return {
                **audit,
                "answer": "Insufficient evidence found in PubMed.",
                "rationale": "No relevant articles were retrieved.",
                "citations": [],
                "summary_of_evidence": "",
                "query": query,
            }

        if not self.sufficiency[-1]["stop"]:
            task_instruction += " Evidence checks incomplete. Use only supplied evidence, describe uncertainty and conflicting findings, avoid categorical conclusions."
        # Stage 3
        response = self.generate_response(
            question, evidence_pool, task_instruction, context
        )
        response.update(audit)
        response["query"] = query

        return response