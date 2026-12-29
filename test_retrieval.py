import unittest
from unittest.mock import Mock
from pubmed_client import Article
from pubmed_reasoner import PubMedReasoner
from retrieval import build_query, concepts, metrics, study_type, sufficient

QUESTION = "Does caffeine reduce sleep duration?"
GROUPS = [["caffeine"], ["reduce sleep duration", "total sleep time"]]


class Pipeline(unittest.TestCase):
    def test_preserve_outcome(self):
        query = build_query(concepts(QUESTION, GROUPS), ["2010:2023[pdat]", "total sleep time"])
        self.assertEqual(query, '("caffeine"[tiab]) AND ("sleep duration"[tiab] OR "total sleep time"[tiab])')
        with self.assertRaises(ValueError):
            concepts(QUESTION, [["caffeine[mesh] OR tea"]])

    def test_best_retained(self):
        agent = PubMedReasoner.__new__(PubMedReasoner)
        agent.max_articles = 10
        agent.max_self_critic_iterations = 2
        agent._generate_initial_query = Mock(return_value={"groups": GROUPS})
        agent._self_critic_refine = Mock(return_value={"selected": ["total sleep time"]})
        agent.pubmed = Mock()
        agent.pubmed.validation = {"issues": []}
        good = [Article("1", "Caffeine and sleep duration", "")]
        agent.pubmed.search_and_fetch.side_effect = [good, [Article("2", "Tea", "")]]
        query, records = agent.search_with_self_critic(QUESTION)
        self.assertEqual(records, good)
        self.assertNotIn(" OR ", query)
        self.assertEqual(len(agent.history), 2)

    def test_duplicate(self):
        a = Article("1", "Caffeine", "")
        result = metrics([a, a], concepts(QUESTION, GROUPS))
        self.assertEqual(result["redundancy"], .5)
        self.assertEqual(result["alignment"], 0)

    def test_species(self):
        a = Article("1", "Fly study", "", tags=("Animals",))
        self.assertEqual(study_type(a, "trial"), "animal")

    def test_stop(self):
        pool = [dict(pmid=i, design=d, direction="supports")
                for i, d in enumerate(["review", "trial", "trial"])]
        judgment = dict(is_sufficient=True, independent=True, adequate_quality=True, contradictions=False)
        self.assertTrue(sufficient(pool, judgment))
        self.assertFalse(sufficient(pool, dict(judgment, independent=False)))
        self.assertFalse(sufficient(pool, dict(judgment, contradictions=True)))
        pool[0]["direction"] = "neutral"
        self.assertFalse(sufficient(pool, judgment))

    def test_extraction_schema(self):
        from prompts import EVIDENCE_EXTRACTION_PROMPT
        prompt = EVIDENCE_EXTRACTION_PROMPT.format(
            natural_language_question=QUESTION, pmid="1", title="Title",
            source="abstract", article_text="Text")
        for field in ("direct", "direction", "limitations", "aligned"):
            self.assertIn(f'"{field}":', prompt)

    def test_validation_warning(self):
        agent = PubMedReasoner.__new__(PubMedReasoner)
        agent.max_articles = 10
        agent.max_self_critic_iterations = 0
        agent._generate_initial_query = Mock(return_value={"groups": GROUPS})
        agent.pubmed = Mock()
        agent.pubmed.validation = {"issues": ["Phrase not found"]}
        agent.pubmed.search_and_fetch.return_value = [Article("1", "Caffeine and sleep duration", "")]
        self.assertEqual(agent.search_with_self_critic(QUESTION)[1], [])
