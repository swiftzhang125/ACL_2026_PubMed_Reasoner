import unittest
from unittest.mock import Mock
from xml.etree import ElementTree as ET

from pubmed_client import Article, PubMedClient
from ranking import DEFAULTS, rank, weights


class Ranking(unittest.TestCase):
    def test_individual_weights(self):
        for key, field in [("citation", "citations"), ("reference", "references"),
                           ("recency", "year"), ("full_text", "body_available")]:
            first = Article("1", "", "", pmcid="PMC1", body_available=False)
            second = Article("2", "", "")
            setattr(second, field, True if key == "full_text" else 2026)
            self.assertEqual(rank([first, second], {key: 1}, 2026)[0], second)
            self.assertEqual(rank([first, second], {key: 0}, 2026)[0], first)

    def test_year(self):
        first = Article("1", "", "", year=2000)
        second = Article("2", "", "", year=2026)
        self.assertEqual(rank([first, second], DEFAULTS, 2026)[0], second)

    def test_counts(self):
        client = PubMedClient()
        client._xml = Mock(return_value=ET.fromstring("""
        <eLinkResult><LinkSet><IdList><Id>2</Id></IdList>
        <LinkSetDb><LinkName>pubmed_pubmed_citedin</LinkName>
        <Link><Id>4</Id></Link><Link><Id>5</Id></Link></LinkSetDb>
        </LinkSet><LinkSet><IdList><Id>1</Id></IdList></LinkSet></eLinkResult>"""))
        rows = [Article("1", "", ""), Article("2", "", "")]
        for _ in range(2):
            client.enrich(rows, dict(citation=1, reference=0))
        self.assertEqual(client._xml.call_count, 1)
        self.assertIsNone(rows[0].citations)
        self.assertEqual(rows[1].citations, 2)

    def test_invalid(self):
        for value in [-1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                weights(recency=value)
