import unittest
from unittest.mock import patch
from io import BytesIO
from pubmed_client import Article, PubMedClient


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.client = PubMedClient()
        self.article = Article("7", "Title", "Summary", "PMC42")

    @patch("pubmed_client.time.sleep")
    @patch("pubmed_client.urlopen")
    def test_pipeline(self, request, sleep):
        request.side_effect = [
            TimeoutError(), BytesIO(b"<broken"),
            BytesIO(b"<result><IdList><Id>7</Id></IdList></result>"),
            BytesIO(b"""<set><PubmedArticle><MedlineCitation><PMID>7</PMID>
            <Article><ArticleTitle>Title</ArticleTitle><Abstract><AbstractText>Sum<i>mary</i></AbstractText></Abstract></Article>
            </MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC42</ArticleId>
            </ArticleIdList></PubmedData></PubmedArticle></set>"""),
            BytesIO(b"""<article><front><article-meta><article-id pub-id-type="pmid">7</article-id>
            </article-meta></front><body><sec><p>Body <i>text</i></p></sec></body></article>""")]
        articles = self.client.search_and_fetch("topic")
        self.assertEqual(articles, [self.article])
        source, text = self.client.evidence_text(articles[0])
        self.assertEqual(source, "pmc_body")
        self.assertIn("Body text", text)
        self.assertIn(b"db=pmc&id=42", request.call_args.kwargs["data"])

    @patch("pubmed_client.urlopen")
    def test_skip(self, request):
        self.assertEqual(self.client.evidence_text(self.article, True), ("abstract", "Summary"))
        self.assertEqual(self.client.evidence_text(Article("8", "Title", "")), ("unavailable", ""))
        request.assert_not_called()

    @patch("pubmed_client.time.sleep")
    @patch("pubmed_client.urlopen")
    def test_fallback(self, request, sleep):
        request.side_effect = [BytesIO(b"<article><body><p>unverified</p></body></article>"),
                               TimeoutError(), TimeoutError(), TimeoutError()]
        for _ in range(2):
            self.assertEqual(self.client.evidence_text(self.article), ("abstract", "Summary"))
        self.assertEqual(request.call_count, 4)
