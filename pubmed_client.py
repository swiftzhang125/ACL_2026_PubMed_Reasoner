"""
PubMed E-utilities API wrapper for searching and fetching articles.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from http.client import IncompleteRead
import logging
import os
import re


ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# Free tier: 3 requests/sec
MIN_REQUEST_INTERVAL = 0.34


@dataclass
class Article:
    pmid: str
    title: str
    abstract: str
    pmcid: str = ""
    tags: tuple = ()
    year: int | None = None
    citations: int | None = None
    references: int | None = None
    position: int | None = None
    body_available: bool | None = None
    ranking: dict | None = None


class PubMedClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("NCBI_API_KEY")
        self._last_request_time = 0.0
        self.links = {}

    def _rate_limit(self):
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)
        self._last_request_time = time.monotonic()

    def search(self, query: str, max_results: int = 20) -> list[str]:
        """Search PubMed and return a list of PMIDs."""

        params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "xml",
            "sort": "relevance",
        }

        root = self._xml(ESEARCH_URL, params)
        self.validation = {
            "translation": root.findtext("QueryTranslation", ""),
            "issues": [x.text for path in ("ErrorList/*", "WarningList/*")
                       for x in root.findall(path)],
            "count": root.findtext("Count"),
        }
        return [id_elem.text for id_elem in root.findall(".//Id") if id_elem.text]

    def fetch_articles(self, pmids: list[str]) -> list[Article]:
        """Fetch title and abstract for a list of PMIDs."""
        if not pmids:
            return []


        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }

        root = self._xml(EFETCH_URL, params)

        articles = []
        for art in root.findall(".//PubmedArticle"):
            pmid_elem = art.find(".//PMID")
            title_elem = art.find(".//ArticleTitle")
            abstract_parts = art.findall(".//AbstractText")

            pmid = pmid_elem.text if pmid_elem is not None and pmid_elem.text else ""
            # Use itertext(): `.text` stops at the first inline child tag (<i>, <sup>, <sub>, ...),
            # which truncates titles/abstracts that italicize e.g. species or gene names.
            title = "".join(title_elem.itertext()).strip() if title_elem is not None else ""

            abstract = " ".join(
                "".join(part.itertext()).strip() for part in abstract_parts
            ).strip()

            pmcid = art.findtext("./PubmedData/ArticleIdList/ArticleId[@IdType='pmc']", "").strip()
            if pmid in pmids:
                tags = tuple(x.text for path in (".//PublicationType", ".//MeshHeading/DescriptorName")
                             for x in art.findall(path) if x.text)
                pub = "./MedlineCitation/Article/"
                stamp = (art.findtext(pub + "Journal/JournalIssue/PubDate/Year")
                         or art.findtext(pub + "ArticleDate/Year")
                         or art.findtext(pub + "Journal/JournalIssue/PubDate/MedlineDate", ""))
                year = re.search(r"\b[12]\d{3}\b", stamp)
                refs = len(art.findall("./PubmedData/ReferenceList//Reference"))
                articles.append(Article(pmid, title, abstract, pmcid, tags,
                                        int(year[0]) if year else None, references=refs or None))

        records = {a.pmid: a for a in articles}
        return [records[i] for i in dict.fromkeys(pmids) if i in records]

    def search_and_fetch(self, query: str, max_results: int = 20) -> list[Article]:
        """Search PubMed and fetch article details in one call."""
        pmids = self.search(query, max_results=max_results)
        if not pmids:
            return []
        return self.fetch_articles(pmids)

    def enrich(self, articles, config):
        for key, link, field in (("citation", "pubmed_pubmed_citedin", "citations"),
                                 ("reference", "pubmed_pubmed_refs", "references")):
            if not config[key]:
                continue
            ids = [a.pmid for a in articles if (link, a.pmid) not in self.links
                   and getattr(a, field) is None]
            for start in range(0, len(ids), 20):
                chunk = ids[start:start + 20]
                try:
                    root = self._xml(ESEARCH_URL.replace("esearch", "elink"), {
                        "dbfrom": "pubmed", "db": "pubmed", "id": chunk,
                        "linkname": link, "retmode": "xml"})
                except RuntimeError:
                    logging.warning("Could not retrieve %s counts", link)
                    continue
                for group in root.findall("./LinkSet"):
                    source = group.findall("./IdList/Id")
                    if len(source) != 1 or source[0].text not in chunk:
                        continue
                    targets = {x.text for db in group.findall("LinkSetDb")
                               if db.findtext("LinkName") == link for x in db.findall("Link/Id")}
                    self.links[link, source[0].text] = len(targets) or None
            for article in articles:
                if getattr(article, field) is None:
                    setattr(article, field, self.links.get((link, article.pmid)))

    def _xml(self, url, params):
        params = dict(params, tool="pubmed_reasoner")
        if self.api_key:
            params["api_key"] = self.api_key
        for attempt in range(3):
            self._rate_limit()
            delay = 2 ** attempt
            try:
                with urlopen(url, data=urlencode(params, doseq=True).encode(), timeout=30) as response:
                    root = ET.fromstring(response.read())
                if root.tag.lower() != "error" and root.find(".//ERROR") is None:
                    return root
            except HTTPError as exc:
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"NCBI HTTP {exc.code}") from None
                retry = exc.headers.get("Retry-After", "")
                if retry.isdigit():
                    delay = max(delay, int(retry))
            except (OSError, IncompleteRead, ET.ParseError):
                pass
            if attempt < 2 and delay <= 60:
                time.sleep(delay)
            else:
                break
        raise RuntimeError(f"NCBI {params['db']} retrieval failed")

    def evidence_text(self, article: Article, abstract_only=False):
        """Return source and bounded extraction input for one retained record."""
        abstract = article.abstract[:5000]
        fallback = ("abstract", abstract) if abstract else ("unavailable", "")
        if abstract_only or not re.fullmatch(r"PMC[0-9]+", article.pmcid):
            return fallback
        try:
            root = self._xml(EFETCH_URL, {
                "db": "pmc", "id": article.pmcid[3:], "retmode": "xml"
            })
        except RuntimeError:
            logging.warning("PMC retrieval failed for PMID %s", article.pmid)
            return fallback

        for record in root.iter("article"):
            pmid = record.findtext("./front/article-meta/article-id[@pub-id-type='pmid']")
            if pmid != article.pmid:
                continue
            paragraphs = [" ".join("".join(p.itertext()).split())
                          for p in record.findall("./body//p")]
            body = "\n".join(filter(None, paragraphs))
            if body:
                if len(body) > 12000:
                    body = body[:4000] + "\n[…]\n" + body[-8000:]
                return "pmc_body", f"Abstract: {abstract}\nPMC body passages: {body}"
        return fallback
