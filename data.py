"""Read and download the data: TREC judgments (NIST), PubMed articles, vectors on disk."""

import gzip
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# -------------------- folders and vectors


@dataclass(frozen=True)
class Paths:
    root: Path = Path("data")

    @property
    def raw(self):
        return Path(self.root) / "raw"

    @property
    def index(self):
        return Path(self.root) / "index"


def save_part(folder, ids, vectors):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = folder / f"part-{len(list(folder.glob('part-*.npz'))):03d}.npz"
    np.savez_compressed(name, ids=np.array(ids), vectors=vectors.astype(np.float16))


def load_vectors(folder):
    """Return {id: row} and the matrix, or two empty objects when nothing was computed."""
    parts = [np.load(name) for name in sorted(Path(folder).glob("part-*.npz"))]
    if not parts:
        return {}, np.empty((0, 0), dtype=np.float32)
    ids = np.concatenate([part["ids"] for part in parts])
    vectors = np.concatenate([part["vectors"] for part in parts]).astype(np.float32)
    return {str(name): row for row, name in enumerate(ids)}, vectors


# -------------------- TREC Precision Medicine: topics and expert judgments

TREC = "https://trec.nist.gov/data/precmed/"
TREC_FILES = {
    "topics2019.xml": TREC + "topics2019.xml",
    "qrels2019.txt": TREC + "qrels-treceval-abstracts.2019.txt",
    "topics2020.xml": TREC + "topics2020.xml",
    "qrels2020.txt": TREC + "qrels-reduced-phase1-treceval-2020.txt",
    "evidence2020.txt": TREC + "qrels-expgains-phase2.txt",
}


@dataclass(frozen=True)
class Topic:
    number: int
    disease: str
    gene: str
    treatment: str = ""

    @property
    def keywords(self):
        """For BM25: only the words that matter."""
        return " ".join(part for part in (self.treatment, self.gene, self.disease) if part)

    @property
    def sentence(self):
        """For the language model: a short natural phrase."""
        sentence = f"{self.treatment or 'targeted treatment'} for {self.disease}"
        return f"{sentence} with {self.gene} alteration" if self.gene else sentence

    @property
    def entities(self):
        """What the article should name: the gene, and the drug when there is one."""
        return [part for part in (self.gene.split("(")[0].strip(), self.treatment) if part]


def read_topics(path):
    topics = []
    for node in ET.parse(path).getroot().iter("topic"):

        def text(tag, node=node):
            return " ".join((node.findtext(tag) or "").split())

        topics.append(Topic(int(node.get("number")), text("disease"), text("gene"), text("treatment")))
    return topics


def read_qrels(path):
    """Lines look like: topic, 0, article, grade. Judgments below zero mean "not judged"."""
    qrels = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    qrels = pd.DataFrame({"topic": qrels[0].astype(int), "pmid": qrels[2], "grade": qrels.iloc[:, -1].astype(int)})
    return qrels[qrels["grade"] >= 0].drop_duplicates(["topic", "pmid"]).reset_index(drop=True)


# -------------------- PubMed, through the official service (NCBI E-utilities)

PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PAUSE = 0.4  # NCBI allows three requests per second without a key.


def ask(service, params, tries=6):
    """POST, with a longer pause after each failure."""
    params = {"db": "pubmed", "tool": "oncology-evidence", **params}
    for attempt in range(tries):
        try:
            time.sleep(PAUSE)
            answer = requests.post(PUBMED + service, data=params, timeout=90)
            answer.raise_for_status()
            return answer
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def search_pubmed(query, limit):
    params = {"term": query, "retmax": limit, "retmode": "json", "sort": "relevance"}
    return ask("esearch.fcgi", params).json()["esearchresult"]["idlist"]


def _text(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def parse_articles(xml):
    """Keep the title, the abstract and what the librarians of the NLM added."""
    articles = []
    for node in ET.fromstring(xml).iter("PubmedArticle"):
        citation = node.find("MedlineCitation")
        article = citation.find("Article")
        date = article.find("Journal/JournalIssue/PubDate")
        year = _text(date)[:4] if date is not None else ""
        articles.append(
            {
                "pmid": citation.findtext("PMID"),
                "title": _text(article.find("ArticleTitle")),
                "abstract": " ".join(_text(part) for part in article.findall("Abstract/AbstractText")),
                "year": int(year) if year.isdigit() else None,
                "types": [_text(kind) for kind in article.findall("PublicationTypeList/PublicationType")],
                "mesh": [_text(term) for term in citation.findall("MeshHeadingList/MeshHeading/DescriptorName")],
            }
        )
    return articles


def read_articles(path):
    path = Path(path)
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf8") as file:
        return {article["pmid"]: article for article in map(json.loads, file)}


def download_articles(pmids, path, batch=200):
    """Add the missing articles to the file. Safe to stop and start again."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    known = read_articles(path)
    missing = [pmid for pmid in dict.fromkeys(pmids) if pmid not in known]
    for start in range(0, len(missing), batch):
        ids = ",".join(missing[start : start + batch])
        articles = parse_articles(ask("efetch.fcgi", {"id": ids, "retmode": "xml"}).content)
        with gzip.open(path, "at", encoding="utf8") as file:
            file.writelines(json.dumps(article, ensure_ascii=False) + "\n" for article in articles)
        print(f"\r  {min(start + batch, len(missing)):,} / {len(missing):,} articles", end="", flush=True)
    if missing:
        print()
    return read_articles(path)
