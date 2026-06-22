"""Policy / typology retrieval for grounded narrative generation.

Documents are section-chunked markdown files summarizing public AML
guidance (FATF typologies, FinCEN SAR narrative standards, Wolfsberg
monitoring principles). Each chunk carries a stable citation key, e.g.
``[AML-TYP-MULE §2]``, which the narrative generator embeds inline and
the critic verifies.

The default index is TF-IDF + cosine similarity: it is deterministic,
dependency-light, and runs anywhere (including free-tier deploys) with
zero model downloads. The ``PolicyRetriever`` interface is deliberately
minimal so the index can be swapped for dense embeddings + FAISS/pgvector
without touching the agent layer — see ARCHITECTURE.md for the trade-off
discussion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentinel.config import CORPUS_DIR

_HEADER_RE = re.compile(r"^# DOC:\s*(?P<doc_id>[A-Z0-9-]+)\s*\|\s*(?P<title>.+)$")


@dataclass
class RetrievedChunk:
    citation_key: str  # e.g. "AML-TYP-MULE §2"
    doc_id: str
    doc_title: str
    section_title: str
    text: str
    score: float

    def as_dict(self) -> dict:
        return {
            "citation_key": self.citation_key,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section_title": self.section_title,
            "text": self.text,
            "score": round(self.score, 4),
        }


def _load_chunks(corpus_dir: Path) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(corpus_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        m = _HEADER_RE.match(lines[0].strip())
        if not m:
            raise ValueError(f"Corpus file {path.name} missing '# DOC: ID | Title' header")
        doc_id, title = m.group("doc_id"), m.group("title").strip()

        section_title, buf, n = "", [], 0
        for line in lines[1:] + ["## __END__"]:
            if line.startswith("## "):
                text = "\n".join(buf).strip()
                if section_title and text:
                    n += 1
                    chunks.append(
                        {
                            "citation_key": f"{doc_id} §{n}",
                            "doc_id": doc_id,
                            "doc_title": title,
                            "section_title": section_title,
                            "text": text,
                        }
                    )
                section_title, buf = line[3:].strip(), []
            else:
                buf.append(line)
    return chunks


class PolicyRetriever:
    """TF-IDF cosine-similarity retriever over the policy corpus."""

    def __init__(self, corpus_dir: Path | None = None):
        self.chunks = _load_chunks(corpus_dir or CORPUS_DIR)
        if not self.chunks:
            raise RuntimeError("Policy corpus is empty.")
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        texts = [f"{c['section_title']}. {c['text']}" for c in self.chunks]
        self._matrix = self._vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        q = self._vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        return [
            RetrievedChunk(score=float(sims[i]), **self.chunks[i])
            for i in order
            if sims[i] > 0.0
        ]

    def chunk_by_key(self, citation_key: str) -> dict | None:
        return next(
            (c for c in self.chunks if c["citation_key"] == citation_key), None
        )

    @property
    def all_citation_keys(self) -> set[str]:
        return {c["citation_key"] for c in self.chunks}


# Typology -> retrieval queries used by the Policy-RAG agent node.
TYPOLOGY_QUERIES: dict[str, list[str]] = {
    "structuring": [
        "structuring smurfing transactions under reporting threshold red flags",
        "currency transaction report threshold aggregation evasion",
    ],
    "mule_fan_in": [
        "money mule funnel account fan-in pass-through red flags",
        "rapid forwarding of received funds dwell time investigation",
    ],
    "layering_chain": [
        "layering rapid movement of funds chains of accounts round-tripping",
        "circular flows high value transfers investigation expectations",
    ],
    "dormant_burst": [
        "dormant account reactivation sudden burst velocity red flags",
        "account takeover new payees velocity inconsistent profile",
    ],
    "unknown_anomaly": [
        "transaction monitoring behavioral baseline anomaly false positives",
        "risk based approach unusual patterns no apparent economic purpose",
    ],
}

# Queries always included: narrative drafting + process standards.
BASE_QUERIES = [
    "SAR narrative essential elements who what when where why",
    "alert investigation disposition documentation human review",
]
