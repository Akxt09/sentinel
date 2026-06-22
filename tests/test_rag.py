import pytest

from sentinel.rag.retriever import PolicyRetriever


@pytest.fixture(scope="module")
def retriever():
    return PolicyRetriever()


def test_corpus_loads_with_citation_keys(retriever):
    assert len(retriever.chunks) >= 20
    for c in retriever.chunks:
        assert "§" in c["citation_key"]


def test_structuring_query_finds_structuring_doc(retriever):
    results = retriever.retrieve("transfers just under the 10,000 reporting threshold")
    assert results[0].doc_id in {"AML-TYP-STRUCT", "REG-THRESH"}


def test_mule_query_finds_mule_doc(retriever):
    results = retriever.retrieve("funnel account receiving from many senders and forwarding")
    assert results[0].doc_id == "AML-TYP-MULE"


def test_sar_query_finds_narrative_guide(retriever):
    results = retriever.retrieve("what must a SAR narrative contain who what when where why")
    assert results[0].doc_id == "SAR-NARR-GUIDE"
