import pytest

from sentinel.agents.critic import run_critic
from sentinel.agents.graph import InvestigationEngine


@pytest.fixture(scope="module")
def engine(detection):
    return InvestigationEngine(detection, llm=None)


@pytest.fixture(scope="module")
def record(engine, detection):
    return engine.investigate(detection.alerts[0])


def test_investigation_pauses_for_human(record):
    assert record["status"] == "pending_review"
    assert record["human_decision"] == {}


def test_narrative_passes_critic(record):
    assert record["critic_report"]["passed"] is True
    assert record["critic_report"]["unsupported_numbers"] == []


def test_narrative_has_citations_and_sections(record):
    narrative = record["narrative"]
    assert "1. SUBJECT AND ACCOUNT INFORMATION" in narrative
    assert "5. INVESTIGATIVE STEPS" in narrative
    assert "[" in narrative and "§" in narrative


def test_audit_log_covers_all_steps(record):
    steps = {e["step"] for e in record["audit_log"]}
    assert {"planner", "tool_call", "policy_rag", "narrative", "critic"} <= steps


def test_human_decision_resumes_graph(engine, detection):
    rec = engine.investigate(detection.alerts[1])
    final = engine.decide(rec["investigation_id"], "file_sar", note="confirmed", analyst="t")
    assert final is not None
    assert final["status"] == "sar_filed"
    assert final["human_decision"]["action"] == "file_sar"
    assert any(e["step"] == "human_review" for e in final["audit_log"])


def test_critic_rejects_fabricated_numbers(record):
    tampered = record["narrative"] + (
        "\n\n4. BASIS FOR SUSPICION. The subject also moved $77,777,777.77 "
        "through 4242 shell companies."
    )
    report = run_critic(
        tampered, record["alert"], record["evidence"], record["retrieved_chunks"]
    )
    assert report["passed"] is False
    assert report["unsupported_numbers"]


def test_critic_rejects_invented_citations(record):
    tampered = record["narrative"].replace(
        record["retrieved_chunks"][0]["citation_key"], "FAKE-DOC §9"
    )
    report = run_critic(
        tampered, record["alert"], record["evidence"], record["retrieved_chunks"]
    )
    assert report["passed"] is False
