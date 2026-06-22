"""Offline evaluation harness.

Three eval suites, mirroring the three layers of the system:

1. **Detection** — precision / recall / F1 / ROC-AUC for the tabular
   stage alone vs. the combined tabular+graph detector (quantifies the
   recall lift the graph layer buys), plus alert-queue precision.
2. **Retrieval** — hit@1 / hit@3 against a golden query->document set.
3. **Narrative grounding** — runs the full agentic pipeline over every
   alert and measures critic pass rate, citation coverage, unsupported
   numeric claims, and self-correction retries. With an LLM configured,
   an LLM-as-judge rubric (faithfulness / completeness / tone) is added
   on a sample of narratives.

Results land in ``artifacts/eval_results.json`` and feed the Metrics
dashboard.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sentinel.agents.graph import InvestigationEngine
from sentinel.detection.pipeline import DetectionResult
from sentinel.rag.retriever import PolicyRetriever

GOLDEN_RETRIEVAL: list[tuple[str, str]] = [
    ("transactions kept just under the cash reporting threshold", "AML-TYP-STRUCT"),
    ("many unrelated senders crediting one account which forwards funds", "AML-TYP-MULE"),
    ("funds moving rapidly through chains of accounts back to the origin", "AML-TYP-LAYER"),
    ("inactive dormant account suddenly bursts with transfers", "AML-TYP-DORM"),
    ("what are the essential elements of a SAR narrative", "SAR-NARR-GUIDE"),
    ("model risk management explainability of monitoring models", "WOLF-MON-PRIN"),
    ("currency transaction report aggregation of same-day transactions", "REG-THRESH"),
    ("enhanced due diligence for high risk jurisdictions", "FATF-RBA"),
    ("how many days to file after detection of suspicious facts", "INV-PROC"),
]


def eval_retrieval(retriever: PolicyRetriever) -> dict:
    hits1 = hits3 = 0
    cases = []
    for query, expected_doc in GOLDEN_RETRIEVAL:
        results = retriever.retrieve(query, top_k=3)
        got = [r.doc_id for r in results]
        h1, h3 = got[:1] == [expected_doc], expected_doc in got
        hits1 += h1
        hits3 += h3
        cases.append(
            {"query": query, "expected": expected_doc, "top3": got,
             "hit_at_1": h1, "hit_at_3": h3}
        )
    n = len(GOLDEN_RETRIEVAL)
    return {
        "hit_at_1": round(hits1 / n, 4),
        "hit_at_3": round(hits3 / n, 4),
        "n_queries": n,
        "cases": cases,
    }


def eval_alert_queue(detection: DetectionResult) -> dict:
    alerts = detection.alerts
    if not alerts:
        return {"n_alerts": 0}
    tp = sum(a["_true_label"] for a in alerts)
    typology_correct = sum(
        1
        for a in alerts
        if a["_true_label"] and a["typology_hypothesis"] == a["_true_typology"]
    )
    return {
        "n_alerts": len(alerts),
        "alert_precision": round(tp / len(alerts), 4),
        "true_positives_in_queue": tp,
        "typology_hypothesis_accuracy": round(typology_correct / tp, 4) if tp else None,
    }


def eval_narratives(engine: InvestigationEngine, max_alerts: int | None = None) -> dict:
    alerts = engine.detection.alerts[:max_alerts] if max_alerts else engine.detection.alerts
    if not alerts:
        return {"n_investigations": 0}
    passes, coverages, citations, retries, unsupported = 0, [], [], [], 0
    for alert in alerts:
        rec = engine.investigate(alert)
        report = rec["critic_report"]
        passes += bool(report.get("passed"))
        coverages.append(report.get("citation_coverage", 0.0))
        citations.append(report.get("n_citations", 0))
        retries.append(rec["narrative_attempts"] - 1)
        unsupported += len(report.get("unsupported_numbers", []))
    n = len(alerts)
    return {
        "n_investigations": n,
        "critic_pass_rate": round(passes / n, 4),
        "avg_citation_coverage": round(sum(coverages) / n, 4),
        "avg_citations_per_narrative": round(sum(citations) / n, 2),
        "total_unsupported_claims": unsupported,
        "avg_self_correction_retries": round(sum(retries) / n, 2),
    }


JUDGE_PROMPT = """You are auditing a draft Suspicious Activity Report narrative.
Rate it 0.0-1.0 on each criterion and reply ONLY with JSON:
{{"faithfulness": x, "completeness": x, "professional_tone": x}}

faithfulness: every claim is supported by the EVIDENCE provided.
completeness: covers who/what/when/where/why/how.
professional_tone: regulator-ready, factual, frames suspicion correctly.

EVIDENCE:
{evidence}

NARRATIVE:
{narrative}
"""


def eval_llm_judge(engine: InvestigationEngine, sample: int = 5) -> dict | None:
    if engine.llm is None:
        return None
    scores: list[dict] = []
    for alert in engine.detection.alerts[:sample]:
        rec = engine.investigate(alert)
        prompt = JUDGE_PROMPT.format(
            evidence=json.dumps(rec["evidence"], indent=2)[:6000],
            narrative=rec["narrative"][:6000],
        )
        try:
            resp = engine.llm.invoke(prompt)
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            start, end = text.find("{"), text.rfind("}") + 1
            scores.append(json.loads(text[start:end]))
        except Exception:
            continue
    if not scores:
        return None
    keys = ["faithfulness", "completeness", "professional_tone"]
    return {
        "n_judged": len(scores),
        **{
            k: round(sum(float(s.get(k, 0)) for s in scores) / len(scores), 4)
            for k in keys
        },
    }


def run_full_eval(
    detection: DetectionResult,
    engine: InvestigationEngine | None = None,
    artifacts_dir: Path | None = None,
    max_alerts: int | None = None,
) -> dict:
    engine = engine or InvestigationEngine(detection)
    results = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "detection": detection.metrics,
        "alert_queue": eval_alert_queue(detection),
        "retrieval": eval_retrieval(engine.retriever),
        "narrative_grounding": eval_narratives(engine, max_alerts=max_alerts),
    }
    judge = eval_llm_judge(engine) if engine.llm is not None else None
    if judge:
        results["llm_as_judge"] = judge
    if artifacts_dir:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "eval_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    return results
