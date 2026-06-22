"""LangGraph node implementations.

Each node is a pure function over ``InvestigationState`` that returns a
partial state update plus append-only audit-log entries. The audit log
is the regulatory backbone of the system: every plan, tool call,
retrieval, draft, critique, and human decision is recorded with a
timestamp.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from sentinel.agents.critic import run_critic
from sentinel.agents.narrative import (
    LLM_SYSTEM_PROMPT,
    build_llm_prompt,
    compose_narrative,
)
from sentinel.agents.state import InvestigationState
from sentinel.agents.tools import InvestigationTools
from sentinel.config import settings
from sentinel.rag.retriever import BASE_QUERIES, TYPOLOGY_QUERIES, PolicyRetriever


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _entry(step: str, summary: str, **data) -> dict:
    return {"ts": _now(), "step": step, "summary": summary, "data": data}


PLAN_TEMPLATES: dict[str, list[str]] = {
    "structuring": [
        "Profile the subject (sender) and beneficiary accounts.",
        "Aggregate all sub-threshold ($8,500-$9,999) transfers by the subject within ±72h.",
        "Compare the aggregate against the $10,000 reporting threshold.",
        "Retrieve structuring typology and threshold-evasion policy guidance.",
        "Draft a SAR narrative with inline citations; run critic verification.",
    ],
    "mule_fan_in": [
        "Profile both endpoint accounts and identify the funnel candidate.",
        "Quantify fan-in: distinct senders, inbound value, forwarding ratio, dwell time.",
        "Trace the main onward destinations of consolidated funds.",
        "Retrieve money-mule / funnel-account typology guidance.",
        "Draft a SAR narrative with inline citations; run critic verification.",
    ],
    "layering_chain": [
        "Profile both endpoint accounts.",
        "Trace funds hop-by-hop forward from the alerted transfer; test for round-tripping.",
        "Measure value retention and elapsed time across the chain.",
        "Retrieve layering / rapid-movement typology guidance.",
        "Draft a SAR narrative with inline citations; run critic verification.",
    ],
    "dormant_burst": [
        "Profile the subject account and build its full activity timeline.",
        "Measure the dormancy period and the burst window velocity.",
        "Identify counterparty dispersion of the burst.",
        "Retrieve dormant-account-reactivation typology guidance.",
        "Draft a SAR narrative with inline citations; run critic verification.",
    ],
    "unknown_anomaly": [
        "Profile both endpoint accounts.",
        "Reconstruct the subject's behavioral baseline and quantify the deviation.",
        "Review network context for relational risk.",
        "Retrieve monitoring-principles and risk-based-approach guidance.",
        "Draft a SAR narrative with inline citations; run critic verification.",
    ],
}


class InvestigationNodes:
    """Binds the graph nodes to their dependencies (tools, retriever, LLM)."""

    def __init__(self, tools: InvestigationTools, retriever: PolicyRetriever, llm=None):
        self.tools = tools
        self.retriever = retriever
        self.llm = llm

    # ------------------------------------------------------------- planner
    def planner(self, state: InvestigationState) -> dict:
        alert = state["alert"]
        typ = alert["typology_hypothesis"]
        plan = PLAN_TEMPLATES.get(typ, PLAN_TEMPLATES["unknown_anomaly"])
        return {
            "plan": plan,
            "status": "investigating",
            "audit_log": [
                _entry(
                    "planner",
                    f"Decomposed alert {alert['alert_id']} "
                    f"(hypothesis: {typ}) into a {len(plan)}-step plan.",
                    plan=plan,
                )
            ],
        }

    # ------------------------------------------------------------ evidence
    def evidence(self, state: InvestigationState) -> dict:
        alert = state["alert"]
        typ = alert["typology_hypothesis"]
        log: list[dict] = []
        evidence: dict = {}

        def call(name: str, fn, *args, **kwargs):
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            log.append(
                _entry("tool_call", f"{name} completed in {ms}ms",
                       tool=name, duration_ms=ms, result=out)
            )
            return out

        evidence["sender_summary"] = call(
            f"account_summary({alert['sender']})",
            self.tools.account_summary, alert["sender"],
        )
        evidence["receiver_summary"] = call(
            f"account_summary({alert['receiver']})",
            self.tools.account_summary, alert["receiver"],
        )

        if typ == "structuring":
            evidence["under_threshold_cluster"] = call(
                "related_under_threshold",
                self.tools.related_under_threshold,
                alert["sender"], alert["ts_hours"],
            )
        elif typ == "mule_fan_in":
            funnel = (
                alert["receiver"]
                if evidence["receiver_summary"].get("fan_in", 0)
                >= evidence["sender_summary"].get("fan_in", 0)
                else alert["sender"]
            )
            evidence["fan_in_analysis"] = call(
                f"fan_in_analysis({funnel})",
                self.tools.fan_in_analysis, funnel, alert["ts_hours"],
            )
        elif typ == "layering_chain":
            evidence["chain_trace"] = call(
                "chain_trace", self.tools.chain_trace, alert["txn_id"]
            )
        else:  # dormant_burst & unknown_anomaly
            evidence["activity_timeline"] = call(
                f"activity_timeline({alert['sender']})",
                self.tools.activity_timeline, alert["sender"],
            )

        return {"evidence": evidence, "audit_log": log}

    # ----------------------------------------------------------- policy RAG
    def policy_rag(self, state: InvestigationState) -> dict:
        typ = state["alert"]["typology_hypothesis"]
        queries = TYPOLOGY_QUERIES.get(typ, TYPOLOGY_QUERIES["unknown_anomaly"]) + BASE_QUERIES
        best: dict[str, dict] = {}
        for q in queries:
            for chunk in self.retriever.retrieve(q, top_k=settings.rag_top_k):
                d = chunk.as_dict()
                key = d["citation_key"]
                if key not in best or d["score"] > best[key]["score"]:
                    best[key] = d
        chunks = sorted(best.values(), key=lambda c: c["score"], reverse=True)
        return {
            "retrieved_chunks": chunks,
            "audit_log": [
                _entry(
                    "policy_rag",
                    f"Retrieved {len(chunks)} unique policy chunks across "
                    f"{len(queries)} queries.",
                    queries=queries,
                    citation_keys=[c["citation_key"] for c in chunks],
                )
            ],
        }

    # ------------------------------------------------------------ narrative
    def narrative(self, state: InvestigationState) -> dict:
        attempts = state.get("narrative_attempts", 0)
        feedback = state.get("critic_feedback", "")
        # Final retry always falls back to the deterministic engine, which
        # is grounded by construction — the demo can never dead-end.
        use_llm = self.llm is not None and attempts < settings.max_critic_retries
        usage = dict(state.get("llm_usage", {"input_tokens": 0, "output_tokens": 0}))

        if use_llm:
            prompt = build_llm_prompt(
                state["investigation_id"], state["alert"],
                state["evidence"], state["retrieved_chunks"], feedback,
            )
            resp = self.llm.invoke(
                [("system", LLM_SYSTEM_PROMPT), ("user", prompt)]
            )
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            meta = getattr(resp, "usage_metadata", None) or {}
            usage["input_tokens"] = usage.get("input_tokens", 0) + meta.get("input_tokens", 0)
            usage["output_tokens"] = usage.get("output_tokens", 0) + meta.get("output_tokens", 0)
            engine = "llm"
        else:
            text = compose_narrative(
                state["investigation_id"], state["alert"],
                state["evidence"], state["retrieved_chunks"],
            )
            engine = "deterministic"

        return {
            "narrative": text,
            "narrative_engine": engine,
            "narrative_attempts": attempts + 1,
            "llm_usage": usage,
            "audit_log": [
                _entry(
                    "narrative",
                    f"Draft #{attempts + 1} generated by the {engine} engine"
                    + (" (revising after critic feedback)" if feedback else "")
                    + ".",
                    engine=engine,
                    attempt=attempts + 1,
                )
            ],
        }

    # ---------------------------------------------------------------- critic
    def critic(self, state: InvestigationState) -> dict:
        report = run_critic(
            state["narrative"], state["alert"],
            state["evidence"], state["retrieved_chunks"],
        )
        summary = (
            f"Draft PASSED all grounding checks "
            f"(citation coverage {report['citation_coverage']:.0%}, "
            f"{report['n_citations']} citations)."
            if report["passed"]
            else f"Draft REJECTED: {report['feedback']}"
        )
        return {
            "critic_passed": report["passed"],
            "critic_report": report,
            "critic_feedback": report["feedback"],
            "status": "pending_review" if report["passed"] else "investigating",
            "audit_log": [_entry("critic", summary, report=report)],
        }

    # ----------------------------------------------------------- human gate
    def human_review(self, state: InvestigationState) -> dict:
        decision = state.get("human_decision", {})
        action = decision.get("action", "")
        status = {
            "file_sar": "sar_filed",
            "dismiss": "closed",
        }.get(action, "pending_review")
        summary = (
            f"Human analyst decision recorded: {action or 'none'}"
            + (f" — note: {decision.get('note')}" if decision.get("note") else "")
        )
        return {
            "status": status,
            "audit_log": [_entry("human_review", summary, decision=decision)],
        }
