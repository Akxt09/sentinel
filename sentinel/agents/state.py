"""Shared LangGraph state for an investigation."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class InvestigationState(TypedDict, total=False):
    investigation_id: str
    alert: dict

    plan: list[str]
    evidence: dict
    retrieved_chunks: list[dict]

    narrative: str
    narrative_engine: str  # "llm" | "deterministic"
    narrative_attempts: int
    critic_passed: bool
    critic_report: dict
    critic_feedback: str

    human_decision: dict
    status: str  # investigating -> pending_review -> sar_filed | closed
    llm_usage: dict

    # Append-only audit trail; every node contributes entries.
    audit_log: Annotated[list[dict], operator.add]
