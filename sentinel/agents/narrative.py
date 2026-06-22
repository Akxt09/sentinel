"""SAR narrative generation.

Two engines, one contract:

* **LLM engine** (optional): drafts the narrative from the evidence pack
  and retrieved policy chunks, under strict grounding instructions.
* **Deterministic engine** (always available): composes the narrative
  from templates that only ever interpolate numbers present in the
  evidence pack and citations present in the retrieved chunks — so it is
  grounded *by construction*.

Both outputs pass through the same critic gate (`sentinel.agents.critic`)
before a human sees them.
"""

from __future__ import annotations

TYPOLOGY_DISPLAY = {
    "structuring": "Structuring / threshold evasion",
    "mule_fan_in": "Money mule / funnel account",
    "layering_chain": "Layering / rapid movement of funds",
    "dormant_burst": "Dormant account reactivation",
    "unknown_anomaly": "Unclassified behavioral anomaly",
}

# Preferred citation sources per section, by doc_id.
_PREFS = {
    "subject": ["FATF-RBA", "WOLF-MON-PRIN"],
    "alert": ["WOLF-MON-PRIN", "INV-PROC"],
    "activity": {
        "structuring": ["AML-TYP-STRUCT", "REG-THRESH"],
        "mule_fan_in": ["AML-TYP-MULE"],
        "layering_chain": ["AML-TYP-LAYER"],
        "dormant_burst": ["AML-TYP-DORM"],
        "unknown_anomaly": ["WOLF-MON-PRIN", "FATF-RBA"],
    },
    "basis": ["REG-THRESH", "AML-TYP-STRUCT", "AML-TYP-MULE", "AML-TYP-LAYER",
              "AML-TYP-DORM", "FATF-RBA"],
    "disposition": ["INV-PROC", "SAR-NARR-GUIDE"],
}


def _cite(chunks: list[dict], preferred_docs: list[str], used: set[str]) -> str:
    """Pick a citation key, preferring given doc_ids, then anything retrieved."""
    for doc in preferred_docs:
        for c in chunks:
            if c["doc_id"] == doc:
                used.add(c["citation_key"])
                return f"[{c['citation_key']}]"
    if chunks:
        used.add(chunks[0]["citation_key"])
        return f"[{chunks[0]['citation_key']}]"
    return ""


def _money(x: float) -> str:
    return f"${x:,.2f}"


def compose_narrative(
    investigation_id: str,
    alert: dict,
    evidence: dict,
    chunks: list[dict],
) -> str:
    """Deterministic, grounded-by-construction SAR narrative."""
    used: set[str] = set()
    typ = alert["typology_hypothesis"]
    display = TYPOLOGY_DISPLAY.get(typ, typ)
    sender_sum = evidence.get("sender_summary", {})
    receiver_sum = evidence.get("receiver_summary", {})

    p: list[str] = []
    p.append(
        f"SUSPICIOUS ACTIVITY REPORT — DRAFT NARRATIVE\n"
        f"Investigation {investigation_id} | Alert {alert['alert_id']} | "
        f"Working typology: {display}"
    )

    # 1 — WHO ---------------------------------------------------------------
    c = _cite(chunks, _PREFS["subject"], used)
    p.append(
        "1. SUBJECT AND ACCOUNT INFORMATION. "
        f"The subject account {alert['sender']} is a "
        f"{sender_sum.get('kind', 'customer')} account domiciled in "
        f"{sender_sum.get('country', 'an unspecified jurisdiction')}"
        + (
            ", a jurisdiction carrying an elevated geographic risk weighting"
            if sender_sum.get("high_risk_country")
            else ""
        )
        + f". Over the observation window the account originated "
        f"{sender_sum.get('outbound_txns', 0)} outbound transfers totaling "
        f"{_money(sender_sum.get('total_out', 0.0))} to "
        f"{sender_sum.get('distinct_receivers', 0)} distinct counterparties. "
        f"The counterparty account {alert['receiver']} received "
        f"{receiver_sum.get('inbound_txns', 0)} transfers totaling "
        f"{_money(receiver_sum.get('total_in', 0.0))} from "
        f"{receiver_sum.get('distinct_senders', 0)} distinct senders during the "
        f"same period. Ongoing monitoring against the customer's expected "
        f"profile is the control that surfaced this activity {c}."
    )

    # 2 — Alert origin ---------------------------------------------------------
    c = _cite(chunks, _PREFS["alert"], used)
    reasons = " ".join(alert["reasons"][:3])
    p.append(
        "2. ALERT ORIGIN. "
        f"On simulation day {alert['day']}, transaction {alert['txn_id']} of "
        f"{_money(alert['amount'])} from {alert['sender']} to {alert['receiver']} "
        f"was flagged by Sentinel's two-stage detector with a combined risk "
        f"score of {alert['risk_score']:.2f} "
        f"(tabular anomaly {alert['tabular_score']:.2f}, graph/network "
        f"{alert['graph_score']:.2f}). Model-generated alert factors: {reasons} "
        f"The specific behavioral deviations driving the model decision are "
        f"documented here to satisfy explainability expectations for "
        f"model-based monitoring {c}."
    )

    # 3 — WHAT/WHEN/HOW (typology-specific) ----------------------------------
    p.append(_activity_paragraph(typ, alert, evidence, chunks, used))

    # 4 — WHY -----------------------------------------------------------------
    c = _cite(chunks, _PREFS["basis"], used)
    p.append(
        "4. BASIS FOR SUSPICION. "
        "The observed pattern is materially inconsistent with the subject's "
        "expected activity"
        + (
            f": the alerted amount deviates from the sender's historical mean "
            f"by a standardized score of "
            f"{_z(alert):+.1f}"
            if abs(_z(alert)) >= 2
            else ""
        )
        + f", and it matches the documented red-flag profile for "
        f"{display.lower()} {c}. The institution is not required to establish "
        f"that a predicate offense occurred; reasonable suspicion grounded in "
        f"the documented deviations is the applicable standard."
    )

    # 5 — Disposition -------------------------------------------------------
    c = _cite(chunks, _PREFS["disposition"], used)
    rec = (
        "escalation for SAR filing"
        if alert["risk_score"] >= 0.75
        else "escalation for enhanced review"
    )
    p.append(
        "5. INVESTIGATIVE STEPS AND RECOMMENDATION. "
        "The automated investigation reviewed the originating model decision, "
        "assembled both account profiles, aggregated related transactions over "
        "the lookback window, analyzed the counterparty network, and matched "
        "findings against documented typologies. All evidence and reasoning "
        f"steps are preserved in the case audit log. Recommendation: {rec}. "
        f"This draft is advisory only — final disposition requires review and "
        f"sign-off by a human analyst, whose decision and rationale become part "
        f"of the auditable case record {c}."
    )

    return "\n\n".join(p)


def _z(alert: dict) -> float:
    for fc in alert.get("feature_contributions", []):
        if fc["feature"] == "amount_z":
            return float(fc["value"])
    return 0.0


def _activity_paragraph(
    typ: str, alert: dict, evidence: dict, chunks: list[dict], used: set[str]
) -> str:
    c = _cite(chunks, _PREFS["activity"].get(typ, ["WOLF-MON-PRIN"]), used)
    head = "3. DESCRIPTION OF ACTIVITY. "

    if typ == "structuring" and "under_threshold_cluster" in evidence:
        e = evidence["under_threshold_cluster"]
        return head + (
            f"Between simulation day {e['day_start']} and day {e['day_end']}, the "
            f"subject conducted {e['count']} transfers individually between "
            f"$8,500.00 and $10,000.00 — each beneath the $10,000.00 currency "
            f"transaction reporting line — aggregating to "
            f"{_money(e['aggregate_amount'])} across "
            f"{e['distinct_beneficiaries']} beneficiary account(s). Had these "
            f"transfers been combined, the aggregate would have exceeded the "
            f"reporting threshold; the repeated sub-threshold sizing over a "
            f"short period is the canonical structuring pattern {c}."
        )

    if typ == "mule_fan_in" and "fan_in_analysis" in evidence:
        e = evidence["fan_in_analysis"]
        dwell = (
            f"with a median dwell time of approximately "
            f"{e['median_dwell_hours']} hours between receipt and onward transfer, "
            if e.get("median_dwell_hours") is not None
            else ""
        )
        return head + (
            f"Account {e['account_id']} received {e['inbound_txns']} credits from "
            f"{e['distinct_senders']} distinct, apparently unrelated senders, "
            f"totaling {_money(e['total_in'])}. During the same window it "
            f"originated {e['outbound_txns']} outbound transfers totaling "
            f"{_money(e['total_out'])} — a forward ratio of "
            f"{e['forward_ratio']:.2f} — {dwell}leaving a near-zero retained "
            f"balance. High fan-in followed by rapid, near-complete forwarding "
            f"is the documented funnel-account signature of money mule "
            f"activity {c}."
        )

    if typ == "layering_chain" and "chain_trace" in evidence:
        e = evidence["chain_trace"]
        path = " -> ".join(e["accounts_in_chain"])
        cycle = (
            "The chain ultimately returns funds to the originating account, "
            "completing a round-trip. "
            if e["closes_cycle"]
            else ""
        )
        return head + (
            f"Funds were traced across {e['hops']} sequential transfers through "
            f"the path {path}, beginning at {_money(e['value_start'])} and ending "
            f"at {_money(e['value_end'])} (a retained-value ratio of "
            f"{e['value_retained_ratio']:.2f}) within "
            f"{e['elapsed_hours']} hours. {cycle}Rapid sequential movement "
            f"through accounts with no apparent business relationship, with "
            f"value shrinking at each hop, matches the documented layering "
            f"typology {c}."
        )

    if typ == "dormant_burst" and "activity_timeline" in evidence:
        e = evidence["activity_timeline"]
        return head + (
            f"The subject account showed no outbound activity for the first "
            f"{e['inactive_days_before_first']} days of the "
            f"{e['observation_days']}-day observation window, then produced "
            f"{e['outbound_txns']} outbound transfers — up to "
            f"{e['max_txns_in_48h']} within a single 48-hour span — totaling "
            f"{_money(e['total_amount'])} to {e['distinct_receivers']} distinct "
            f"counterparties. A prolonged dormancy followed by a sudden "
            f"high-velocity burst to new payees is a documented indicator of "
            f"account takeover or activation of a pre-positioned account {c}."
        )

    # Generic fallback for unknown anomalies.
    s = evidence.get("sender_summary", {})
    return head + (
        f"The alerted transfer of {_money(alert['amount'])} departs from the "
        f"subject's established baseline of {s.get('outbound_txns', 0)} "
        f"transactions averaging {_money(s.get('mean_out_amount', 0.0))}. The "
        f"activity presents an unusual pattern with no apparent economic "
        f"purpose relative to the customer's profile, which is itself a "
        f"recognized basis for enhanced review {c}."
    )


# --------------------------------------------------------------------- LLM
LLM_SYSTEM_PROMPT = """You are a senior financial-crime investigator drafting \
a Suspicious Activity Report (SAR) narrative for bank compliance review.

STRICT GROUNDING RULES — violations cause automatic rejection:
1. Use ONLY facts and numbers present in the EVIDENCE JSON or ALERT JSON. \
Never invent amounts, counts, dates, names, or percentages.
2. Every paragraph MUST end with at least one citation in square brackets, \
chosen ONLY from the provided POLICY EXCERPTS, e.g. [AML-TYP-MULE §2].
3. Structure the narrative as five numbered sections: \
1. SUBJECT AND ACCOUNT INFORMATION; 2. ALERT ORIGIN; 3. DESCRIPTION OF \
ACTIVITY; 4. BASIS FOR SUSPICION; 5. INVESTIGATIVE STEPS AND RECOMMENDATION.
4. Frame suspicion as institutional belief, not established fact. State \
explicitly that final disposition requires human analyst sign-off.
5. Write in precise, regulator-ready prose. No markdown, no bullet lists.
"""


def build_llm_prompt(
    investigation_id: str,
    alert: dict,
    evidence: dict,
    chunks: list[dict],
    feedback: str = "",
) -> str:
    import json

    safe_alert = {k: v for k, v in alert.items() if not k.startswith("_")}
    excerpts = "\n\n".join(
        f"[{c['citation_key']}] {c['doc_title']} — {c['section_title']}:\n{c['text']}"
        for c in chunks
    )
    prompt = (
        f"Investigation ID: {investigation_id}\n\n"
        f"ALERT JSON:\n{json.dumps(safe_alert, indent=2)}\n\n"
        f"EVIDENCE JSON:\n{json.dumps(evidence, indent=2)}\n\n"
        f"POLICY EXCERPTS:\n{excerpts}\n\n"
        "Draft the SAR narrative now, following every grounding rule."
    )
    if feedback:
        prompt += (
            "\n\nYOUR PREVIOUS DRAFT WAS REJECTED BY THE CRITIC FOR THESE "
            f"REASONS — fix all of them:\n{feedback}"
        )
    return prompt
