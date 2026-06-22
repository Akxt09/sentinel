"""Deterministic critic gate for SAR narratives.

Before any narrative reaches a human reviewer it must pass three
machine-checkable grounding tests:

1. **Structure** — all five required SAR sections are present.
2. **Citation coverage & validity** — every substantive paragraph cites
   at least one policy excerpt, and every citation key actually exists
   in the retrieved chunk set (no invented sources).
3. **Numeric faithfulness** — every number in the narrative (amounts,
   counts, ratios, scores) must be traceable to the evidence pack, the
   alert, or a whitelist of regulatory constants (e.g. the $10,000
   threshold). Unsupported numbers are listed verbatim in the feedback
   sent back to the generator for the self-correction retry loop.

These checks are intentionally rule-based rather than LLM-based: the
gate must be cheap, deterministic, and impossible to sweet-talk.
"""

from __future__ import annotations

import re

CITATION_RE = re.compile(r"\[([A-Z0-9-]+ §\d+)\]")
NUMBER_RE = re.compile(r"[+-]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\$?\d+(?:\.\d+)?")

REQUIRED_SECTIONS = [
    "1. SUBJECT AND ACCOUNT INFORMATION",
    "2. ALERT ORIGIN",
    "3. DESCRIPTION OF ACTIVITY",
    "4. BASIS FOR SUSPICION",
    "5. INVESTIGATIVE STEPS",
]

# Regulatory / structural constants that may appear without evidence
# support: section numbers, the CTR threshold, lookback-window hours,
# filing deadlines, statute references (31 U.S.C. 5324, SR 11-7).
NUMERIC_WHITELIST = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    8500.0, 9999.0, 10000.0,
    24.0, 48.0, 72.0, 96.0,
    30.0, 60.0, 100.0,
    31.0, 5324.0, 11.0, 7.0,
}


def _collect_numbers(obj, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(round(float(obj), 4))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)
    elif isinstance(obj, str):
        # Account IDs like ACC00042 embed digits; senders/receivers in
        # evidence may legitimately be named in the narrative.
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.add(round(float(m), 4))


def _is_supported(n: float, allowed: set[float]) -> bool:
    if n in allowed or n in NUMERIC_WHITELIST:
        return True
    tol = max(0.011, 0.005 * abs(n))
    return any(abs(n - a) <= tol for a in allowed)


def run_critic(
    narrative: str,
    alert: dict,
    evidence: dict,
    retrieved_chunks: list[dict],
) -> dict:
    issues: list[str] = []

    # ---- 1. Structure -------------------------------------------------------
    missing_sections = [s for s in REQUIRED_SECTIONS if s not in narrative]
    if missing_sections:
        issues.append(f"Missing required sections: {missing_sections}")

    # ---- 2. Citations ---------------------------------------------------------
    valid_keys = {c["citation_key"] for c in retrieved_chunks}
    cited = CITATION_RE.findall(narrative)
    invalid_citations = sorted({c for c in cited if c not in valid_keys})
    if invalid_citations:
        issues.append(
            f"Citations not present in retrieved sources: {invalid_citations}"
        )

    paragraphs = [p.strip() for p in narrative.split("\n\n") if p.strip()]
    substantive = [
        p for p in paragraphs if re.match(r"^\d\.", p)  # the numbered sections
    ]
    uncited = [p[:60] + "..." for p in substantive if not CITATION_RE.search(p)]
    if uncited:
        issues.append(f"Paragraphs without any citation: {uncited}")

    # ---- 3. Numeric faithfulness ---------------------------------------------
    allowed: set[float] = set()
    _collect_numbers({k: v for k, v in alert.items() if not k.startswith("_")}, allowed)
    _collect_numbers(evidence, allowed)

    body = CITATION_RE.sub("", narrative)  # don't parse §-numbers as data
    unsupported: list[str] = []
    for raw in NUMBER_RE.findall(body):
        val = float(raw.replace("$", "").replace(",", "").replace("+", ""))
        if not _is_supported(round(val, 4), allowed):
            unsupported.append(raw)
    unsupported = sorted(set(unsupported))
    if unsupported:
        issues.append(
            f"Numbers not supported by evidence (remove or replace with exact "
            f"evidence values): {unsupported}"
        )

    n_cited_paragraphs = len(substantive) - len(uncited)
    coverage = n_cited_paragraphs / len(substantive) if substantive else 0.0

    return {
        "passed": not issues,
        "citation_coverage": round(coverage, 4),
        "n_citations": len(cited),
        "n_unique_sources_cited": len(set(cited)),
        "invalid_citations": invalid_citations,
        "unsupported_numbers": unsupported,
        "missing_sections": missing_sections,
        "issues": issues,
        "feedback": " | ".join(issues),
    }
