# Demo Video Script (2–3 minutes) & LinkedIn Launch Kit

## Video script

**[0:00–0:20] The problem.**
"Banks' transaction-monitoring systems generate alerts with false-positive
rates that industry studies put as high as 95%. Every alert costs a human
investigator hours of evidence gathering and report writing. This is
Sentinel — an agentic copilot that automates the investigation, not the
decision."

**[0:20–0:50] The alert queue.**
Show the dashboard. "A two-stage detector — Isolation Forest on behavioral
features, plus graph analytics over the account network — scores 18,000
synthetic transactions. The graph layer alone adds 29 points of recall,
because mule rings and layering chains are invisible one transaction at a
time. Every alert arrives explained: z-scores, velocity, threshold
proximity." Hover over reasons and the typology chip.

**[0:50–1:40] The agent investigates.**
Open a structuring alert, click **Run agent investigation**. "A LangGraph
state machine takes over: a planner decomposes the alert; evidence tools
aggregate the sub-threshold cluster; a RAG step retrieves FATF and FinCEN
policy excerpts; a narrative engine drafts the SAR; and a critic verifies
it — every paragraph must cite a retrieved source, and every number must
trace back to evidence. If verification fails, the agent revises itself."
Scroll the audit trail while talking.

**[1:40–2:15] The narrative + human gate.**
Show the SAR draft, click a citation to flash the source. "Citation-
grounded, numerically verified, regulator-style narrative — in seconds.
But Sentinel cannot close the case: the graph is compiled with an
interrupt before the decision node. A human analyst reviews, decides, and
that decision joins the same audit log." Click **File SAR**.

**[2:15–2:45] Metrics.**
Open the Metrics tab. "Everything is measured: detection lift from the
graph layer, retrieval quality, 100% critic pass rate with zero
unsupported claims across 60 investigations. All on synthetic data, fully
reproducible with one script. Repo and live demo in the description."

## LinkedIn post drafts (build-in-public cadence)

**Post 1 — launch.**
> Banks drown in transaction-monitoring alerts — industry studies report
> false-positive rates up to 95%. I spent the last weeks building the
> missing piece: the investigation layer.
>
> Sentinel is an agentic AML investigation copilot:
> • Two-stage detection: Isolation Forest + transaction-graph analytics (+29pp recall from the graph layer — mule rings are invisible one transaction at a time)
> • A LangGraph agent that plans, calls evidence tools, retrieves FATF/FinCEN policy via RAG, and drafts a SAR narrative
> • A deterministic critic gate: every paragraph cited, every number verified against evidence — 0 unsupported claims across 60 investigations
> • Human-in-the-loop enforced by a graph interrupt: the agent literally cannot close a case
>
> Live demo + code: [links]. Synthetic data only, fully reproducible.

**Post 2 — the fusion bug (what-broke post).**
> My graph layer made detection *worse* before it made it better.
>
> I fused tabular and graph scores with a 50/50 average — recall dropped
> 14 points. An innocent-but-busy counterparty's mediocre graph score was
> vetoing strong tabular signals.
>
> Fix: noisy-OR fusion — risk = 1−(1−tabular)(1−w·graph). Either stage
> can raise risk; neither can mask the other. Recall at the same
> threshold: 0.565 → 0.859.
>
> Lesson: how you combine detectors matters as much as the detectors.

**Post 3 — the critic gate.**
> My agent's SAR narratives must survive a critic that cannot be
> sweet-talked: every citation must exist in the retrieved sources, and
> every number must be traceable to evidence — or the draft bounces back
> with the violations listed.
>
> The trust boundary in an LLM system should be the verifier, not the
> generator. 100% pass rate, 0 unsupported numeric claims across the full
> eval suite. Here's the trace of a self-correction loop: [screenshot]
