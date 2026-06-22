# Sentinel — Architecture & Design Decisions

This document records *why* the system is built the way it is, including
the trade-offs and the alternatives that were rejected. Reviewers should
be able to disagree with a decision and find the reasoning here.

## System overview

Three layers, mirroring how a real financial-crime function works:

```
detection  →  alert queue  →  agentic investigation  →  human disposition
(ML/graph)    (explainable)    (LangGraph state machine)   (interrupt + audit)
```

Each layer has a different correctness regime:

| Layer | Failure mode that matters | Control |
|---|---|---|
| Detection | missed crime (recall) at fixed analyst capacity | graph layer + noisy-OR fusion, recall@budget metric |
| Investigation | wrong/unsupported statements | deterministic critic gate + retry loop |
| Disposition | machine deciding alone | LangGraph interrupt before the decision node |

---

## Layer 1 — Detection

### Two stages, two crime geometries

- **Tabular stage (Isolation Forest)** sees *point anomalies*: a transfer
  that is large for this sender, at an odd hour, at high velocity, or
  suspiciously close to the reporting threshold. All features are
  deliberately interpretable (`amount_z`, `velocity_24h`,
  `under_threshold_24h`, `dormancy_break`…) because each one later becomes
  a human-readable reason with a z-score in the alert and the SAR
  narrative. We rejected gradient-boosted classifiers here: the synthetic
  labels would make supervised learning trivially easy and dishonest;
  unsupervised anomaly detection is the realistic regime (real AML labels
  are scarce and lag by months).

- **Graph stage** sees *relational structures*: fan-in (distinct senders),
  pass-through ratio (out-value ≈ in-value is the mule signature),
  directed cycles of high-value edges (round-tripping), burst
  concentration (dormancy breaks), and value-weighted PageRank. A GNN
  (e.g. GAT) was considered — published benchmarks show GATs beating
  XGBoost on financial-crime recall — but engineered graph features were
  chosen for v1 because: (a) they are individually explainable, which the
  narrative layer requires; (b) they need no GPU and keep the free-tier
  deploy honest; (c) the interface (`account_risk` per node) is identical,
  so a GNN can replace this stage without touching anything downstream.

### Fusion: noisy-OR, not averaging

The first implementation used a weighted average
(`0.5·tabular + 0.5·graph`) and it *reduced* recall by 14 points vs.
tabular alone — a busy-but-innocent counterparty's mediocre graph score
was dragging down strong tabular signals. The fix:

```
risk = 1 − (1 − tabular) · (1 − 0.6 · graph)
```

Noisy-OR treats the stages as independent evidence sources: either can
raise risk, neither can veto the other. Ablation on the benchmark seed:

| Fusion | AUC | Recall @ 0.75 |
|---|---|---|
| tabular only | 0.9945 | 0.565 |
| 50/50 average | 0.9905* | 0.424* |
| noisy-OR (w=0.6) | **0.9968** | **0.859** |

*at the equivalent operating point. The damping weight `w=0.6` keeps the
graph stage (AUC 0.81 alone — it's a *narrow* detector, precise only for
relational typologies) from flooding the queue.

### Metrics that match operations

Banks do not operate at "a threshold"; they operate at *analyst
capacity*. So alongside threshold P/R/F1 we report **recall@budget** and
**precision@budget** with the budget set to 1% of transaction volume
(182 alerts) — the graph layer's +7.6 pp recall at fixed budget is the
number that translates to "more crime caught per analyst-hour."

### Alert construction

Flagged transactions are deduplicated per (sender, typology-hypothesis):
the highest-risk transaction represents the pattern, keeping the queue
readable (60 alerts) instead of flooding it with every leg of a
structuring run. The typology hypothesis is a rule cascade ordered by
signal specificity (threshold-clustering → cycle membership → fan-in
funnel → high-value pass-through → dormancy break). It is intentionally
a *hypothesis*, not a verdict — measured at 73% accuracy and surfaced as
such to the agent, which gathers evidence accordingly but falls back to
generic baseline tools when the pattern doesn't confirm.

---

## Layer 2 — Agentic investigation (LangGraph)

### Graph topology

```
planner → evidence → policy_rag → narrative → critic ─┬→ [interrupt] → human_review → END
                                      ▲               │
                                      └─── retry ─────┘
```

A linear-with-retry-loop graph was chosen over a free-form ReAct agent
deliberately. An AML investigation has a *defensible procedure* (profile
→ aggregate → network → typology-match → document); regulators audit the
procedure, not just the output. Encoding the procedure as a state machine
makes every run follow it and makes the audit log structurally complete.
Autonomy lives where it adds value: hypothesis-conditional tool
selection, retrieval-query construction, and the self-correction loop.

### State & audit log

`InvestigationState` is a TypedDict with an append-only `audit_log`
channel (`operator.add` reducer): every node contributes timestamped
entries containing its full inputs/outputs (tool results, retrieval keys,
critic reports, the human decision). One investigation = one LangGraph
thread = one resumable checkpoint stream = one JSON case file on disk.

### Human-in-the-loop as a structural property

The graph is compiled with `interrupt_before=["human_review"]`. The agent
cannot reach a terminal state on its own; `pending_review` is enforced by
the runtime, not by API discipline. The decision endpoint updates the
paused thread's state with the analyst's action and resumes the graph so
the decision itself is recorded *inside* the same audit trail. If the
process restarted and the in-memory checkpoint is gone, the service
applies the decision to the persisted case file with the same audit
entry — the contract survives, only the resume mechanism degrades.
(Swapping `MemorySaver` for the Postgres checkpointer makes resume
durable too; the interface is identical.)

### Narrative engines: LLM-optional, critic-gated

Two engines produce the SAR draft:

- **Deterministic engine** (default): templates that interpolate *only*
  numbers from the evidence pack and citations from the retrieved chunks.
  Grounded by construction. This is what the public demo runs — it can
  serve unlimited investigations at zero cost and can never hallucinate.
- **LLM engine** (set `SENTINEL_LLM_API_KEY`): drafts under strict
  grounding instructions, with critic feedback injected on retry. After
  `max_critic_retries` failed LLM attempts, the node falls back to the
  deterministic engine — the pipeline cannot dead-end.

This inversion (LLM optional, verifier mandatory) is the central
reliability decision: **the trust boundary is the critic, not the
generator.**

### The critic gate

Deterministic checks, impossible to sweet-talk:

1. **Structure** — all five SAR sections present (FinCEN's who/what/when/
   where/why narrative standard).
2. **Citation validity & coverage** — every substantive paragraph carries
   ≥1 citation; every key must exist in the *retrieved* set (not merely
   in the corpus — the narrative may only lean on sources the RAG step
   actually surfaced).
3. **Numeric faithfulness** — every number in the narrative must match a
   value in the evidence pack/alert (with rounding tolerance) or a
   whitelist of regulatory constants ($10,000 CTR threshold, 30/60-day
   filing windows, statute references). Unsupported numbers are returned
   verbatim as retry feedback.

An LLM-as-judge rubric (faithfulness/completeness/tone) exists in the
eval suite as a *complement*, never as the gate: judges drift, rules
don't.

---

## Layer 3 — RAG & grounding

### Corpus

Nine markdown documents summarizing public AML guidance (FATF typologies
and risk-based approach, FinCEN SAR-narrative standards and thresholds,
Wolfsberg monitoring principles, investigation-process standards),
section-chunked, each chunk carrying a stable citation key
(`AML-TYP-MULE §2`). Summaries are used instead of raw regulatory PDFs to
keep the repo self-contained and the chunks clean; the ingestion path is
ordinary markdown, so dropping real FATF/FinCEN documents in is a
file-copy.

### Retriever: TF-IDF now, dense later — on purpose

The index is TF-IDF + cosine over ~27 chunks. For a corpus this size,
dense embeddings add a model download (hundreds of MB), cold-start
latency, and a hosting dependency for **zero measurable retrieval gain**
(hit@3 = 1.00 on the golden set). The `PolicyRetriever` interface is four
methods; swapping in `sentence-transformers` + FAISS or pgvector when the
corpus grows to thousands of chunks touches one file. Honest engineering
is sizing the index to the corpus, not the résumé.

---

## Cross-cutting decisions

### Synthetic data, honestly framed

Real AML data is never public. Like IBM's AMLSim, Sentinel ships a seeded
simulator: stable per-account habits (amount distributions, active hours,
favourite counterparties) for ~18k benign transactions, with four
injected typologies (~1% of volume, mirroring real imbalance). Ground
truth is used *only* for evaluation and is visibly labeled as such in the
UI; the agent never reads it. Generator and detector are co-designed, so
absolute metrics flatter — the honest claims are the *relative* ones
(graph lift, fusion ablation) and the grounding guarantees.

### Determinism as a feature

Seeded data generation, deterministic detection, deterministic default
narrative engine, deterministic critic: `scripts/bootstrap.py` reproduces
every number in the README bit-for-bit. Evaluation claims you cannot
reproduce are marketing.

### Single deployable service

FastAPI serves both the JSON API and the static dashboard (vanilla JS,
no build step). One container, no database server, no node toolchain,
~1-minute cold bootstrap on first boot. Free-tier deployable — a live
demo a stranger can click matters more than a microservice diagram.

### Observability

LangSmith tracing activates via standard `LANGCHAIN_*` env vars (zero
code). Token usage is accumulated in investigation state for the LLM
path. The audit log doubles as application-level tracing for the
deterministic path.

## Known limitations & next steps

- **GNN stage**: replace engineered graph features with a GAT and publish
  the recall comparison; the `account_risk` interface is ready.
- **Durable checkpoints**: Postgres checkpointer for cross-restart resume
  of paused investigations (and multi-replica deployment).
- **MCP server**: expose the evidence tools (account summary, chain
  trace, fan-in analysis) over Model Context Protocol so external agent
  clients can drive investigations.
- **Typology classifier**: the rule cascade (73% accuracy) could become a
  small supervised model once enough adjudicated investigations exist —
  exactly how it works in production AML programs.
- **Streaming UX**: stream agent steps over SSE/WebSocket instead of
  rendering the trace after completion.
