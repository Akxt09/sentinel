# Sentinel — Agentic Financial-Crime Investigation Copilot

**When a transaction is flagged for money laundering, a human investigator spends hours assembling evidence and writing a Suspicious Activity Report. Sentinel's multi-agent system does it in seconds — with every claim cited, every number verified, and a human making the final call.**

[![CI](https://github.com/Akxt09/sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Akxt09/sentinel/actions)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/agents-LangGraph-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

<!-- ============================================================
  DEMO BLOCK — fill these in after deploying & recording (see docs/DEMO_SCRIPT.md):
   1. Deploy to Render or HF Spaces, then replace the URL on the "Live demo" line below.
   2. Record a ~90-second screen capture of the flow, save it as docs/demo.gif,
      then DELETE the surrounding comment markers so the image + link render.

**▶ [Live demo](https://REPLACE-WITH-YOUR-DEPLOY-URL)**  ·  source below

![Sentinel — an agent investigating an AML alert end to end](docs/demo.gif)
============================================================ -->

```mermaid
flowchart LR
    subgraph L1["Layer 1 — Detection"]
        T[Synthetic AML<br/>transaction stream] --> IF[Isolation Forest<br/>behavioral features]
        T --> G[Graph analytics<br/>fan-in · pass-through · cycles]
        IF --> F[Noisy-OR fusion<br/>risk score]
        G --> F
        F --> Q[Alert queue<br/>+ z-score explanations]
    end

    subgraph L2["Layer 2 — Agentic investigation (LangGraph)"]
        Q --> P[Planner] --> E[Evidence<br/>tools] --> R[Policy-RAG<br/>FATF · FinCEN · Wolfsberg] --> N[Narrative<br/>generator]
        N --> C{Critic gate}
        C -- "unsupported claim /<br/>missing citation" --> N
    end

    subgraph L3["Layer 3 — Auditable decision"]
        C -- pass --> H[⏸ Human-in-the-loop<br/>interrupt]
        H --> S[SAR filed / dismissed<br/>+ immutable audit log]
    end
```

## The problem

Rule-based transaction monitoring drowns AML teams in false positives — industry analyses report that the overwhelming majority of alerts close with no finding. Each alert still costs an investigator hours: gathering account context, matching typologies, reviewing policy, drafting a defensible SAR narrative. Meanwhile, relational crime — mule rings, layering chains, round-tripping — is invisible to single-transaction models entirely.

Sentinel attacks both ends: a **two-stage detector** (behavioral anomalies + transaction-graph analytics) that surfaces more true crime per analyst-hour, and an **agentic investigation pipeline** that turns each alert into a regulator-ready, citation-grounded draft narrative — while keeping the human firmly in charge of the disposition.

## Results (deterministic seed, synthetic benchmark)

| Metric | Tabular only | + Graph layer | Lift |
|---|---|---|---|
| ROC-AUC | 0.995 | **0.997** | +0.002 |
| Recall @ alert threshold | 0.565 | **0.859** | **+29.3 pp** |
| Recall @ fixed analyst budget (1% of txns) | 0.669 | **0.745** | +7.6 pp |
| Precision @ budget | 0.676 | **0.753** | +7.7 pp |

| Investigation quality (60 alerts, full agent runs) | Value |
|---|---|
| Critic pass rate (structure + citations + numeric faithfulness) | **100%** |
| Citation coverage (paragraphs with ≥1 valid policy citation) | **100%** |
| Unsupported numeric claims across all narratives | **0** |
| Alert-queue precision | 0.85 |
| Typology hypothesis accuracy (on true positives) | 0.73 |
| Retrieval hit@3 (golden query set) | 1.00 |

Dataset: 18,208 synthetic transactions / 420 accounts / 184 labeled laundering transactions (~1% — realistic class imbalance) with four injected typologies: structuring, mule fan-in, layering chains, dormant-account bursts. Reproduce every number with `python scripts/bootstrap.py`.

## Why this architecture

1. **Graph layer because crime is relational.** A mule account looks normal one transaction at a time; it only looks like a funnel when you compute fan-in, pass-through ratio, and dwell time over the account graph. The +29 pp recall lift above is entirely typologies the tabular model cannot see.
2. **Noisy-OR fusion, not averaging.** `risk = 1 − (1 − tabular)(1 − w·graph)` — either stage can raise risk, neither can mask the other. Averaging actually *destroyed* recall in our ablation (−14 pp); the fusion choice is documented in [ARCHITECTURE.md](ARCHITECTURE.md).
3. **A critic gate, not vibes.** Every narrative must pass deterministic checks before a human sees it: all five SAR sections present, every paragraph cites a retrieved policy excerpt, every citation key exists, and **every number is traceable to the evidence pack** (unsupported numbers trigger the self-correction retry loop). Explainability is a hard constraint — the SR 11-7 model-risk posture — not a nice-to-have.
4. **Human-in-the-loop as a graph interrupt.** The LangGraph state machine is compiled with an interrupt *before* the disposition node. The agent literally cannot file or close a case; it pauses, a human decides, the graph resumes and records the decision in the audit log.
5. **LLM-optional by design.** With no API key, a deterministic template engine composes the narrative from evidence — grounded by construction, so the public demo never breaks and never hallucinates. Set `SENTINEL_LLM_API_KEY` and the same pipeline uses an LLM (any OpenAI-compatible endpoint), still gated by the same critic.

## Quickstart

```bash
git clone https://github.com/Akxt09/sentinel.git
cd sentinel
pip install -r requirements.txt

# Build artifacts (data → detector → alerts → evals), ~1 minute
python scripts/bootstrap.py

# Serve the API + investigator dashboard
uvicorn sentinel.api.main:app --port 8000
# open http://localhost:8000
```

Then: open an alert → **Run agent investigation** → watch the planner/evidence/RAG/critic trace → read the cited SAR narrative → file or dismiss as the human analyst.

Optional LLM mode: `cp .env.example .env`, set `SENTINEL_LLM_API_KEY` (OpenAI, Groq, OpenRouter — any OpenAI-compatible base URL). Optional LangSmith tracing: set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY`.

## Repository layout

```
sentinel/
├── data/          # AMLSim-style synthetic transaction simulator (4 typologies)
├── detection/     # features, Isolation Forest, graph analytics, fusion, alerts
├── rag/           # policy corpus (FATF/FinCEN/Wolfsberg summaries) + retriever
├── agents/        # LangGraph nodes, critic gate, narrative engines, tools
├── evals/         # detection / retrieval / grounding eval suites
└── api/           # FastAPI service + investigation persistence
frontend/          # investigator dashboard (vanilla JS, no build step)
scripts/           # bootstrap.py — reproduce all artifacts
tests/             # 26 tests (generator, detection, RAG, agents, API)
.github/workflows/ # CI: ruff + pytest + pipeline smoke test
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/alerts` | Alert queue with risk scores, reasons, typology hypotheses |
| `POST /api/alerts/{id}/investigate` | Run the agentic investigation (pauses at human review) |
| `POST /api/investigations/{id}/decision` | Human decision — resumes the paused graph |
| `GET /api/accounts/{id}/network` | Transaction-graph neighborhood for visualization |
| `GET /api/metrics` | Detection metrics + full eval results |

## Deployment

One service, zero external dependencies, ~1-minute cold bootstrap. Guides for **Render** (one-click via `render.yaml`), **Hugging Face Spaces** (Docker), and plain Docker: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Responsible AI

- **Synthetic data only.** All transactions come from a seeded, AMLSim-inspired simulator. No real financial data is used anywhere, and ground-truth labels shown in the UI are clearly marked as evaluation-only.
- **Full audit trail.** Every plan, tool call, retrieval, draft, critique, and human decision is timestamped and persisted per investigation.
- **Human-in-the-loop is structural,** enforced by a graph interrupt, not a UI convention.
- **Grounding is enforced,** not requested: the critic rejects any narrative containing numbers absent from evidence or citations absent from retrieval.
- **Limitations:** detector thresholds are tuned on synthetic distributions; typology hypotheses are heuristic (73% accuracy — mislabeled cases still investigate with generic evidence tools); the policy corpus contains paraphrased public-guidance summaries, not authoritative regulatory text.

## License

MIT — see [LICENSE](LICENSE).
