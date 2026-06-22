"""Sentinel HTTP API + dashboard host.

Single deployable service: REST API under ``/api``, static investigator
dashboard served at ``/``. First boot auto-bootstraps all artifacts.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sentinel import __version__
from sentinel.api.service import AppState, public_alert
from sentinel.config import FRONTEND_DIR, settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

state: AppState | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global state
    if state is None:  # tests may inject a pre-built AppState
        state = AppState()
    yield


app = FastAPI(
    title="Sentinel — Agentic Financial-Crime Investigation Copilot",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class DecisionRequest(BaseModel):
    action: str = Field(pattern="^(file_sar|dismiss)$")
    note: str = ""
    analyst: str = "demo-analyst"


def _state() -> AppState:
    if state is None:
        raise HTTPException(503, "Service is still starting up.")
    return state


@app.get("/api/health")
def health():
    s = _state()
    return {
        "status": "ok",
        "version": __version__,
        "llm_enabled": settings.llm_enabled,
        "narrative_engine": "llm" if settings.llm_enabled else "deterministic",
        "n_alerts": len(s.detection.alerts),
        "n_transactions": int(s.detection.metrics["n_transactions"]),
    }


@app.get("/api/alerts")
def list_alerts():
    s = _state()
    return [public_alert(a) for a in s.detection.alerts]


@app.get("/api/alerts/{alert_id}")
def get_alert(alert_id: str):
    s = _state()
    alert = s.detection.alert_by_id(alert_id)
    if alert is None:
        raise HTTPException(404, f"Unknown alert {alert_id}")
    return public_alert(alert)


@app.post("/api/alerts/{alert_id}/investigate")
def investigate(alert_id: str):
    s = _state()
    try:
        return s.investigate(alert_id)
    except KeyError:
        raise HTTPException(404, f"Unknown alert {alert_id}")


@app.get("/api/investigations")
def list_investigations():
    s = _state()
    return [
        {
            "investigation_id": rec["investigation_id"],
            "alert_id": rec["alert_id"],
            "status": rec["status"],
            "narrative_engine": rec.get("narrative_engine", ""),
            "critic_passed": rec.get("critic_report", {}).get("passed"),
        }
        for rec in s.investigations.values()
    ]


@app.get("/api/investigations/{investigation_id}")
def get_investigation(investigation_id: str):
    s = _state()
    rec = s.investigations.get(investigation_id)
    if rec is None:
        raise HTTPException(404, f"Unknown investigation {investigation_id}")
    return rec


@app.post("/api/investigations/{investigation_id}/decision")
def decide(investigation_id: str, req: DecisionRequest):
    s = _state()
    try:
        return s.decide(investigation_id, req.action, req.note, req.analyst)
    except KeyError:
        raise HTTPException(404, f"Unknown investigation {investigation_id}")


@app.get("/api/accounts/{account_id}/network")
def network(account_id: str):
    s = _state()
    return s.network(account_id)


@app.get("/api/metrics")
def metrics():
    s = _state()
    return {
        "detection": s.detection.metrics,
        "eval": s.eval_results(),
        "investigations": {
            "total": len(s.investigations),
            "pending_review": sum(
                1 for r in s.investigations.values() if r["status"] == "pending_review"
            ),
            "sar_filed": sum(
                1 for r in s.investigations.values() if r["status"] == "sar_filed"
            ),
            "closed": sum(
                1 for r in s.investigations.values() if r["status"] == "closed"
            ),
        },
    }


# Dashboard (mounted last so /api keeps priority).
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
