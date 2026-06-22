"""Application service layer.

Owns the lifecycle of all heavy objects (detection artifacts, retriever,
investigation engine) and persists investigations to disk so the audit
trail survives restarts. On first boot — locally, in Docker, or on a
fresh deploy — it bootstraps everything automatically: generates the
synthetic dataset, trains the detector, builds alerts, and runs the
offline eval suite.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sentinel.agents.graph import InvestigationEngine
from sentinel.config import ARTIFACTS_DIR, settings
from sentinel.data.generator import generate_dataset
from sentinel.detection.pipeline import (
    DetectionPipeline,
    DetectionResult,
    load_result,
    save_result,
)
from sentinel.evals.run_eval import run_full_eval
from sentinel.rag.retriever import PolicyRetriever

log = logging.getLogger("sentinel")

_REQUIRED_ARTIFACTS = [
    "transactions_scored.csv",
    "accounts.csv",
    "account_features.csv",
    "alerts.json",
    "detection_metrics.json",
]


def bootstrap(artifacts_dir: Path = ARTIFACTS_DIR, run_evals: bool = True) -> DetectionResult:
    """Generate data, train the detector, build alerts, run evals."""
    log.info("Bootstrapping Sentinel artifacts (seed=%s)...", settings.seed)
    accounts, txns = generate_dataset(
        seed=settings.seed, n_accounts=settings.n_accounts, n_days=settings.n_days
    )
    log.info("Generated %d transactions across %d accounts.", len(txns), len(accounts))
    detection = DetectionPipeline().run(accounts, txns)
    save_result(detection, artifacts_dir)
    log.info(
        "Detection complete: %d alerts, combined AUC %.3f.",
        len(detection.alerts),
        detection.metrics["combined"]["roc_auc"],
    )
    if run_evals:
        engine = InvestigationEngine(detection)
        results = run_full_eval(detection, engine, artifacts_dir=artifacts_dir)
        log.info(
            "Evals complete: critic pass rate %.0f%%, retrieval hit@3 %.0f%%.",
            results["narrative_grounding"]["critic_pass_rate"] * 100,
            results["retrieval"]["hit_at_3"] * 100,
        )
    return detection


class AppState:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR, run_evals: bool = True):
        self.artifacts_dir = artifacts_dir
        self.investigations_dir = artifacts_dir / "investigations"
        self.run_evals = run_evals
        self.detection = self._load_or_bootstrap()
        self.retriever = PolicyRetriever()
        self.engine = InvestigationEngine(self.detection, retriever=self.retriever)
        self.investigations_dir.mkdir(parents=True, exist_ok=True)
        self.investigations: dict[str, dict] = self._load_investigations()
        self._sync_alert_statuses()

    # -------------------------------------------------------------- loading
    def _load_or_bootstrap(self) -> DetectionResult:
        if all((self.artifacts_dir / f).exists() for f in _REQUIRED_ARTIFACTS):
            log.info("Loading existing artifacts from %s", self.artifacts_dir)
            return load_result(self.artifacts_dir)
        return bootstrap(self.artifacts_dir, run_evals=self.run_evals)

    def _load_investigations(self) -> dict[str, dict]:
        out = {}
        for path in self.investigations_dir.glob("INV-*.json"):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                out[rec["investigation_id"]] = rec
            except Exception:
                continue
        return out

    def _persist(self, rec: dict) -> None:
        path = self.investigations_dir / f"{rec['investigation_id']}.json"
        path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")

    def _sync_alert_statuses(self) -> None:
        status_by_alert = {
            rec["alert_id"]: rec["status"] for rec in self.investigations.values()
        }
        for alert in self.detection.alerts:
            if alert["alert_id"] in status_by_alert:
                alert["status"] = _alert_status(status_by_alert[alert["alert_id"]])

    # ------------------------------------------------------------ use cases
    def investigate(self, alert_id: str) -> dict:
        alert = self.detection.alert_by_id(alert_id)
        if alert is None:
            raise KeyError(alert_id)
        inv_id = f"INV-{alert_id}"
        existing = self.investigations.get(inv_id)
        if existing and existing["status"] != "investigating":
            return existing
        rec = self.engine.investigate(alert)
        self.investigations[inv_id] = rec
        alert["status"] = _alert_status(rec["status"])
        self._persist(rec)
        return rec

    def decide(self, investigation_id: str, action: str, note: str, analyst: str) -> dict:
        rec = self.investigations.get(investigation_id)
        if rec is None:
            raise KeyError(investigation_id)
        resumed = self.engine.decide(investigation_id, action, note, analyst)
        if resumed is not None:
            rec = resumed
        else:
            # Paused thread lost (process restart): apply decision directly
            # while preserving the audit contract.
            from sentinel.agents.nodes import _entry

            rec["human_decision"] = {"action": action, "note": note, "analyst": analyst}
            rec["status"] = "sar_filed" if action == "file_sar" else "closed"
            rec["audit_log"].append(
                _entry(
                    "human_review",
                    f"Human analyst decision recorded: {action}"
                    + (f" — note: {note}" if note else ""),
                    decision=rec["human_decision"],
                )
            )
        self.investigations[investigation_id] = rec
        alert = self.detection.alert_by_id(rec["alert_id"])
        if alert:
            alert["status"] = _alert_status(rec["status"])
        self._persist(rec)
        return rec

    def network(self, account_id: str) -> dict:
        return self.engine.tools.network_egonet(account_id)

    def eval_results(self) -> dict | None:
        path = self.artifacts_dir / "eval_results.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None


def _alert_status(investigation_status: str) -> str:
    return {
        "investigating": "investigating",
        "pending_review": "pending_review",
        "sar_filed": "sar_filed",
        "closed": "closed",
    }.get(investigation_status, "open")


def public_alert(alert: dict) -> dict:
    """Alert as served by the API: ground-truth fields renamed so the UI
    can show them in a clearly-labeled evaluation badge (synthetic data,
    framed honestly) while keeping them out of the agent's sight."""
    out = {k: v for k, v in alert.items() if not k.startswith("_")}
    out["ground_truth_label"] = alert.get("_true_label")
    out["ground_truth_typology"] = alert.get("_true_typology") or None
    return out
