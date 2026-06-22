"""End-to-end detection pipeline.

Two-stage detector:

1. **Tabular stage** — Isolation Forest over per-transaction behavioral
   features (amount z-score, velocity, habit deviation, threshold
   proximity).
2. **Graph stage** — account-level network risk (fan-in, pass-through,
   cycles, bursts) blended in. The graph layer exists because mule rings
   and layering chains are invisible to single-transaction models.

The pipeline also produces *alerts* (the work queue investigators see),
each carrying a typology hypothesis and human-readable, z-score-backed
reasons — the raw material the agentic layer investigates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from sentinel.config import settings
from sentinel.detection.features import build_transaction_features
from sentinel.detection.graph import build_account_features, transaction_graph_scores
from sentinel.detection.tabular import TabularAnomalyDetector


@dataclass
class DetectionResult:
    accounts: pd.DataFrame
    txns: pd.DataFrame  # enriched with features + scores
    account_feats: pd.DataFrame
    alerts: list[dict]
    metrics: dict
    detector: TabularAnomalyDetector | None = field(default=None, repr=False)

    def alert_by_id(self, alert_id: str) -> dict | None:
        return next((a for a in self.alerts if a["alert_id"] == alert_id), None)

    def txn_row(self, txn_id: str) -> pd.Series:
        return self.txns[self.txns["txn_id"] == txn_id].iloc[0]

    def account_row(self, account_id: str) -> pd.Series:
        return self.account_feats[
            self.account_feats["account_id"] == account_id
        ].iloc[0]


class DetectionPipeline:
    def __init__(self, seed: int | None = None):
        self.seed = seed if seed is not None else settings.seed

    # ------------------------------------------------------------------ run
    def run(self, accounts: pd.DataFrame, txns: pd.DataFrame) -> DetectionResult:
        feats = build_transaction_features(txns)

        detector = TabularAnomalyDetector(seed=self.seed).fit(feats)
        feats["tabular_score"] = detector.score(feats)

        account_feats = build_account_features(feats, accounts)
        feats["graph_score"] = transaction_graph_scores(feats, account_feats).to_numpy()

        # Noisy-OR fusion: either stage can raise the risk, neither can
        # mask the other — appropriate when the stages see different
        # crime patterns (point anomalies vs. relational structures).
        w = settings.graph_fusion_weight
        feats["risk_score"] = 1.0 - (1.0 - feats["tabular_score"]) * (
            1.0 - w * feats["graph_score"]
        )

        metrics = self._evaluate(feats)
        alerts = self._build_alerts(feats, account_feats, detector)

        return DetectionResult(
            accounts=accounts,
            txns=feats,
            account_feats=account_feats,
            alerts=alerts,
            metrics=metrics,
            detector=detector,
        )

    # ------------------------------------------------------------- metrics
    def _evaluate(self, feats: pd.DataFrame) -> dict:
        y = feats["is_laundering"].to_numpy()
        out: dict = {"n_transactions": int(len(feats)), "n_laundering": int(y.sum())}
        threshold = settings.alert_score_threshold
        # Fixed analyst capacity: how much true crime does each stage
        # surface if reviewers can only work K alerts? This is the
        # operating regime of real AML teams.
        budget = max(100, int(round(settings.alert_budget_rate * len(feats))))
        for name, col in [
            ("tabular_only", "tabular_score"),
            ("graph_only", "graph_score"),
            ("combined", "risk_score"),
        ]:
            scores = feats[col].to_numpy()
            auc = float(roc_auc_score(y, scores)) if y.sum() else 0.0
            pred = (scores >= threshold).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(
                y, pred, average="binary", zero_division=0
            )
            top = np.argsort(scores)[::-1][:budget]
            out[name] = {
                "roc_auc": round(auc, 4),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1), 4),
                "recall_at_budget": round(float(y[top].sum() / max(1, y.sum())), 4),
                "precision_at_budget": round(float(y[top].mean()), 4),
            }
        out["graph_recall_lift"] = round(
            out["combined"]["recall"] - out["tabular_only"]["recall"], 4
        )
        out["budget_recall_lift"] = round(
            out["combined"]["recall_at_budget"] - out["tabular_only"]["recall_at_budget"], 4
        )
        out["alert_threshold"] = threshold
        out["alert_budget"] = budget
        return out

    # --------------------------------------------------------------- alerts
    def _build_alerts(
        self,
        feats: pd.DataFrame,
        account_feats: pd.DataFrame,
        detector: TabularAnomalyDetector,
    ) -> list[dict]:
        flagged = feats[feats["risk_score"] >= settings.alert_score_threshold]
        flagged = flagged.sort_values("risk_score", ascending=False)

        # One alert per sender/typology cluster keeps the queue readable:
        # the single highest-risk transaction represents the pattern.
        seen: set[tuple] = set()
        alerts: list[dict] = []
        for idx, row in flagged.iterrows():
            hypothesis = self._typology_hypothesis(row, account_feats)
            key = (row["sender"], hypothesis)
            if key in seen:
                continue
            seen.add(key)
            alerts.append(self._make_alert(len(alerts), idx, row, hypothesis, feats, detector))
            if len(alerts) >= settings.max_alerts:
                break
        return alerts

    def _typology_hypothesis(self, row: pd.Series, account_feats: pd.DataFrame) -> str:
        acct = account_feats.set_index("account_id")
        sender = acct.loc[row["sender"]] if row["sender"] in acct.index else None
        receiver = acct.loc[row["receiver"]] if row["receiver"] in acct.index else None
        endpoints = [e for e in (sender, receiver) if e is not None]

        if row["under_threshold"] and row["under_threshold_24h"] >= 2:
            return "structuring"
        # Cycle membership is the strongest layering signal — check before
        # the mule rule, since busy hub accounts inside a chain can also
        # show high fan-in.
        if any(e["in_cycle"] for e in endpoints):
            return "layering_chain"
        # Mule funnel legs are many small credits; high-value pass-through
        # flows are layering hops, not mule collection.
        if row["amount"] < 12_000 and any(
            e["fan_in"] >= 8 and e["pass_through"] >= 0.6 for e in endpoints
        ):
            return "mule_fan_in"
        if row["amount"] >= 12_000 and any(
            e["pass_through"] >= 0.7 for e in endpoints
        ):
            return "layering_chain"
        if row["dormancy_break"]:
            return "dormant_burst"
        if any(e["fan_in"] >= 8 and e["pass_through"] >= 0.6 for e in endpoints):
            return "mule_fan_in"
        return "unknown_anomaly"

    def _make_alert(
        self,
        n: int,
        idx,
        row: pd.Series,
        hypothesis: str,
        feats: pd.DataFrame,
        detector: TabularAnomalyDetector,
    ) -> dict:
        contributions = detector.explain(feats, feats.index.get_loc(idx))
        reasons = _reasons_from_row(row, contributions)
        return {
            "alert_id": f"ALR{n:04d}",
            "txn_id": row["txn_id"],
            "sender": row["sender"],
            "receiver": row["receiver"],
            "amount": float(row["amount"]),
            "ts_hours": float(row["ts_hours"]),
            "day": int(row["day"]),
            "risk_score": round(float(row["risk_score"]), 4),
            "tabular_score": round(float(row["tabular_score"]), 4),
            "graph_score": round(float(row["graph_score"]), 4),
            "typology_hypothesis": hypothesis,
            "reasons": reasons,
            "feature_contributions": contributions[:6],
            "status": "open",
            # Ground truth retained for *evaluation only*; the agent never
            # reads these fields.
            "_true_label": int(row["is_laundering"]),
            "_true_typology": row["typology"],
        }


def _reasons_from_row(row: pd.Series, contributions: list[dict]) -> list[str]:
    reasons: list[str] = []
    if row["under_threshold"]:
        reasons.append(
            f"Amount ${row['amount']:,.2f} sits just under the $10,000 reporting "
            f"threshold ({int(row['under_threshold_24h'])} such transfers in 24h)."
        )
    if abs(row["amount_z"]) >= 2:
        reasons.append(
            f"Amount is {row['amount_z']:+.1f} standard deviations from this "
            f"sender's historical mean (${row['sender_mean_amount']:,.2f})."
        )
    if row["velocity_24h"] >= 5:
        reasons.append(
            f"High velocity: {int(row['velocity_24h'])} outbound transactions "
            f"within 24 hours (${row['amount_sum_24h']:,.2f} total)."
        )
    if row["dormancy_break"]:
        reasons.append(
            "Dormancy break: account was inactive for most of the observation "
            "window, then produced a sudden high-velocity burst."
        )
    if row["new_pair"]:
        reasons.append("First-ever transfer between this sender/receiver pair.")
    if row["graph_score"] >= 0.5:
        reasons.append(
            f"Network risk: a counterparty scores {row['graph_score']:.2f} on graph "
            "analytics (fan-in / pass-through / cycle membership)."
        )
    if not reasons:
        top = contributions[0]
        reasons.append(
            f"Isolation Forest outlier driven by '{top['feature']}' "
            f"(z = {top['z_score']:+.1f})."
        )
    return reasons


# --------------------------------------------------------------- persistence
def save_result(result: DetectionResult, artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    result.txns.to_csv(artifacts_dir / "transactions_scored.csv", index=False)
    result.accounts.to_csv(artifacts_dir / "accounts.csv", index=False)
    result.account_feats.to_csv(artifacts_dir / "account_features.csv", index=False)
    (artifacts_dir / "alerts.json").write_text(
        json.dumps(result.alerts, indent=2, default=_json_default), encoding="utf-8"
    )
    (artifacts_dir / "detection_metrics.json").write_text(
        json.dumps(result.metrics, indent=2), encoding="utf-8"
    )


def load_result(artifacts_dir: Path) -> DetectionResult:
    txns = pd.read_csv(artifacts_dir / "transactions_scored.csv")
    accounts = pd.read_csv(artifacts_dir / "accounts.csv")
    account_feats = pd.read_csv(artifacts_dir / "account_features.csv")
    alerts = json.loads((artifacts_dir / "alerts.json").read_text(encoding="utf-8"))
    metrics = json.loads(
        (artifacts_dir / "detection_metrics.json").read_text(encoding="utf-8")
    )
    return DetectionResult(
        accounts=accounts,
        txns=txns,
        account_feats=account_feats,
        alerts=alerts,
        metrics=metrics,
    )


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")
