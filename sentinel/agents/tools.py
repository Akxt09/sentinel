"""Evidence-gathering tools the investigation agent calls.

Each tool is a deterministic query over the detection artifacts. Tool
outputs are plain dicts: they are stored verbatim in the audit log, fed
to the narrative generator, and used by the critic to verify that every
number in the final narrative is supported by evidence.
"""

from __future__ import annotations

import pandas as pd

from sentinel.detection.pipeline import DetectionResult


class InvestigationTools:
    def __init__(self, detection: DetectionResult):
        self.d = detection

    # ------------------------------------------------------------ accounts
    def account_summary(self, account_id: str) -> dict:
        txns = self.d.txns
        sent = txns[txns["sender"] == account_id]
        recv = txns[txns["receiver"] == account_id]
        acct = self.d.accounts[self.d.accounts["account_id"] == account_id]
        feats = self.d.account_feats[
            self.d.account_feats["account_id"] == account_id
        ]
        info: dict = {"account_id": account_id}
        if len(acct):
            a = acct.iloc[0]
            info.update(
                {
                    "kind": str(a["kind"]),
                    "country": str(a["country"]),
                    "high_risk_country": bool(a["high_risk_country"]),
                }
            )
        info.update(
            {
                "outbound_txns": int(len(sent)),
                "inbound_txns": int(len(recv)),
                "total_out": round(float(sent["amount"].sum()), 2),
                "total_in": round(float(recv["amount"].sum()), 2),
                "mean_out_amount": round(float(sent["amount"].mean()), 2)
                if len(sent)
                else 0.0,
                "distinct_receivers": int(sent["receiver"].nunique()),
                "distinct_senders": int(recv["sender"].nunique()),
            }
        )
        if len(feats):
            f = feats.iloc[0]
            info.update(
                {
                    "fan_in": int(f["fan_in"]),
                    "fan_out": int(f["fan_out"]),
                    "pass_through_ratio": round(float(f["pass_through"]), 2),
                    "in_cycle": bool(f["in_cycle"]),
                    "burst_score": round(float(f["burst_score"]), 2),
                    "account_risk": round(float(f["account_risk"]), 2),
                    "max_txns_48h": int(f["max_out_48h"]),
                }
            )
        return info

    # -------------------------------------------------------- structuring
    def related_under_threshold(self, sender: str, around_ts: float) -> dict:
        """All sub-threshold ($8,500-$9,999) transfers by this sender
        within +/-72h of the alerted transaction."""
        txns = self.d.txns
        window = txns[
            (txns["sender"] == sender)
            & (txns["ts_hours"].between(around_ts - 72, around_ts + 72))
            & (txns["amount"] >= 8_500)
            & (txns["amount"] < 10_000)
        ].sort_values("ts_hours")
        return {
            "count": int(len(window)),
            "aggregate_amount": round(float(window["amount"].sum()), 2),
            "day_start": int(window["day"].min()) if len(window) else None,
            "day_end": int(window["day"].max()) if len(window) else None,
            "distinct_beneficiaries": int(window["receiver"].nunique()),
            "beneficiaries": sorted(window["receiver"].unique().tolist()),
            "transactions": _txn_records(window),
        }

    # ---------------------------------------------------------- mule rings
    def fan_in_analysis(self, account_id: str, around_ts: float) -> dict:
        """Inbound concentration and onward forwarding around the alert."""
        txns = self.d.txns
        inbound = txns[
            (txns["receiver"] == account_id)
            & (txns["ts_hours"].between(around_ts - 96, around_ts + 96))
        ]
        outbound = txns[
            (txns["sender"] == account_id)
            & (txns["ts_hours"].between(around_ts - 96, around_ts + 96))
        ]
        total_in = float(inbound["amount"].sum())
        total_out = float(outbound["amount"].sum())
        dwell = None
        if len(inbound) and len(outbound):
            dwell = round(
                max(0.0, float(outbound["ts_hours"].median() - inbound["ts_hours"].median())),
                1,
            )
        return {
            "account_id": account_id,
            "distinct_senders": int(inbound["sender"].nunique()),
            "inbound_txns": int(len(inbound)),
            "total_in": round(total_in, 2),
            "outbound_txns": int(len(outbound)),
            "total_out": round(total_out, 2),
            "forward_ratio": round(total_out / total_in, 2) if total_in else 0.0,
            "median_dwell_hours": dwell,
            "main_destinations": sorted(outbound["receiver"].unique().tolist())[:5],
            "inbound_transactions": _txn_records(inbound.nlargest(10, "amount")),
        }

    # ------------------------------------------------------------- layering
    def chain_trace(self, txn_id: str, max_hops: int = 6) -> dict:
        """Follow the funds forward hop by hop.

        From the alerted transaction, repeatedly look for an onward
        transfer out of the current receiver within 96h, of comparable
        magnitude (>= 55% of the incoming amount). Flags round-tripping
        when the chain returns to the originator.
        """
        txns = self.d.txns
        start = txns[txns["txn_id"] == txn_id].iloc[0]
        chain = [_txn_record(start)]
        origin = start["sender"]
        current_acct, current_amt, current_ts = (
            start["receiver"],
            float(start["amount"]),
            float(start["ts_hours"]),
        )
        closes_cycle = False
        for _ in range(max_hops):
            nxt = txns[
                (txns["sender"] == current_acct)
                & (txns["ts_hours"] > current_ts)
                & (txns["ts_hours"] <= current_ts + 96)
                & (txns["amount"] >= 0.55 * current_amt)
                & (txns["amount"] <= 1.45 * current_amt)
            ].sort_values("ts_hours")
            if not len(nxt):
                break
            hop = nxt.iloc[0]
            chain.append(_txn_record(hop))
            current_acct, current_amt, current_ts = (
                hop["receiver"],
                float(hop["amount"]),
                float(hop["ts_hours"]),
            )
            if current_acct == origin:
                closes_cycle = True
                break
        accounts = [chain[0]["sender"]] + [hop["receiver"] for hop in chain]
        return {
            "hops": len(chain),
            "accounts_in_chain": accounts,
            "closes_cycle": closes_cycle,
            "value_start": chain[0]["amount"],
            "value_end": chain[-1]["amount"],
            "value_retained_ratio": round(chain[-1]["amount"] / chain[0]["amount"], 2),
            "elapsed_hours": round(chain[-1]["ts_hours"] - chain[0]["ts_hours"], 1),
            "transfers": chain,
        }

    # -------------------------------------------------------------- dormancy
    def activity_timeline(self, account_id: str) -> dict:
        txns = self.d.txns
        sent = txns[txns["sender"] == account_id].sort_values("ts_hours")
        if not len(sent):
            return {"account_id": account_id, "outbound_txns": 0}
        first, last = float(sent["ts_hours"].min()), float(sent["ts_hours"].max())
        window_end = float(txns["ts_hours"].max())
        burst_count = 0
        ts = sent["ts_hours"].to_numpy()
        for t in ts:
            burst_count = max(burst_count, int(((ts >= t) & (ts <= t + 48)).sum()))
        return {
            "account_id": account_id,
            "outbound_txns": int(len(sent)),
            "first_activity_day": int(first // 24),
            "last_activity_day": int(last // 24),
            "observation_days": int(window_end // 24) + 1,
            "inactive_days_before_first": int(first // 24),
            "max_txns_in_48h": burst_count,
            "total_amount": round(float(sent["amount"].sum()), 2),
            "distinct_receivers": int(sent["receiver"].nunique()),
        }

    # ------------------------------------------------------------- network
    def network_egonet(self, account_id: str, radius: int = 1) -> dict:
        """Neighborhood of an account for visualization & context."""
        txns = self.d.txns
        nodes = {account_id}
        for _ in range(radius):
            mask = txns["sender"].isin(nodes) | txns["receiver"].isin(nodes)
            sub = txns[mask]
            nodes = nodes | set(sub["sender"]) | set(sub["receiver"])
        sub = txns[txns["sender"].isin(nodes) & txns["receiver"].isin(nodes)]
        edges = (
            sub.groupby(["sender", "receiver"])
            .agg(total=("amount", "sum"), count=("amount", "size"),
                 suspicious=("is_laundering", "max"))
            .reset_index()
        )
        risk = self.d.account_feats.set_index("account_id")["account_risk"]
        return {
            "center": account_id,
            "nodes": [
                {"id": a, "risk": round(float(risk.get(a, 0.0)), 2)}
                for a in sorted(nodes)
            ],
            "edges": [
                {
                    "source": e.sender,
                    "target": e.receiver,
                    "total": round(float(e.total), 2),
                    "count": int(e.count),
                }
                for e in edges.itertuples(index=False)
            ],
        }


def _txn_record(row: pd.Series) -> dict:
    return {
        "txn_id": str(row["txn_id"]),
        "sender": str(row["sender"]),
        "receiver": str(row["receiver"]),
        "amount": round(float(row["amount"]), 2),
        "day": int(row["day"]),
        "ts_hours": round(float(row["ts_hours"]), 1),
    }


def _txn_records(df: pd.DataFrame) -> list[dict]:
    return [_txn_record(r) for _, r in df.iterrows()]
