"""Graph analytics layer.

Single-transaction models miss *relational* crime: mule rings, layering
chains, and round-tripping only show up when accounts and transfers are
modeled as a directed graph. This module computes per-account network
features and a normalized account-level risk score.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

CYCLE_MIN_EDGE_AMOUNT = 8_000.0
CYCLE_MAX_LEN = 5
PASS_THROUGH_MIN_FLOW = 10_000.0


def build_graph(txns: pd.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    agg = (
        txns.groupby(["sender", "receiver"])
        .agg(total=("amount", "sum"), count=("amount", "size"))
        .reset_index()
    )
    for row in agg.itertuples(index=False):
        g.add_edge(row.sender, row.receiver, total=row.total, count=row.count)
    return g


def _cycle_members(txns: pd.DataFrame) -> set[str]:
    """Accounts participating in directed cycles (len 3..5) made of
    high-value edges — the round-tripping signature."""
    big = txns[txns["amount"] >= CYCLE_MIN_EDGE_AMOUNT]
    g = nx.DiGraph()
    g.add_edges_from(zip(big["sender"], big["receiver"], strict=True))
    members: set[str] = set()
    try:
        for i, cycle in enumerate(nx.simple_cycles(g, length_bound=CYCLE_MAX_LEN)):
            if len(cycle) >= 3:
                members.update(cycle)
            if i > 5_000:  # safety valve on pathological graphs
                break
    except Exception:
        pass
    return members


def _burst_stats(txns: pd.DataFrame) -> pd.DataFrame:
    """Max outbound transactions in any 48h window, per account."""
    rows = []
    for sender, g in txns.groupby("sender"):
        ts = np.sort(g["ts_hours"].to_numpy())
        left = np.searchsorted(ts, ts - 48.0, side="left")
        max_48h = int((np.arange(len(ts)) - left + 1).max())
        rows.append({"account_id": sender, "max_out_48h": max_48h, "total_out_txns": len(ts)})
    return pd.DataFrame(rows)


def build_account_features(txns: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    out_agg = (
        txns.groupby("sender")
        .agg(
            total_out=("amount", "sum"),
            out_txns=("amount", "size"),
            fan_out=("receiver", "nunique"),
        )
        .rename_axis("account_id")
    )
    in_agg = (
        txns.groupby("receiver")
        .agg(
            total_in=("amount", "sum"),
            in_txns=("amount", "size"),
            fan_in=("sender", "nunique"),
        )
        .rename_axis("account_id")
    )
    feats = (
        accounts.set_index("account_id")
        .join(out_agg, how="left")
        .join(in_agg, how="left")
        .fillna(
            {
                "total_out": 0.0,
                "out_txns": 0,
                "fan_out": 0,
                "total_in": 0.0,
                "in_txns": 0,
                "fan_in": 0,
            }
        )
    )

    # Pass-through ratio: mule accounts forward almost everything they
    # receive, so in-flow and out-flow are large AND nearly equal.
    flow_min = feats[["total_in", "total_out"]].min(axis=1)
    flow_max = feats[["total_in", "total_out"]].max(axis=1).replace(0.0, np.nan)
    ratio = (flow_min / flow_max).fillna(0.0)
    feats["pass_through"] = np.where(flow_min >= PASS_THROUGH_MIN_FLOW, ratio, 0.0)

    # PageRank on the value-weighted graph.
    g = build_graph(txns)
    pr = nx.pagerank(g, weight="total") if g.number_of_nodes() else {}
    feats["pagerank"] = feats.index.map(lambda a: pr.get(a, 0.0))

    cycle_set = _cycle_members(txns)
    feats["in_cycle"] = feats.index.map(lambda a: int(a in cycle_set))

    bursts = _burst_stats(txns).set_index("account_id")
    feats = feats.join(bursts, how="left").fillna({"max_out_48h": 0, "total_out_txns": 0})
    concentration = feats["max_out_48h"] / feats["total_out_txns"].replace(0, np.nan)
    feats["burst_score"] = (
        concentration.fillna(0.0) * np.minimum(feats["max_out_48h"] / 8.0, 1.0)
    )

    feats["account_risk"] = _account_risk(feats)
    return feats.reset_index()


def _account_risk(feats: pd.DataFrame) -> pd.Series:
    fan_in_score = np.minimum(feats["fan_in"] / 10.0, 1.0)
    # Only unusually-high fan-in is suspicious; mild fan-in is normal.
    fan_in_score = np.clip((fan_in_score - 0.4) / 0.6, 0, 1)
    pr = feats["pagerank"]
    pr_score = np.clip(
        (pr - pr.median()) / (pr.quantile(0.99) - pr.median() + 1e-12), 0, 1
    )
    risk = (
        0.30 * fan_in_score
        + 0.28 * feats["pass_through"]
        + 0.22 * feats["in_cycle"]
        + 0.15 * feats["burst_score"]
        + 0.05 * pr_score
    )
    high_risk = feats.get("high_risk_country")
    if high_risk is not None:
        risk = risk + 0.05 * high_risk.astype(float)
    return np.clip(risk, 0.0, 1.0)


def transaction_graph_scores(
    txns: pd.DataFrame, account_feats: pd.DataFrame
) -> pd.Series:
    """Per-transaction graph score = the riskier endpoint's account risk."""
    risk = account_feats.set_index("account_id")["account_risk"]
    s = txns["sender"].map(risk).fillna(0.0)
    r = txns["receiver"].map(risk).fillna(0.0)
    return pd.concat([s, r], axis=1).max(axis=1)
