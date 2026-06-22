"""Synthetic AML transaction simulator (AMLSim-inspired).

Real AML data is never public, so — like IBM's AMLSim project — Sentinel
ships a multi-agent style simulator that produces a realistic, *labeled*
transaction stream:

* A population of accounts (individuals, businesses, merchants) with
  stable spending habits (typical amount, typical hours, regular
  counterparties).
* A majority of benign background activity drawn from those habits.
* Injected laundering typologies, each labeled at transaction level:

    - ``structuring``    : many transfers kept just under the 10k
                            reporting threshold to the same beneficiary.
    - ``mule_fan_in``     : many senders converge on one mule account
                            that rapidly forwards the funds onward.
    - ``layering_chain``  : value hops A -> B -> C -> D in a short window,
                            shrinking slightly each hop, optionally
                            cycling back to the originator.
    - ``dormant_burst``   : a long-dormant account suddenly produces a
                            high-velocity burst of outbound transfers.

The generator is fully deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ACCOUNT_TYPES = ["individual", "business", "merchant"]
COUNTRIES = ["US", "GB", "DE", "SG", "IN", "AE", "KY", "PA"]
HIGH_RISK_COUNTRIES = {"KY", "PA", "AE"}

REPORTING_THRESHOLD = 10_000.0


@dataclass
class _Profile:
    account_id: str
    kind: str
    country: str
    mean_log_amount: float
    sigma_log_amount: float
    peak_hour: int
    daily_rate: float  # expected outbound transactions per day
    dormant: bool = False


def _make_accounts(rng: np.random.Generator, n_accounts: int) -> list[_Profile]:
    profiles: list[_Profile] = []
    for i in range(n_accounts):
        kind = rng.choice(ACCOUNT_TYPES, p=[0.70, 0.22, 0.08])
        country = rng.choice(COUNTRIES, p=[0.42, 0.16, 0.12, 0.10, 0.10, 0.04, 0.03, 0.03])
        if kind == "individual":
            mean_log, sigma = rng.uniform(3.6, 5.0), rng.uniform(0.4, 0.8)
            rate = rng.uniform(0.4, 2.0)
        elif kind == "business":
            mean_log, sigma = rng.uniform(5.5, 7.2), rng.uniform(0.5, 0.9)
            rate = rng.uniform(1.5, 5.0)
        else:  # merchant: mostly receives, sends little
            mean_log, sigma = rng.uniform(4.5, 6.0), rng.uniform(0.4, 0.7)
            rate = rng.uniform(0.2, 0.8)
        profiles.append(
            _Profile(
                account_id=f"ACC{i:05d}",
                kind=kind,
                country=country,
                mean_log_amount=mean_log,
                sigma_log_amount=sigma,
                peak_hour=int(rng.integers(8, 21)),
                daily_rate=rate,
            )
        )
    return profiles


def _sample_hour(rng: np.random.Generator, peak_hour: int) -> float:
    """Hours concentrated around an account's habitual peak."""
    h = rng.normal(peak_hour, 2.5) % 24
    return float(h)


def _timestamp(rng: np.random.Generator, day: float, hour: float) -> float:
    """Epoch-style hours since simulation start."""
    return day * 24.0 + hour + float(rng.uniform(0, 0.95))


def _normal_traffic(
    rng: np.random.Generator,
    profiles: list[_Profile],
    n_days: int,
) -> list[dict]:
    rows: list[dict] = []
    n = len(profiles)
    # Habitual counterparties: each account favours a small set of receivers.
    favourites = {
        p.account_id: rng.choice(n, size=int(rng.integers(2, 6)), replace=False)
        for p in profiles
    }
    for p in profiles:
        if p.dormant:
            continue
        expected = p.daily_rate * n_days
        n_txns = rng.poisson(expected)
        for _ in range(n_txns):
            day = float(rng.uniform(0, n_days))
            if rng.random() < 0.8:
                receiver = profiles[int(rng.choice(favourites[p.account_id]))]
            else:
                receiver = profiles[int(rng.integers(0, n))]
            if receiver.account_id == p.account_id:
                continue
            amount = float(np.exp(rng.normal(p.mean_log_amount, p.sigma_log_amount)))
            amount = round(min(amount, 95_000.0), 2)
            rows.append(
                {
                    "sender": p.account_id,
                    "receiver": receiver.account_id,
                    "amount": amount,
                    "ts_hours": _timestamp(rng, day, _sample_hour(rng, p.peak_hour)),
                    "is_laundering": 0,
                    "typology": "",
                }
            )
    return rows


def _inject_structuring(
    rng: np.random.Generator, profiles: list[_Profile], n_days: int, n_cases: int
) -> list[dict]:
    rows: list[dict] = []
    candidates = [p for p in profiles if p.kind == "individual"]
    for _ in range(n_cases):
        sender = candidates[int(rng.integers(0, len(candidates)))]
        receiver = profiles[int(rng.integers(0, len(profiles)))]
        if receiver.account_id == sender.account_id:
            continue
        start_day = float(rng.uniform(2, n_days - 3))
        n_txns = int(rng.integers(5, 9))
        for j in range(n_txns):
            # Deliberately just under the 10k reporting threshold.
            amount = round(float(rng.uniform(9_000, 9_950)), 2)
            day = start_day + j * float(rng.uniform(0.2, 0.5))
            rows.append(
                {
                    "sender": sender.account_id,
                    "receiver": receiver.account_id,
                    "amount": amount,
                    "ts_hours": _timestamp(rng, day, _sample_hour(rng, sender.peak_hour)),
                    "is_laundering": 1,
                    "typology": "structuring",
                }
            )
    return rows


def _inject_mule_fan_in(
    rng: np.random.Generator, profiles: list[_Profile], n_days: int, n_cases: int
) -> list[dict]:
    rows: list[dict] = []
    n = len(profiles)
    for _ in range(n_cases):
        mule = profiles[int(rng.integers(0, n))]
        exit_acct = profiles[int(rng.integers(0, n))]
        senders = rng.choice(n, size=int(rng.integers(8, 14)), replace=False)
        start_day = float(rng.uniform(2, n_days - 2))
        collected = 0.0
        for s in senders:
            src = profiles[int(s)]
            if src.account_id in (mule.account_id, exit_acct.account_id):
                continue
            amount = round(float(rng.uniform(1_500, 7_000)), 2)
            collected += amount
            day = start_day + float(rng.uniform(0, 1.5))
            rows.append(
                {
                    "sender": src.account_id,
                    "receiver": mule.account_id,
                    "amount": amount,
                    "ts_hours": _timestamp(rng, day, float(rng.uniform(0, 24))),
                    "is_laundering": 1,
                    "typology": "mule_fan_in",
                }
            )
        # Rapid pass-through: mule forwards ~95% of collected funds quickly.
        n_out = int(rng.integers(1, 4))
        per_out = collected * 0.95 / n_out
        for j in range(n_out):
            day = start_day + 1.5 + j * 0.2
            rows.append(
                {
                    "sender": mule.account_id,
                    "receiver": exit_acct.account_id,
                    "amount": round(per_out, 2),
                    "ts_hours": _timestamp(rng, day, float(rng.uniform(0, 24))),
                    "is_laundering": 1,
                    "typology": "mule_fan_in",
                }
            )
    return rows


def _inject_layering_chain(
    rng: np.random.Generator, profiles: list[_Profile], n_days: int, n_cases: int
) -> list[dict]:
    rows: list[dict] = []
    n = len(profiles)
    for _ in range(n_cases):
        chain_len = int(rng.integers(4, 6))
        members = rng.choice(n, size=chain_len, replace=False)
        chain = [profiles[int(m)] for m in members]
        amount = float(rng.uniform(20_000, 60_000))
        start_day = float(rng.uniform(2, n_days - 2))
        close_cycle = rng.random() < 0.5
        hops = list(zip(chain[:-1], chain[1:], strict=False))
        if close_cycle:
            hops.append((chain[-1], chain[0]))  # round-trip back to origin
        for j, (src, dst) in enumerate(hops):
            amount *= float(rng.uniform(0.93, 0.99))  # "fees" shaved per hop
            day = start_day + j * float(rng.uniform(0.1, 0.4))
            rows.append(
                {
                    "sender": src.account_id,
                    "receiver": dst.account_id,
                    "amount": round(amount, 2),
                    "ts_hours": _timestamp(rng, day, float(rng.uniform(0, 24))),
                    "is_laundering": 1,
                    "typology": "layering_chain",
                }
            )
    return rows


def _inject_dormant_burst(
    rng: np.random.Generator, profiles: list[_Profile], n_days: int, n_cases: int
) -> list[dict]:
    rows: list[dict] = []
    n = len(profiles)
    dormant = [p for p in profiles if p.dormant]
    for k in range(min(n_cases, len(dormant))):
        acct = dormant[k]
        start_day = float(rng.uniform(n_days * 0.5, n_days - 1.5))
        n_txns = int(rng.integers(6, 12))
        for _ in range(n_txns):
            dst = profiles[int(rng.integers(0, n))]
            if dst.account_id == acct.account_id:
                continue
            amount = round(float(rng.uniform(3_000, 18_000)), 2)
            day = start_day + float(rng.uniform(0, 1.0))
            rows.append(
                {
                    "sender": acct.account_id,
                    "receiver": dst.account_id,
                    "amount": amount,
                    "ts_hours": _timestamp(rng, day, float(rng.uniform(0, 24))),
                    "is_laundering": 1,
                    "typology": "dormant_burst",
                }
            )
    return rows


def generate_dataset(
    seed: int = 42,
    n_accounts: int = 420,
    n_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(accounts_df, transactions_df)``.

    ``transactions_df`` columns:
        txn_id, sender, receiver, amount, ts_hours, hour, day,
        is_laundering, typology
    """
    rng = np.random.default_rng(seed)
    profiles = _make_accounts(rng, n_accounts)

    # Mark ~6% of accounts dormant (no background activity) — some of
    # these are later used for the dormant-burst typology.
    for p in profiles:
        if rng.random() < 0.06:
            p.dormant = True

    rows: list[dict] = []
    rows += _normal_traffic(rng, profiles, n_days)
    rows += _inject_structuring(rng, profiles, n_days, n_cases=8)
    rows += _inject_mule_fan_in(rng, profiles, n_days, n_cases=6)
    rows += _inject_layering_chain(rng, profiles, n_days, n_cases=6)
    rows += _inject_dormant_burst(rng, profiles, n_days, n_cases=5)

    txns = pd.DataFrame(rows)
    txns = txns.sort_values("ts_hours").reset_index(drop=True)
    txns.insert(0, "txn_id", [f"TXN{i:06d}" for i in range(len(txns))])
    txns["hour"] = txns["ts_hours"] % 24
    txns["day"] = (txns["ts_hours"] // 24).astype(int)

    accounts = pd.DataFrame(
        {
            "account_id": [p.account_id for p in profiles],
            "kind": [p.kind for p in profiles],
            "country": [p.country for p in profiles],
            "high_risk_country": [p.country in HIGH_RISK_COUNTRIES for p in profiles],
            "dormant_profile": [p.dormant for p in profiles],
            "peak_hour": [p.peak_hour for p in profiles],
        }
    )
    return accounts, txns
