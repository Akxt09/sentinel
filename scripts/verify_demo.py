"""Post-deploy smoke check: exercises the full demo flow over HTTP.

    python scripts/verify_demo.py [base_url]

Useful locally and against a live deployment.
"""

from __future__ import annotations

import sys

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

health = httpx.get(f"{base}/api/health", timeout=120).json()
print("health:", health)
assert health["status"] == "ok"

alerts = httpx.get(f"{base}/api/alerts", timeout=60).json()
print("alerts:", len(alerts))
assert alerts

seen: dict[str, str] = {}
for a in alerts:
    seen.setdefault(a["typology_hypothesis"], a["alert_id"])
print("typologies in queue:", sorted(seen))

for typ, aid in seen.items():
    inv = httpx.post(f"{base}/api/alerts/{aid}/investigate", timeout=180).json()
    cr = inv["critic_report"]
    print(
        f"  {typ:16} {aid}: status={inv['status']:15} critic={cr['passed']} "
        f"citations={cr['n_citations']} unsupported={len(cr['unsupported_numbers'])}"
    )
    assert inv["status"] == "pending_review"
    assert cr["passed"] is True

inv_id = "INV-" + next(iter(seen.values()))
final = httpx.post(
    f"{base}/api/investigations/{inv_id}/decision",
    json={"action": "dismiss", "note": "verify_demo", "analyst": "qa"},
    timeout=60,
).json()
print("decision flow:", final["status"])
assert final["status"] == "closed"

metrics = httpx.get(f"{base}/api/metrics", timeout=60).json()
print("combined AUC:", metrics["detection"]["combined"]["roc_auc"],
      "| eval present:", metrics["eval"] is not None)

for path in ("/", "/styles.css", "/app.js"):
    r = httpx.get(f"{base}{path}", timeout=60)
    print(f"static {path}: {r.status_code} ({len(r.content)} bytes)")
    assert r.status_code == 200

print("\nALL CHECKS PASSED")
