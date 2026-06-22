"""Build all Sentinel artifacts from scratch.

    python scripts/bootstrap.py [--skip-evals]

Generates the synthetic dataset, trains the two-stage detector, builds
the alert queue, and runs the offline evaluation suite. Results land in
``artifacts/``. Fully deterministic for a given seed (see .env).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.api.service import bootstrap  # noqa: E402
from sentinel.config import ARTIFACTS_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-evals", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    bootstrap(ARTIFACTS_DIR, run_evals=not args.skip_evals)

    print("\n=== Detection metrics ===")
    metrics = json.loads((ARTIFACTS_DIR / "detection_metrics.json").read_text())
    for stage in ("tabular_only", "graph_only", "combined"):
        m = metrics[stage]
        print(
            f"{stage:>14}: AUC={m['roc_auc']:.3f}  P={m['precision']:.3f}  "
            f"R={m['recall']:.3f}  F1={m['f1']:.3f}"
        )
    print(f"graph recall lift: +{metrics['graph_recall_lift']:.3f}")

    eval_path = ARTIFACTS_DIR / "eval_results.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())
        print("\n=== Eval suite ===")
        print(f"alert precision        : {ev['alert_queue']['alert_precision']:.3f}")
        print(f"retrieval hit@1 / hit@3: {ev['retrieval']['hit_at_1']:.2f} / "
              f"{ev['retrieval']['hit_at_3']:.2f}")
        ng = ev["narrative_grounding"]
        print(f"critic pass rate       : {ng['critic_pass_rate']:.2f}")
        print(f"citation coverage      : {ng['avg_citation_coverage']:.2f}")
        print(f"unsupported claims     : {ng['total_unsupported_claims']}")
    print(f"\nArtifacts written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
