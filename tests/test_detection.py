import numpy as np

from sentinel.detection.features import FEATURE_COLUMNS


def test_features_have_no_nans(detection):
    assert not detection.txns[FEATURE_COLUMNS].isna().any().any()


def test_scores_are_normalized(detection):
    for col in ("tabular_score", "graph_score", "risk_score"):
        s = detection.txns[col]
        assert s.between(0, 1).all(), col


def test_detector_beats_random(detection):
    assert detection.metrics["combined"]["roc_auc"] > 0.80


def test_graph_layer_improves_recall(detection):
    m = detection.metrics
    assert m["combined"]["recall"] >= m["tabular_only"]["recall"]


def test_alerts_have_reasons_and_hypotheses(detection):
    assert len(detection.alerts) > 0
    for alert in detection.alerts:
        assert alert["reasons"], alert["alert_id"]
        assert alert["typology_hypothesis"]
        assert 0 <= alert["risk_score"] <= 1


def test_alert_explanations_are_finite(detection):
    for alert in detection.alerts:
        for fc in alert["feature_contributions"]:
            assert np.isfinite(fc["z_score"])
