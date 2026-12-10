"""Acceptance tests for risk priority, using the seeded synthetic dataset."""
from pathlib import Path

import pytest

from fraudshield.alert_queue import prioritised_queue
from fraudshield.dataset import load_dataset, save_dataset
from fraudshield.risk_engine import assess_alert
from fraudshield.synthetic import generate_dataset

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "fraudshield"


@pytest.fixture(scope="session")
def tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    save_dataset(generate_dataset(), out)
    return load_dataset(out)


def _assess(tables, alert_id):
    alerts = tables["alerts"]
    return assess_alert(alerts[alerts.alert_id == alert_id].iloc[0], tables)


def test_routine_purchase_is_low_priority_without_escalation(tables):
    a = _assess(tables, "FRD-2026-00129")
    assert a.priority == "Low"
    assert a.score == 0
    assert a.hypotheses == []
    assert a.transfers_for_verification == ()
    assert "No escalation indicated" in a.recommended_action


def test_account_takeover_pattern_is_high_priority_with_evidence(tables):
    a = _assess(tables, "FRD-2026-00128")
    assert a.priority == "High"
    assert a.score >= 60
    assert [h.rule for h in a.hypotheses] == ["hypothesis_account_takeover"]
    for evidence in ["EV-002", "EV-003", "TX-001", "TX-004", "TX-005"]:
        assert evidence in a.evidence_ids
    # Observations are facts with weights; the hypothesis is kept separate and carries no weight.
    assert all(f.rule != "hypothesis_account_takeover" for f in a.observations)
    assert all(f.weight == 0 for f in a.hypotheses)


def test_suspicious_transfers_are_flagged_for_verification(tables):
    a = _assess(tables, "FRD-2026-00128")
    assert a.transfers_for_verification == ("TX-004", "TX-005")
    assert "Verify transfer(s) TX-004, TX-005" in a.recommended_action
    assert "does not block or release payments" in a.recommended_action


def test_legitimate_travel_under_notice_is_not_escalated(tables):
    a = _assess(tables, "FRD-2026-00130")
    assert a.priority == "Low"
    assert a.hypotheses == []
    covered = [f for f in a.observations if f.rule == "travel_notice_covers_activity"]
    assert covered and covered[0].evidence_ids == ("TX-201",)
    assert covered[0].weight == 0


def test_queue_orders_high_priority_first(tables):
    queue = prioritised_queue(tables)
    assert queue[0].alert_id == "FRD-2026-00128"
    ranks = {"High": 0, "Medium": 1, "Low": 2}
    keys = [ranks[a.priority] for a in queue]
    assert keys == sorted(keys)
    assert sum(a.priority == "High" for a in queue) == 1
    assert {a.alert_id for a in queue} == {"FRD-2026-00128", "FRD-2026-00129", "FRD-2026-00130",
                                           "FRD-2026-00131", "FRD-2026-00132", "FRD-2026-00133",
                                           "FRD-2026-00134"}


def test_missing_device_evidence_is_reported_not_assumed(tables, tmp_path):
    mutated = {k: v.copy() for k, v in tables.items()}
    events = mutated["device_events"]
    mutated["device_events"] = events[events.customer_id != "CUST-SYN-0002"]
    a = assess_alert(mutated["alerts"][mutated["alerts"].alert_id == "FRD-2026-00129"].iloc[0], mutated)
    assert any("device signals were not assessed" in item for item in a.limitations)
    assert a.priority == "Low"


def test_risk_engine_does_not_call_a_model():
    source = (SRC / "risk_engine.py").read_text()
    for forbidden in ("anthropic", "openai", "bedrock", "requests", "httpx"):
        assert forbidden not in source.lower()
