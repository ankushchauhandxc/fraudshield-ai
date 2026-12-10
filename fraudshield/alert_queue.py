"""Prioritised alert queue built from deterministic risk assessments."""
from __future__ import annotations

import pandas as pd

from .risk_engine import RiskAssessment, assess_alert

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def prioritised_queue(tables: dict[str, pd.DataFrame]) -> list[RiskAssessment]:
    """Assess every open alert and order High before Medium before Low, then by score."""
    alerts = tables["alerts"]
    open_alerts = alerts[alerts.status == "open"]
    assessments = [assess_alert(row, tables) for _, row in open_alerts.iterrows()]
    return sorted(assessments, key=lambda a: (PRIORITY_ORDER[a.priority], -a.score, a.alert_id))


QUEUE_COLUMNS = [
    "alert_id", "customer_id", "priority", "score",
    "hypothesis", "transfers_to_verify", "evidence_ids",
]


def queue_frame(assessments: list[RiskAssessment]) -> pd.DataFrame:
    rows = [
        {
            "alert_id": a.alert_id,
            "customer_id": a.customer_id,
            "priority": a.priority,
            "score": a.score,
            "hypothesis": a.hypotheses[0].rule if a.hypotheses else "",
            "transfers_to_verify": len(a.transfers_for_verification),
            "evidence_ids": ", ".join(a.evidence_ids),
        }
        for a in assessments
    ]
    return pd.DataFrame(rows, columns=QUEUE_COLUMNS)
