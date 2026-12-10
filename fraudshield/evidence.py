"""Build the minimal, masked evidence pack the AI investigator may see.

Data minimisation: only records inside the alert's review window, plus records
the risk engine cited, are included. Customer identifiers are masked, free-text
fields are screened as untrusted, and fields the model does not need (home
city, device identifiers, account references) are left out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .risk_engine import RiskAssessment
from .untrusted import InjectionFlag, screen


def mask_customer_id(customer_id: str) -> str:
    """CUST-SYN-7821 -> CUST-XXXX-7821 (the format used in the proposal)."""
    return f"CUST-XXXX-{str(customer_id)[-4:]}"


@dataclass
class EvidencePack:
    alert: dict
    customer: dict
    transactions: list[dict] = field(default_factory=list)
    device_events: list[dict] = field(default_factory=list)
    beneficiaries: list[dict] = field(default_factory=list)
    prior_alerts: list[dict] = field(default_factory=list)
    injection_flags: list[InjectionFlag] = field(default_factory=list)

    @property
    def evidence_ids(self) -> frozenset[str]:
        ids = {self.alert["alert_id"]}
        ids.update(t["txn_id"] for t in self.transactions)
        ids.update(e["event_id"] for e in self.device_events)
        ids.update(b["beneficiary_id"] for b in self.beneficiaries)
        ids.update(a["alert_id"] for a in self.prior_alerts)
        return frozenset(ids)

    @property
    def amounts(self) -> set[float]:
        """Amounts the model can legitimately mention: each transaction and window totals."""
        values = {round(t["amount_aud"], 2) for t in self.transactions}
        in_window = [t for t in self.transactions if t["in_review_window"]]
        transfers = [t["amount_aud"] for t in in_window if t["txn_type"] == "transfer"]
        if transfers:
            values.add(round(sum(transfers), 2))
        if in_window:
            values.add(round(sum(t["amount_aud"] for t in in_window), 2))
        return values

    def to_prompt_dict(self) -> dict:
        return {
            "alert": self.alert,
            "customer": self.customer,
            "transactions": self.transactions,
            "device_events": self.device_events,
            "beneficiaries": self.beneficiaries,
            "prior_alerts": self.prior_alerts,
        }


def _ts(value) -> str:
    return "" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M")


def build_evidence_pack(alert, tables: dict[str, pd.DataFrame], assessment: RiskAssessment) -> EvidencePack:
    cid = alert["customer_id"]
    start, end = alert["window_start"], alert["window_end"]
    cited = set(assessment.evidence_ids)
    flags: list[InjectionFlag] = []

    def text(value, source: str) -> str:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return ""
        clean, flag = screen(str(value), source)
        if flag:
            flags.append(flag)
        return clean

    customers = tables["customers"]
    cust = customers.loc[customers.customer_id == cid].iloc[0]
    has_notice = bool(cust.travel_notice_country) and not pd.isna(cust.travel_notice_start)
    customer = {
        "customer_ref": mask_customer_id(cid),
        "home_country": cust.home_country,
        "travel_notice": (
            {"country": cust.travel_notice_country, "start": _ts(cust.travel_notice_start),
             "end": _ts(cust.travel_notice_end)} if has_notice else None
        ),
    }

    trusted = set(tables["devices"].loc[
        (tables["devices"].customer_id == cid) & tables["devices"].is_trusted, "device_id"])

    txns = tables["transactions"]
    txns = txns[txns.customer_id == cid]
    in_win = (txns.occurred_at >= start) & (txns.occurred_at <= end)
    selected = txns[in_win | txns.txn_id.isin(cited)].sort_values("occurred_at")
    transactions = [
        {
            "txn_id": t.txn_id,
            "occurred_at": _ts(t.occurred_at),
            "in_review_window": bool(start <= t.occurred_at <= end),
            "txn_type": t.txn_type,
            "amount_aud": float(t.amount_aud),
            "description": text(t.merchant_or_payee, f"transaction {t.txn_id} description"),
            "category": t.category or None,
            "city": text(t.city, f"transaction {t.txn_id} city"),
            "country": t.country,
            "beneficiary_id": t.beneficiary_id or None,
        }
        for t in selected.itertuples()
    ]

    events = tables["device_events"]
    events = events[events.customer_id == cid]
    ev_win = (events.occurred_at >= start) & (events.occurred_at <= end)
    device_events = [
        {
            "event_id": e.event_id,
            "occurred_at": _ts(e.occurred_at),
            "event_type": e.event_type,
            "device_trusted": e.device_id in trusted,
            "city": text(e.city, f"device event {e.event_id} city"),
            "country": e.country,
        }
        for e in events[ev_win | events.event_id.isin(cited)].sort_values("occurred_at").itertuples()
    ]

    used_bens = {t["beneficiary_id"] for t in transactions if t["beneficiary_id"]} | {
        i for i in cited if i.startswith("BEN-")}
    bens = tables["beneficiaries"]
    beneficiaries = [
        {
            "beneficiary_id": b.beneficiary_id,
            "created_at": _ts(b.created_at),
            "payee_name_masked": text(b.payee_name_masked, f"beneficiary {b.beneficiary_id} payee name"),
            "registration_event_id": b.registration_event_id or None,
        }
        for b in bens[(bens.customer_id == cid) & bens.beneficiary_id.isin(used_bens)].itertuples()
    ]

    alerts = tables["alerts"]
    prior = alerts[(alerts.customer_id == cid) & (alerts.created_at < start)]
    prior_alerts = [
        {"alert_id": a.alert_id, "created_at": _ts(a.created_at), "status": a.status}
        for a in prior.itertuples()
    ]

    alert_dict = {
        "alert_id": str(alert["alert_id"]),
        "created_at": _ts(alert["created_at"]),
        "window_start": _ts(start),
        "window_end": _ts(end),
        "trigger": text(alert["trigger"], f"alert {alert['alert_id']} trigger"),
    }
    return EvidencePack(alert_dict, customer, transactions, device_events, beneficiaries, prior_alerts, flags)
