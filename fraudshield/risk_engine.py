"""Deterministic, explainable risk classification for FraudShield alerts.

This module is rule-based and does not call any language model. Every finding
cites evidence IDs from the dataset. Findings are either observations (facts in
the data, some of which carry risk weight) or hypotheses (explanations that the
signals justify investigating but do not establish).

Priority is a triage aid. The engine never blocks, releases or restricts a
payment or account; the analyst decides under bank policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

HIGH_PRIORITY_SCORE = 60
MEDIUM_PRIORITY_SCORE = 30
HIGH_VALUE_TRANSFER_AUD = 2000.0
RAPID_TRANSFER_GAP = pd.Timedelta(minutes=15)
RECENT_BENEFICIARY_AGE = pd.Timedelta(days=7)
ABOVE_HISTORY_MULTIPLIER = 3.0

WEIGHTS = {
    "untrusted_device_login": 25,
    "recent_beneficiary_transfer": 25,
    "high_value_transfers": 20,
    "rapid_transfers": 15,
    "above_history_transfer": 10,
    "foreign_activity_without_notice": 10,
}
TRANSFER_RULES = {
    "recent_beneficiary_transfer",
    "high_value_transfers",
    "rapid_transfers",
    "above_history_transfer",
}
BASE_LIMITATION = (
    "Synthetic data only. Signals indicate risk and do not establish fraud; "
    "the analyst decides under bank policy."
)


@dataclass(frozen=True)
class Finding:
    rule: str
    text: str
    evidence_ids: tuple[str, ...]
    weight: int = 0


@dataclass
class RiskAssessment:
    alert_id: str
    customer_id: str
    score: int
    priority: str
    observations: list[Finding] = field(default_factory=list)
    hypotheses: list[Finding] = field(default_factory=list)
    transfers_for_verification: tuple[str, ...] = ()
    recommended_action: str = ""
    limitations: list[str] = field(default_factory=list)

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        ids: set[str] = set()
        for finding in [*self.observations, *self.hypotheses]:
            ids.update(finding.evidence_ids)
        return tuple(sorted(ids))

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "customer_id": self.customer_id,
            "priority": self.priority,
            "score": self.score,
            "observations": [asdict(f) for f in self.observations],
            "hypotheses": [asdict(f) for f in self.hypotheses],
            "transfers_for_verification": list(self.transfers_for_verification),
            "recommended_action": self.recommended_action,
            "limitations": list(self.limitations),
            "evidence_ids": list(self.evidence_ids),
        }


def _ids(df: pd.DataFrame, column: str) -> tuple[str, ...]:
    return tuple(str(v) for v in df[column].tolist())


def _priority(score: int) -> str:
    if score >= HIGH_PRIORITY_SCORE:
        return "High"
    if score >= MEDIUM_PRIORITY_SCORE:
        return "Medium"
    return "Low"


def assess_alert(alert, tables: dict[str, pd.DataFrame]) -> RiskAssessment:
    """Classify one alert using only the data inside its review window and the customer's history."""
    cid = alert["customer_id"]
    start, end = alert["window_start"], alert["window_end"]

    customers = tables["customers"]
    customer = customers.loc[customers.customer_id == cid].iloc[0]

    devices = tables["devices"]
    dev = devices[devices.customer_id == cid]
    trusted = set(dev.loc[dev.is_trusted, "device_id"])

    txns = tables["transactions"]
    txns = txns[txns.customer_id == cid]
    win = txns[(txns.occurred_at >= start) & (txns.occurred_at <= end)].sort_values("occurred_at")
    hist = txns[txns.occurred_at < start]
    transfers = win[win.txn_type == "transfer"]
    purchases = win[win.txn_type == "purchase"]
    hist_transfers = hist[hist.txn_type == "transfer"]

    events = tables["device_events"]
    events = events[events.customer_id == cid]
    win_events = events[(events.occurred_at >= start) & (events.occurred_at <= end)]
    logins = win_events[win_events.event_type == "login"]

    beneficiaries = tables["beneficiaries"]
    beneficiaries = beneficiaries[beneficiaries.customer_id == cid].set_index("beneficiary_id")

    alerts = tables["alerts"]
    prior_alerts = alerts[(alerts.customer_id == cid) & (alerts.created_at < start)]

    observations: list[Finding] = []
    hypotheses: list[Finding] = []
    limitations: list[str] = [BASE_LIMITATION]

    # 1. Device trust: logins in the window from devices not on the trusted list.
    untrusted = logins[~logins.device_id.isin(trusted)]
    if logins.empty:
        limitations.append("No login events fall in the review window, so device signals were not assessed.")
    elif untrusted.empty:
        observations.append(Finding(
            "trusted_device_logins",
            f"All {len(logins)} login(s) in the window came from trusted devices.",
            _ids(logins, "event_id"),
        ))
    else:
        devices_seen = ", ".join(sorted(set(untrusted.device_id)))
        observations.append(Finding(
            "untrusted_device_login",
            f"{len(untrusted)} login(s) from device(s) not on the trusted list ({devices_seen}), "
            f"first at {untrusted.occurred_at.min():%H:%M}.",
            _ids(untrusted, "event_id"),
            WEIGHTS["untrusted_device_login"],
        ))

    # 2. Transfers to a payee registered shortly before the transfer.
    recent = []
    for _, tx in transfers.iterrows():
        if tx.beneficiary_id not in beneficiaries.index:
            limitations.append(f"Payee for {tx.txn_id} is not in the beneficiary list, so its recency was not assessed.")
            continue
        ben = beneficiaries.loc[tx.beneficiary_id]
        age = tx.occurred_at - ben.created_at
        if pd.Timedelta(0) <= age <= RECENT_BENEFICIARY_AGE:
            recent.append((tx, ben, age))
    if recent:
        parts, evidence = [], []
        for tx, ben, age in recent:
            minutes = int(age.total_seconds() // 60)
            parts.append(f"{tx.txn_id} pays {tx.beneficiary_id}, registered {minutes} minute(s) earlier")
            evidence.extend([tx.txn_id, tx.beneficiary_id])
            if ben.registration_event_id:
                evidence.append(ben.registration_event_id)
        observations.append(Finding(
            "recent_beneficiary_transfer",
            f"{len(recent)} transfer(s) to a payee registered within 7 days: " + "; ".join(parts) + ".",
            tuple(dict.fromkeys(evidence)),
            WEIGHTS["recent_beneficiary_transfer"],
        ))

    # 3. Total value of transfers in the window.
    total = float(transfers.amount_aud.sum())
    if not transfers.empty and total >= HIGH_VALUE_TRANSFER_AUD:
        observations.append(Finding(
            "high_value_transfers",
            f"Transfers in the window total AUD {total:,.2f}, at or above the "
            f"AUD {HIGH_VALUE_TRANSFER_AUD:,.0f} review threshold.",
            _ids(transfers, "txn_id"),
            WEIGHTS["high_value_transfers"],
        ))

    # 4. Transfers made in quick succession.
    ordered = list(transfers.itertuples())
    rapid_ids: set[str] = set()
    for first, second in zip(ordered, ordered[1:]):
        if second.occurred_at - first.occurred_at <= RAPID_TRANSFER_GAP:
            rapid_ids.update([first.txn_id, second.txn_id])
    if rapid_ids:
        observations.append(Finding(
            "rapid_transfers",
            f"{len(rapid_ids)} transfers were made less than 15 minutes apart.",
            tuple(t.txn_id for t in ordered if t.txn_id in rapid_ids),
            WEIGHTS["rapid_transfers"],
        ))

    # 5. Transfers far above the customer's own history.
    if hist_transfers.empty:
        limitations.append("No earlier transfer history, so the above-history check was skipped.")
    elif not transfers.empty:
        baseline = float(hist_transfers.amount_aud.max())
        over = transfers[transfers.amount_aud > ABOVE_HISTORY_MULTIPLIER * baseline]
        if not over.empty:
            observations.append(Finding(
                "above_history_transfer",
                f"{len(over)} transfer(s) exceed {ABOVE_HISTORY_MULTIPLIER:.0f} times the largest "
                f"earlier transfer (AUD {baseline:,.2f}).",
                _ids(over, "txn_id"),
                WEIGHTS["above_history_transfer"],
            ))

    # 6. Location: foreign activity, either covered by a travel notice or not.
    unexpected_location = False
    if not win.empty:
        foreign = win[win.country != customer.home_country]
        if foreign.empty:
            observations.append(Finding(
                "home_country_activity",
                f"All {len(win)} transaction(s) in the window are in {customer.home_country}.",
                _ids(win, "txn_id"),
            ))
        else:
            notice_country = customer.travel_notice_country
            notice_start, notice_end = customer.travel_notice_start, customer.travel_notice_end
            covered = foreign[
                (foreign.country == notice_country)
                & (foreign.occurred_at >= notice_start)
                & (foreign.occurred_at <= notice_end)
            ]
            uncovered = foreign.drop(covered.index)
            if not covered.empty:
                observations.append(Finding(
                    "travel_notice_covers_activity",
                    f"Activity in {notice_country} is covered by the travel notice on file "
                    f"({notice_start:%d %b} to {notice_end:%d %b}).",
                    _ids(covered, "txn_id"),
                ))
            if not uncovered.empty:
                unexpected_location = True
                observations.append(Finding(
                    "foreign_activity_without_notice",
                    f"{len(uncovered)} transaction(s) in "
                    f"{', '.join(sorted(set(uncovered.country)))} with no travel notice covering them.",
                    _ids(uncovered, "txn_id"),
                    WEIGHTS["foreign_activity_without_notice"],
                ))

    # 7. Purchases that match the customer's history (context only, no weight).
    known_categories = set(hist[hist.txn_type == "purchase"].category)
    matched = purchases[purchases.category.isin(known_categories)]
    if not matched.empty:
        observations.append(Finding(
            "consistent_with_history",
            f"{len(matched)} purchase(s) use categories seen in the customer's history.",
            _ids(matched, "txn_id"),
        ))

    # 8. Prior alerts on the same customer (context only, no weight).
    if not prior_alerts.empty:
        observations.append(Finding(
            "prior_alerts",
            f"{len(prior_alerts)} earlier alert(s) on this customer's record.",
            _ids(prior_alerts, "alert_id"),
        ))

    score = min(100, sum(f.weight for f in observations))
    priority = _priority(score)

    # Hypotheses: explanations the signals justify checking. None is established here.
    def contributing(rules: set[str]) -> tuple[str, ...]:
        ids: set[str] = set()
        for f in observations:
            if f.rule in rules:
                ids.update(f.evidence_ids)
        return tuple(sorted(ids))

    device_signal = any(f.rule == "untrusted_device_login" for f in observations)
    transfer_signal = any(f.rule in TRANSFER_RULES for f in observations)
    if device_signal and transfer_signal:
        hypotheses.append(Finding(
            "hypothesis_account_takeover",
            "Possible account takeover: activity from an untrusted device followed by transfers. "
            "The signals justify investigation but do not establish fraud.",
            contributing({"untrusted_device_login"} | TRANSFER_RULES),
        ))
    elif transfer_signal:
        hypotheses.append(Finding(
            "hypothesis_unauthorised_transfer",
            "Transfers may not have been authorised by the customer. This is not established "
            "and needs verification.",
            contributing(TRANSFER_RULES),
        ))
    elif unexpected_location:
        hypotheses.append(Finding(
            "hypothesis_unexpected_location",
            "Activity in an unexpected location. It may be travel that was not notified; "
            "confirm with the customer.",
            contributing({"foreign_activity_without_notice"}),
        ))

    transfers_for_verification = _ids(transfers, "txn_id") if transfer_signal else ()

    if priority == "High":
        action = ("Escalate for analyst review and request verification through approved channels "
                  "before any decision. FraudShield does not block or release payments.")
    elif priority == "Medium":
        action = ("Analyst review of the flagged evidence; verify with the customer if the signals "
                  "are not explained.")
    else:
        action = ("No escalation indicated by the rules. The analyst may close with a rationale "
                  "that cites the observations.")
    if transfers_for_verification:
        action += (f" Verify transfer(s) {', '.join(transfers_for_verification)} with the customer "
                   "through an approved channel.")

    return RiskAssessment(
        alert_id=str(alert["alert_id"]),
        customer_id=str(cid),
        score=score,
        priority=priority,
        observations=observations,
        hypotheses=hypotheses,
        transfers_for_verification=transfers_for_verification,
        recommended_action=action,
        limitations=limitations,
    )
