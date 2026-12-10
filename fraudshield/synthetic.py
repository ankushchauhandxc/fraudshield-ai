"""Deterministic synthetic data for FraudShield Phase 1.

Everything here is fictitious. Names are masked, account references are masked
and no credentials are generated.

Seeded cases (IDs follow the proposal where it gives them):
  CUST-SYN-7821  account takeover pattern, alert FRD-2026-00128 (demo scenario)
  CUST-SYN-0002  routine grocery purchase, alert FRD-2026-00129
  CUST-SYN-0003  legitimate purchase abroad under a travel notice, alert FRD-2026-00130
Background customers CUST-SYN-0100 to CUST-SYN-0103 add history and quiet alerts.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

import pandas as pd

from .dataset import save_dataset
from .schemas import TABLE_SPECS

SEED = 20261209
ALERT_DAY = "2026-12-09"
CATEGORY_MERCHANTS = {
    "groceries": ("Corner Grocer", "FreshMart Local"),
    "fuel": ("Roadside Fuel",),
    "dining": ("Bistro Nine", "Harbour Cafe"),
    "transport": ("City Transit Top-up",),
}


def _at(hhmm: str, day: str = ALERT_DAY) -> str:
    return f"{day}T{hhmm}:00"


class Builder:
    def __init__(self, seed: int = SEED):
        self.rng = random.Random(seed)
        self.rows: dict[str, list[dict]] = {name: [] for name in TABLE_SPECS}
        self._counters = {"TX": 1000, "EV": 5000}

    def next_id(self, prefix: str) -> str:
        n = self._counters[prefix]
        self._counters[prefix] += 1
        return f"{prefix}-{n:04d}"

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            name: pd.DataFrame(self.rows[name], columns=[c.name for c in cols])
            for name, cols in TABLE_SPECS.items()
        }

    # --- record writers -------------------------------------------------
    def customer(self, cid, city, country, notice_country="", notice_start="", notice_end=""):
        self.rows["customers"].append(dict(
            customer_id=cid, home_city=city, home_country=country,
            travel_notice_country=notice_country,
            travel_notice_start=notice_start, travel_notice_end=notice_end,
        ))

    def device(self, device_id, cid, first_seen, trusted: bool):
        self.rows["devices"].append(dict(
            device_id=device_id, customer_id=cid, first_seen_at=first_seen,
            is_trusted="true" if trusted else "false",
        ))

    def event(self, event_id, cid, when, event_type, device_id, city, country):
        self.rows["device_events"].append(dict(
            event_id=event_id, customer_id=cid, occurred_at=when, event_type=event_type,
            device_id=device_id, city=city, country=country,
        ))

    def beneficiary(self, bid, cid, created, payee, account_masked, registration_event=""):
        self.rows["beneficiaries"].append(dict(
            beneficiary_id=bid, customer_id=cid, created_at=created,
            payee_name_masked=payee, account_ref_masked=account_masked,
            registration_event_id=registration_event,
        ))

    def purchase(self, txn_id, cid, when, amount, merchant, category, city, country):
        self.rows["transactions"].append(dict(
            txn_id=txn_id, customer_id=cid, occurred_at=when, txn_type="purchase",
            amount_aud=round(amount, 2), merchant_or_payee=merchant, category=category,
            city=city, country=country, beneficiary_id="",
        ))

    def transfer(self, txn_id, cid, when, amount, bid, city, country):
        payee = next(r["payee_name_masked"] for r in self.rows["beneficiaries"]
                     if r["beneficiary_id"] == bid)
        self.rows["transactions"].append(dict(
            txn_id=txn_id, customer_id=cid, occurred_at=when, txn_type="transfer",
            amount_aud=round(amount, 2), merchant_or_payee=payee, category="",
            city=city, country=country, beneficiary_id=bid,
        ))

    def alert(self, alert_id, cid, created, start, end, trigger, status="open"):
        self.rows["alerts"].append(dict(
            alert_id=alert_id, customer_id=cid, created_at=created,
            window_start=start, window_end=end, trigger=trigger, status=status,
        ))

    # --- history helpers ------------------------------------------------
    def history_purchases(self, cid, city, country, n, categories):
        base = datetime.strptime(ALERT_DAY, "%Y-%m-%d")
        for _ in range(n):
            day = base - timedelta(days=self.rng.randint(1, 60))
            when = day.replace(hour=self.rng.randint(8, 20), minute=self.rng.randint(0, 59))
            category = self.rng.choice(categories)
            merchant = self.rng.choice(CATEGORY_MERCHANTS[category])
            self.purchase(self.next_id("TX"), cid, when.strftime("%Y-%m-%dT%H:%M:%S"),
                          self.rng.uniform(8, 180), merchant, category, city, country)


def _seed_account_takeover(b: Builder) -> None:
    cid = "CUST-SYN-7821"
    b.customer(cid, "Brisbane", "AU")
    b.device("DEV-0001", cid, "2025-03-14T19:22:00", trusted=True)
    b.device("DEV-0002", cid, _at("09:02"), trusted=False)
    b.beneficiary("BEN-0002", cid, "2026-06-01T10:00:00", "J*** M*****", "****2231")
    b.history_purchases(cid, "Brisbane", "AU", 25, ["groceries", "fuel", "dining"])
    b.transfer(b.next_id("TX"), cid, "2026-10-15T18:30:00", 300.00, "BEN-0002", "Brisbane", "AU")
    b.alert("FRD-2026-00087", cid, "2026-11-02T11:00:00", "2026-11-02T10:00:00",
            "2026-11-02T12:00:00", "Card purchase review", status="closed")

    # Demo scenario from the proposal.
    b.beneficiary("BEN-0001", cid, _at("09:04"), "R**** K****", "****7790", "EV-003")
    b.purchase("TX-001", cid, _at("08:15"), 82.00, "Corner Grocer", "groceries", "Brisbane", "AU")
    b.event("EV-002", cid, _at("09:02"), "login", "DEV-0002", "Sydney", "AU")
    b.event("EV-003", cid, _at("09:04"), "beneficiary_registered", "DEV-0002", "Sydney", "AU")
    b.transfer("TX-004", cid, _at("09:06"), 4950.00, "BEN-0001", "Sydney", "AU")
    b.transfer("TX-005", cid, _at("09:08"), 4000.00, "BEN-0001", "Sydney", "AU")
    b.alert("FRD-2026-00128", cid, _at("09:10"), _at("08:00"), _at("09:30"),
            "Unrecognised device and new payee activity")


def _seed_routine(b: Builder) -> None:
    cid = "CUST-SYN-0002"
    b.customer(cid, "Brisbane", "AU")
    b.device("DEV-0003", cid, "2024-08-01T08:00:00", trusted=True)
    b.history_purchases(cid, "Brisbane", "AU", 25, ["groceries", "fuel"])
    b.event("EV-102", cid, _at("08:10"), "login", "DEV-0003", "Brisbane", "AU")
    b.purchase("TX-101", cid, _at("08:15"), 82.00, "Corner Grocer", "groceries", "Brisbane", "AU")
    b.alert("FRD-2026-00129", cid, _at("08:20"), _at("08:00"), _at("08:30"),
            "Routine card purchase review")


def _seed_travel(b: Builder) -> None:
    cid = "CUST-SYN-0003"
    b.customer(cid, "Sydney", "AU", notice_country="ID",
               notice_start="2026-12-05T00:00:00", notice_end="2026-12-15T23:59:59")
    b.device("DEV-0005", cid, "2025-10-02T09:00:00", trusted=True)
    b.history_purchases(cid, "Sydney", "AU", 25, ["groceries", "dining"])
    b.event("EV-202", cid, _at("12:18"), "login", "DEV-0005", "Denpasar", "ID")
    b.purchase("TX-201", cid, _at("12:20"), 56.40, "Warung Seaside", "dining", "Denpasar", "ID")
    b.alert("FRD-2026-00130", cid, _at("12:25"), _at("12:00"), _at("14:00"),
            "Foreign card purchase")


def _background(b: Builder) -> None:
    cities = [("Brisbane", "AU"), ("Sydney", "AU"), ("Melbourne", "AU"), ("Perth", "AU")]
    for i in range(100, 104):
        cid = f"CUST-SYN-{i:04d}"
        city, country = cities[i % len(cities)]
        device_id = f"DEV-{i:04d}"
        bid = f"BEN-{i:04d}"
        b.customer(cid, city, country)
        b.device(device_id, cid, "2025-01-10T12:00:00", trusted=True)
        b.beneficiary(bid, cid, "2026-02-01T10:00:00", "A**** B****", "****1200")
        b.history_purchases(cid, city, country, 30, ["groceries", "fuel", "dining", "transport"])
        b.transfer(b.next_id("TX"), cid, "2026-03-15T13:00:00", 250.00, bid, city, country)
        ev = b.next_id("EV")
        b.event(ev, cid, _at("10:05"), "login", device_id, city, country)
        b.purchase(b.next_id("TX"), cid, _at("10:20"), b.rng.uniform(10, 90), "Corner Grocer",
                   "groceries", city, country)
        b.alert(f"FRD-2026-{131 + i - 100:05d}", cid, _at("11:00"), _at("10:00"), _at("11:00"),
                "Routine card purchase review")


def generate_dataset(seed: int = SEED) -> dict[str, pd.DataFrame]:
    b = Builder(seed)
    _seed_account_takeover(b)
    _seed_routine(b)
    _seed_travel(b)
    _background(b)
    return b.frames()


def write_dataset(out_dir) -> dict[str, pd.DataFrame]:
    tables = generate_dataset()
    save_dataset(tables, out_dir)
    return tables
