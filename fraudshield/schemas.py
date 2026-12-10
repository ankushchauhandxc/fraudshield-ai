"""Table schemas and validation for the synthetic FraudShield dataset.

Only synthetic identifiers pass validation: customer IDs must use the
CUST-SYN prefix and account references must already be masked. Validation runs
on the raw CSV text before any type conversion, so a malformed file fails loudly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
MAX_ERRORS_PER_TABLE = 25

CUSTOMER_ID = r"CUST-SYN-\d{4}"
DEVICE_ID = r"DEV-\d{4}"
TXN_ID = r"TX-\d{3,}"
EVENT_ID = r"EV-\d{3,}"
BENEFICIARY_ID = r"BEN-\d{4}"
ALERT_ID = r"FRD-2026-\d{5}"
COUNTRY = r"[A-Z]{2}"
MASKED_ACCOUNT = r"\*{4}\d{4}"


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # id | text | amount | datetime | bool | enum | country
    nullable: bool = False
    pattern: str | None = None
    allowed: tuple[str, ...] = ()


def _c(name, kind, nullable=False, pattern=None, allowed=()):
    return Column(name, kind, nullable, pattern, tuple(allowed))


# The first column of each table is its primary key.
TABLE_SPECS: dict[str, tuple[Column, ...]] = {
    "customers": (
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("home_city", "text"),
        _c("home_country", "country", pattern=COUNTRY),
        _c("travel_notice_country", "country", nullable=True, pattern=COUNTRY),
        _c("travel_notice_start", "datetime", nullable=True),
        _c("travel_notice_end", "datetime", nullable=True),
    ),
    "devices": (
        _c("device_id", "id", pattern=DEVICE_ID),
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("first_seen_at", "datetime"),
        _c("is_trusted", "bool"),
    ),
    "transactions": (
        _c("txn_id", "id", pattern=TXN_ID),
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("occurred_at", "datetime"),
        _c("txn_type", "enum", allowed=("purchase", "transfer")),
        _c("amount_aud", "amount"),
        _c("merchant_or_payee", "text"),
        _c("category", "text", nullable=True),
        _c("city", "text"),
        _c("country", "country", pattern=COUNTRY),
        _c("beneficiary_id", "id", nullable=True, pattern=BENEFICIARY_ID),
    ),
    "device_events": (
        _c("event_id", "id", pattern=EVENT_ID),
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("occurred_at", "datetime"),
        _c("event_type", "enum", allowed=("login", "beneficiary_registered")),
        _c("device_id", "id", pattern=DEVICE_ID),
        _c("city", "text"),
        _c("country", "country", pattern=COUNTRY),
    ),
    "beneficiaries": (
        _c("beneficiary_id", "id", pattern=BENEFICIARY_ID),
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("created_at", "datetime"),
        _c("payee_name_masked", "text"),
        _c("account_ref_masked", "text", pattern=MASKED_ACCOUNT),
        _c("registration_event_id", "id", nullable=True, pattern=EVENT_ID),
    ),
    "alerts": (
        _c("alert_id", "id", pattern=ALERT_ID),
        _c("customer_id", "id", pattern=CUSTOMER_ID),
        _c("created_at", "datetime"),
        _c("window_start", "datetime"),
        _c("window_end", "datetime"),
        _c("trigger", "text"),
        _c("status", "enum", allowed=("open", "closed")),
    ),
}


class DatasetValidationError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("Dataset failed validation:\n" + "\n".join(self.errors))


def _check_value(col: Column, raw) -> str | None:
    value = "" if raw is None else str(raw).strip()
    if value == "":
        return None if col.nullable else "required value is blank"
    if col.pattern and not re.fullmatch(col.pattern, value):
        return f"'{value}' does not match {col.pattern}"
    if col.allowed and value not in col.allowed:
        return f"'{value}' is not one of {col.allowed}"
    if col.kind == "datetime":
        try:
            datetime.strptime(value, DATETIME_FORMAT)
        except ValueError:
            return f"'{value}' is not an ISO datetime ({DATETIME_FORMAT})"
    elif col.kind == "amount":
        try:
            if float(value) <= 0:
                return "amount must be greater than 0"
        except ValueError:
            return f"'{value}' is not a number"
    elif col.kind == "bool" and value not in ("true", "false"):
        return "must be true or false"
    return None


def _check_references(raw: dict[str, pd.DataFrame]) -> list[str]:
    errs: list[str] = []
    customer_ids = set(raw["customers"].customer_id)

    for table in ("devices", "transactions", "device_events", "beneficiaries", "alerts"):
        df = raw[table]
        for _, row in df[~df.customer_id.isin(customer_ids)].iterrows():
            errs.append(f"{table}: {row.iloc[0]} references unknown customer {row.customer_id}")

    devices = raw["devices"]
    device_owner = dict(zip(devices.device_id, devices.customer_id))
    events = raw["device_events"]
    event_type = dict(zip(events.event_id, events.event_type))
    for _, ev in events.iterrows():
        if ev.device_id not in device_owner:
            errs.append(f"device_events: {ev.event_id} uses unknown device {ev.device_id}")
        elif device_owner[ev.device_id] != ev.customer_id:
            errs.append(f"device_events: {ev.event_id} device {ev.device_id} belongs to another customer")

    beneficiaries = raw["beneficiaries"]
    beneficiary_owner = dict(zip(beneficiaries.beneficiary_id, beneficiaries.customer_id))
    for _, ben in beneficiaries.iterrows():
        reg = ben.registration_event_id
        if reg and event_type.get(reg) != "beneficiary_registered":
            errs.append(f"beneficiaries: {ben.beneficiary_id} registration event {reg} is missing or not a registration")

    for _, tx in raw["transactions"].iterrows():
        if tx.txn_type == "transfer":
            if tx.beneficiary_id not in beneficiary_owner:
                errs.append(f"transactions: transfer {tx.txn_id} has no known beneficiary")
            elif beneficiary_owner[tx.beneficiary_id] != tx.customer_id:
                errs.append(f"transactions: transfer {tx.txn_id} pays a beneficiary of another customer")
        elif tx.beneficiary_id:
            errs.append(f"transactions: purchase {tx.txn_id} must not reference a beneficiary")

    for i, row in raw["alerts"].iterrows():
        start = pd.to_datetime(row.window_start, format=DATETIME_FORMAT)
        end = pd.to_datetime(row.window_end, format=DATETIME_FORMAT)
        if start >= end:
            errs.append(f"alerts: {row.alert_id} window_start must be before window_end")

    for _, cust in raw["customers"].iterrows():
        if cust.travel_notice_start and cust.travel_notice_end:
            s = pd.to_datetime(cust.travel_notice_start, format=DATETIME_FORMAT)
            e = pd.to_datetime(cust.travel_notice_end, format=DATETIME_FORMAT)
            if s > e:
                errs.append(f"customers: {cust.customer_id} travel notice ends before it starts")
    return errs


def validate_raw(raw: dict[str, pd.DataFrame]) -> list[str]:
    """Return a list of validation errors. An empty list means the dataset is valid."""
    errors: list[str] = []
    for table, cols in TABLE_SPECS.items():
        if table not in raw:
            errors.append(f"{table}: table is missing")
            continue
        df = raw[table]
        expected = [c.name for c in cols]
        if list(df.columns) != expected:
            errors.append(f"{table}: columns {list(df.columns)} do not match {expected}")
            continue
        table_errors: list[str] = []
        for col in cols:
            for line_no, value in enumerate(df[col.name], start=2):
                msg = _check_value(col, value)
                if msg:
                    table_errors.append(f"{table} line {line_no}, {col.name}: {msg}")
        pk = df[cols[0].name]
        for dup in pk[pk.duplicated()].unique():
            table_errors.append(f"{table}: duplicate {cols[0].name} {dup}")
        errors.extend(table_errors[:MAX_ERRORS_PER_TABLE])

    if not errors:
        errors.extend(_check_references(raw))
    return errors
