# FraudShield Phase 1: synthetic data, alert queue, explainable risk

Synthetic data only. No live banking integration, no payment execution, no
automated account restrictions, no real customer identifiers or credentials.
The risk engine is deterministic and does not call any language model.

## Run it

From this folder:

```bash
pip install -r requirements.txt
python -m fraudshield generate        # writes and validates data/*.csv
python -m fraudshield queue           # open alerts, High first
python -m fraudshield investigate FRD-2026-00128
python -m pytest                      # acceptance tests
```

## What is here

- `fraudshield/schemas.py`: column specs and validation. Checks types, IDs,
  enums, primary keys, cross-table references, the `CUST-SYN` prefix and masked
  account references.
- `fraudshield/synthetic.py`: seeded generator (fixed seed). Three named cases
  plus background customers.
- `fraudshield/dataset.py`: read raw CSV, validate, then convert types.
- `fraudshield/risk_engine.py`: rules, weights, priority, hypotheses, actions.
- `fraudshield/alert_queue.py`: prioritised queue of open alerts.
- `fraudshield/cli.py`: command line entry point.
- `data/`: generated CSVs (customers, devices, transactions, device_events,
  beneficiaries, alerts).
- `tests/`: dataset validation tests and risk priority acceptance tests.

## Seeded cases

| Customer | Alert | Case | Expected |
|---|---|---|---|
| CUST-SYN-7821 | FRD-2026-00128 | Proposal demo: grocery TX-001, login EV-002 from new device, new payee EV-003 / BEN-0001, transfers TX-004 ($4,950) and TX-005 ($4,000) | High (score 95), possible account takeover, TX-004 and TX-005 flagged for verification |
| CUST-SYN-0002 | FRD-2026-00129 | Routine grocery purchase on a trusted device | Low (score 0), no hypothesis |
| CUST-SYN-0003 | FRD-2026-00130 | Purchase in Denpasar under a travel notice, trusted device | Low (score 0), no hypothesis; travel notice recorded as an observation |

## Risk rules

Each observation carries a weight (`WEIGHTS` in `risk_engine.py`). Score is the
capped sum. Thresholds: High at 60 or more, Medium at 30 or more, otherwise Low.

- Untrusted device login in the window: 25
- Transfer to a payee registered within 7 days: 25
- Transfers in the window total AUD 2,000 or more: 20
- Two transfers less than 15 minutes apart: 15
- Transfer more than 3 times the largest earlier transfer: 10
- Foreign activity with no covering travel notice: 10

Context-only observations (weight 0): trusted-device logins, home-country
activity, purchases matching history, travel notices covering foreign activity,
and prior alerts.

Each finding has evidence IDs (TX-, EV-, BEN-, FRD- prefixes). Observations are
facts. Hypotheses (for example `hypothesis_account_takeover`) are explanations
that the signals justify checking; they are labelled "not established" and
carry no weight.

## Thresholds are illustrative

All thresholds and weights are first-draft values chosen to make the seeded
cases behave as the proposal expects. They are not calibrated against any bank
data.
