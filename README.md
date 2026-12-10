# FraudShield: synthetic data, explainable risk and an evidence-grounded AI investigator

Synthetic data only. No live banking integration, no payment execution, no
automated account restrictions, no real customer identifiers or credentials.
The risk engine is deterministic and does not call any language model. The AI
investigator (Phase 2) explains the risk engine's findings using a minimal,
masked evidence pack and mock policy; it only advises and can never authorise
payments or restrict accounts.

## Run it

From this folder:

```bash
pip install -r requirements.txt
python -m fraudshield generate        # writes and validates data/*.csv
python -m fraudshield queue           # open alerts, High first
python -m fraudshield investigate FRD-2026-00128
python -m fraudshield ai-investigate FRD-2026-00128            # AI investigation (falls back to rules)
python -m fraudshield ai-investigate FRD-2026-00128 --offline  # rule-based review only, no model call
python -m fraudshield ai-investigate FRD-2026-00128 --json     # structured report
python -m pytest                      # acceptance tests (no API key needed)
```

### Model access for the AI investigator

Credentials come from the environment only. Never put a key in the repository.

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (or sign in once with `ant auth login` instead) |
| `FRAUDSHIELD_LLM_PROVIDER` | `anthropic` (default), `bedrock`, or `none` to never call a model |
| `FRAUDSHIELD_MODEL` | Model ID. Default `claude-opus-5-5` (`anthropic.claude-opus-5-5` on Bedrock) |
| `FRAUDSHIELD_EFFORT` | `low`, `medium`, `high` (default), `xhigh` or `max` |
| `FRAUDSHIELD_SERVER_FALLBACKS` | `1` (default) lets the Claude API retry a declined request on a fallback model; `0` turns that off |
| `AWS_REGION` + AWS credentials | Required for `bedrock` |

With no credentials, or if the model is unreachable, declines, or returns output
that fails validation, the command prints the rule-based review and states the
limitation.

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
- `fraudshield/evidence.py`: minimal, masked evidence pack for the model
  (review-window records plus records the rules cited; customer ID masked as
  `CUST-XXXX-7821`; no account references or device IDs).
- `fraudshield/untrusted.py`: prompt-injection screening for free text.
- `fraudshield/policy_retrieval.py`: keyword retrieval over `policies/*.md`.
- `fraudshield/report_schema.py`: JSON schema the model must return.
- `fraudshield/llm_client.py`: Claude API and Bedrock clients.
- `fraudshield/guardrails.py`: output validation.
- `fraudshield/investigator.py`: orchestration, prompt and rule-based fallback.
- `policies/`: mock Markdown policies (identity verification, account takeover,
  new payee transfers, travel, alert disposition). Not real bank procedures.
- `data/`: generated CSVs (customers, devices, transactions, device_events,
  beneficiaries, alerts).
- `tests/`: dataset validation, risk priority, and AI investigator tests (the
  model is always mocked).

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

## AI investigator (Phase 2)

For one alert the investigator:

1. runs the deterministic risk engine;
2. builds a minimal, masked evidence pack;
3. screens free text (transaction descriptions, payee names, alert triggers,
   policy sections) for text resembling instructions. Flagged text is withheld
   from the model and shown to the analyst under `injection_flags`;
4. retrieves the most relevant mock policy excerpts by keyword (IDs such as
   `POL-ATO-2`);
5. asks Claude for structured JSON: summary, findings (each an observation or a
   hypothesis, with evidence IDs and policy references), policy citations,
   recommended action (`escalate`, `request_verification` or `close`),
   limitations and any suspicious content it noticed;
6. applies guardrails:
   - rejects findings with no evidence IDs, unknown evidence IDs, or IDs in
     the text that are not in the evidence;
   - rejects findings that claim or instruct a payment authorisation, fund
     release or account restriction, and flags such language elsewhere;
   - removes citations of policy excerpts that were not retrieved;
   - flags AUD amounts that do not appear in the evidence;
   - flags a `close` recommendation on an alert the rules rated High or Medium;
7. falls back to the rule-based review, with the reason stated, when the model
   is unavailable, the output is not valid JSON or does not match the schema,
   or no finding survives validation.

The injection patterns are a first line of defence, not a guarantee; the
output guardrails apply whatever the model returns.
