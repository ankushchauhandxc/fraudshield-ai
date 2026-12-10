"""Command line entry point: generate data, show the queue, investigate one alert."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .alert_queue import prioritised_queue, queue_frame
from .dataset import load_dataset, save_dataset
from .investigator import investigate, render_investigation
from .risk_engine import RiskAssessment, assess_alert
from .synthetic import generate_dataset

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"


def render_report(a: RiskAssessment) -> str:
    lines = [
        f"Alert {a.alert_id} | Customer {a.customer_id} | Priority: {a.priority} (score {a.score})",
        "",
        "Observations (facts in the data):",
    ]
    for f in a.observations:
        lines.append(f"  - [{f.rule}] {f.text} Evidence: {', '.join(f.evidence_ids) or 'none'}")
    lines += ["", "Hypotheses (not established):"]
    if not a.hypotheses:
        lines.append("  - none")
    for f in a.hypotheses:
        lines.append(f"  - [{f.rule}] {f.text} Evidence: {', '.join(f.evidence_ids)}")
    lines += ["", f"Recommended action: {a.recommended_action}", "", "Limitations:"]
    lines += [f"  - {item}" for item in a.limitations]
    lines += ["", f"Evidence IDs: {', '.join(a.evidence_ids)}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraudshield", description="FraudShield prototype (synthetic data only).")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write the synthetic dataset to CSV and validate it")
    gen.add_argument("--out", default=str(DEFAULT_DATA))

    q = sub.add_parser("queue", help="show open alerts in priority order")
    q.add_argument("--data", default=str(DEFAULT_DATA))

    inv = sub.add_parser("investigate", help="show the explainable assessment for one alert")
    inv.add_argument("alert_id")
    inv.add_argument("--data", default=str(DEFAULT_DATA))

    ai = sub.add_parser("ai-investigate",
                        help="AI investigation grounded in evidence and mock policy (falls back to rules)")
    ai.add_argument("alert_id")
    ai.add_argument("--data", default=str(DEFAULT_DATA))
    ai.add_argument("--offline", action="store_true", help="do not call a model; show the rule-based review")
    ai.add_argument("--json", action="store_true", help="print the structured report as JSON")

    args = parser.parse_args(argv)

    if args.command == "generate":
        tables = generate_dataset()
        save_dataset(tables, args.out)
        load_dataset(args.out)  # raises if the written files fail validation
        counts = ", ".join(f"{name} {len(df)}" for name, df in tables.items())
        print(f"Wrote and validated synthetic dataset in {args.out}: {counts}")
        return 0

    tables = load_dataset(args.data)

    if args.command == "queue":
        print(queue_frame(prioritised_queue(tables)).to_string(index=False))
        return 0

    if args.command == "investigate":
        alerts = tables["alerts"]
        match = alerts[alerts.alert_id == args.alert_id]
        if match.empty:
            print(f"No alert {args.alert_id} in {args.data}")
            return 1
        print(render_report(assess_alert(match.iloc[0], tables)))
        return 0

    if args.command == "ai-investigate":
        alerts = tables["alerts"]
        match = alerts[alerts.alert_id == args.alert_id]
        if match.empty:
            print(f"No alert {args.alert_id} in {args.data}")
            return 1
        report = investigate(match.iloc[0], tables, use_model=not args.offline)
        print(json.dumps(report.to_dict(), indent=2) if args.json else render_investigation(report))
        return 0

    return 2
