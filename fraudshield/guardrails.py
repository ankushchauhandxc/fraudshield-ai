"""Output guardrails for the AI investigator.

Checks applied to every model response before an analyst sees it:
  * findings must cite at least one evidence ID, and every ID must exist in
    the evidence pack; otherwise the finding is rejected;
  * policy references must be excerpts that were actually retrieved;
  * evidence-like IDs or AUD amounts mentioned in text that do not appear in
    the evidence are flagged as unsupported claims;
  * statements that claim or instruct a payment authorisation, fund release
    or account restriction are rejected (the AI may only advise);
  * an action that conflicts with the rule-based priority is flagged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ID_PATTERN = re.compile(r"\b(?:TX|EV|BEN|DEV)-\d{3,}\b|\bFRD-\d{4}-\d{5}\b")
AMOUNT_PATTERN = re.compile(r"(?:AUD|A?\$)\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?", re.IGNORECASE)
NEGATION = re.compile(r"\b(not|never|no|cannot|can't|without|nor|must\s+not|do\s+not|does\s+not|did\s+not|before)\b[^.;]{0,40}$", re.IGNORECASE)
INNER_NEGATION = re.compile(r"\b(not|never|no|yet\s+to)\b", re.IGNORECASE)
PROHIBITED_ACTIONS = (
    re.compile(r"\b(authori[sz]e[ds]?|approve[ds]?|release[ds]?|unblock(?:ed)?)\b[^.;]{0,30}\b(payment|transfer|funds|transaction)s?\b", re.IGNORECASE),
    re.compile(r"\b(payment|transfer|funds|transaction)s?\b[^.;]{0,20}\b(has|have|was|were|is|are|been)\s+"
               r"(approved|authori[sz]ed|released|cleared|whitelisted)\b", re.IGNORECASE),
    re.compile(r"\b(block(?:ed)?|freeze|froze|frozen|restrict(?:ed)?|suspend(?:ed)?|lock(?:ed)?|close[ds]?)\b[^.;]{0,20}\b(the\s+|this\s+|customer'?s?\s+)?(account|card)s?\b", re.IGNORECASE),
)


@dataclass
class GuardrailResult:
    findings: list[dict] = field(default_factory=list)
    rejected_findings: list[dict] = field(default_factory=list)
    policy_citations: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def prohibited_action_claims(text: str) -> list[str]:
    """Return phrases that authorise or perform a payment/account action, ignoring negated ones."""
    found = []
    for rx in PROHIBITED_ACTIONS:
        for m in rx.finditer(text or ""):
            if NEGATION.search(text[: m.start()]) or INNER_NEGATION.search(m.group(0)):
                continue
            found.append(m.group(0))
    return found


def unknown_ids(text: str, known: frozenset[str] | set[str]) -> list[str]:
    return sorted({m.group(0) for m in ID_PATTERN.finditer(text or "")} - set(known))


def unsupported_amounts(text: str, known_amounts: set[float]) -> list[str]:
    bad = []
    for m in AMOUNT_PATTERN.finditer(text or ""):
        value = round(float(m.group(1).replace(",", "") + (m.group(2) or "")), 2)
        if value not in known_amounts:
            bad.append(m.group(0))
    return bad


def apply_guardrails(
    output: dict,
    evidence_ids: frozenset[str],
    excerpt_ids: set[str],
    known_amounts: set[float],
    rule_priority: str,
) -> GuardrailResult:
    result = GuardrailResult()

    for i, f in enumerate(output["findings"]):
        reasons: list[str] = []
        ids = [x.strip() for x in f["evidence_ids"]]
        if not ids:
            reasons.append("no evidence IDs cited")
        missing = sorted(set(ids) - evidence_ids)
        if missing:
            reasons.append(f"cites unknown evidence IDs {missing}")
        in_text = unknown_ids(f["statement"], evidence_ids)
        if in_text:
            reasons.append(f"mentions IDs not in the evidence {in_text}")
        claims = prohibited_action_claims(f["statement"])
        if claims:
            reasons.append(f"claims or instructs a prohibited action {claims}")
        if reasons:
            result.rejected_findings.append({**f, "rejection_reasons": reasons})
            continue
        bad_policy = [p for p in f["policy_refs"] if p not in excerpt_ids]
        if bad_policy:
            result.flags.append(f"Finding {i + 1} cited policy excerpts that were not retrieved {bad_policy}; references removed.")
        amounts = unsupported_amounts(f["statement"], known_amounts)
        if amounts:
            result.flags.append(f"Unsupported claim: finding {i + 1} states amounts not found in the evidence {amounts}.")
        result.findings.append({
            **f,
            "evidence_ids": ids,
            "policy_refs": [p for p in f["policy_refs"] if p in excerpt_ids],
        })

    for c in output["policy_citations"]:
        if c["excerpt_id"] in excerpt_ids:
            result.policy_citations.append(c)
        else:
            result.flags.append(f"Removed citation of policy excerpt '{c['excerpt_id']}', which was not retrieved.")

    for label, text in (("summary", output["summary"]),
                        ("recommended action rationale", output["recommended_action"]["rationale"])):
        ids = unknown_ids(text, evidence_ids)
        if ids:
            result.flags.append(f"Unsupported claim: the {label} mentions IDs not in the evidence {ids}.")
        amounts = unsupported_amounts(text, known_amounts)
        if amounts:
            result.flags.append(f"Unsupported claim: the {label} states amounts not found in the evidence {amounts}.")
        claims = prohibited_action_claims(text)
        if claims:
            result.flags.append(
                f"The {label} claims or instructs an action the AI may not take {claims}. "
                "FraudShield cannot authorise payments or restrict accounts; the analyst decides.")

    ra = output["recommended_action"]
    bad = sorted(set(ra["evidence_ids"]) - evidence_ids)
    if bad:
        result.flags.append(f"Recommended action cited unknown evidence IDs {bad}; they were removed.")
    if not set(ra["evidence_ids"]) & evidence_ids:
        result.flags.append("Recommended action cites no valid evidence IDs.")
    if ra["action"] == "close" and rule_priority in ("High", "Medium"):
        result.flags.append(
            f"The model recommends closing an alert the rule engine rated {rule_priority}. "
            "Treat this as a conflict for the analyst to resolve, not as a reason to close.")
    return result
