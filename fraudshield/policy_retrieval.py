"""Keyword retrieval over the mock Markdown policies in ``policies/``.

Each ``## `` section of a policy file is one excerpt, with an ID made from the
file's ``policy_id`` and the section number (for example POL-ATO-2). Excerpts
are ranked by how many query terms they contain. No vector database is used.

Policy text is treated as untrusted: a section that contains text resembling
instructions to the model is quarantined, reported and not sent to the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .untrusted import InjectionFlag, detect_injection, neutralise

DEFAULT_POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
    "of", "on", "or", "the", "to", "with", "that", "this", "not", "any", "may", "must",
}

# Query terms for each risk-engine rule. The disposition policy is always relevant.
RULE_TERMS: dict[str, tuple[str, ...]] = {
    "untrusted_device_login": ("untrusted", "device", "login", "takeover", "verification"),
    "recent_beneficiary_transfer": ("new", "payee", "registered", "registration", "transfer", "scam"),
    "high_value_transfers": ("transfer", "aud", "2000", "high", "value", "exposure", "history"),
    "rapid_transfers": ("rapid", "quick", "succession", "minutes", "transfers"),
    "above_history_transfer": ("history", "unusual", "largest", "earlier", "transfer"),
    "foreign_activity_without_notice": ("foreign", "travel", "notice", "location", "country"),
    "travel_notice_covers_activity": ("travel", "notice", "corroborating", "foreign"),
    "home_country_activity": ("consistent", "normal", "purchases"),
    "consistent_with_history": ("consistent", "categories", "purchases", "normal", "close"),
    "trusted_device_logins": ("trusted", "device", "normal", "close"),
    "hypothesis_account_takeover": ("account", "takeover", "escalate", "escalation", "containment", "verification"),
    "hypothesis_unauthorised_transfer": ("suspicious", "transfer", "verify", "verification", "authorised"),
    "hypothesis_unexpected_location": ("foreign", "travel", "location", "confirm"),
}
BASE_TERMS = ("disposition", "analyst", "ai", "untrusted", "close", "rationale")


@dataclass(frozen=True)
class PolicyExcerpt:
    excerpt_id: str
    policy_id: str
    policy_title: str
    section_title: str
    text: str
    score: int = 0

    def to_dict(self) -> dict:
        return {
            "excerpt_id": self.excerpt_id,
            "policy_title": self.policy_title,
            "section_title": self.section_title,
            "text": self.text,
        }


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def load_policy_sections(policy_dir: str | Path = DEFAULT_POLICY_DIR) -> list[PolicyExcerpt]:
    sections: list[PolicyExcerpt] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", text, re.MULTILINE)
        id_match = re.search(r"^policy_id:\s*(\S+)", text, re.MULTILINE)
        if not id_match:
            continue
        policy_id = id_match.group(1)
        title = title_match.group(1).strip() if title_match else path.stem
        parts = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
        for part in parts:
            heading, _, body = part.partition("\n")
            num = re.match(r"(\d+)\.", heading.strip())
            section_no = num.group(1) if num else str(len(sections) + 1)
            sections.append(PolicyExcerpt(
                excerpt_id=f"{policy_id}-{section_no}",
                policy_id=policy_id,
                policy_title=title,
                section_title=re.sub(r"^\d+\.\s*", "", heading.strip()),
                text=" ".join(body.split()),
            ))
    return sections


def query_terms_for(rules: list[str]) -> list[str]:
    terms: list[str] = list(BASE_TERMS)
    for rule in rules:
        terms.extend(RULE_TERMS.get(rule, ()))
    return terms


def retrieve(
    terms: list[str],
    policy_dir: str | Path = DEFAULT_POLICY_DIR,
    top_k: int = 8,
) -> tuple[list[PolicyExcerpt], list[InjectionFlag]]:
    """Rank policy sections by query-term overlap.

    Returns (excerpts, injection_flags). Sections containing instruction-like
    text are quarantined: they appear in the flags, not in the excerpts.
    """
    query = {t for t in (w.lower() for w in terms) if t not in _STOP}
    scored: list[PolicyExcerpt] = []
    flags: list[InjectionFlag] = []
    for section in load_policy_sections(policy_dir):
        hits = detect_injection(section.section_title + "\n" + section.text, include_actions=False)
        if hits:
            flags.append(InjectionFlag(f"policy {section.excerpt_id}", hits, neutralise(section.text, 160)))
            continue
        words = _tokens(section.section_title + " " + section.text)
        score = sum(1 for w in words if w in query)
        if score:
            scored.append(PolicyExcerpt(**{**section.__dict__, "score": score}))
    scored.sort(key=lambda s: (-s.score, s.excerpt_id))
    return scored[:top_k], flags
