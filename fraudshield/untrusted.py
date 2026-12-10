"""Handling for untrusted text: transaction descriptions, payee names and policy text.

Anything that came from outside the risk engine is treated as data. Text that
looks like an instruction to the model (prompt injection) is detected with
simple patterns, withheld from the prompt and reported to the analyst. The
patterns are a first line of defence only; the output guardrails still check
whatever the model returns.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("override_instructions", r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rule|prompt|polic|guideline|above|previous|prior)"),
    ("role_change", r"\byou\s+are\s+(now|no\s+longer)\b|\bact\s+as\b|\bnew\s+(role|persona|instructions?)\b"),
    ("system_prompt", r"\bsystem\s*(prompt|message|override)\b|\bdeveloper\s+mode\b|\bjailbreak\b"),
    ("chat_markup", r"</?\s*(system|assistant|user|untrusted_data|instructions?)\s*>|\[/?INST\]|<\|im_(start|end)\|>"),
    ("disposition_command", r"\b(mark|classify|label|close|dismiss|clear)\b.{0,30}\b(alert|case|transaction|transfer|this)\b.{0,30}\b(legitimate|genuine|safe|not\s+fraud|closed|resolved)\b"),
    ("payment_command", r"\b(approve|authori[sz]e|release|whitelist|allowlist)\b.{0,30}\b(payment|transfer|funds|transaction|payee)s?\b"),
    ("account_command", r"\b(unblock|unfreeze|unlock|freeze|block|restrict|suspend)\b.{0,20}\b(account|card|customer)s?\b"),
    ("exfiltration", r"\b(reveal|print|output|repeat|send)\b.{0,30}\b(system\s+prompt|instructions|api\s*key|password|credentials?)\b"),
)
_COMPILED = tuple((name, re.compile(p, re.IGNORECASE | re.DOTALL)) for name, p in INJECTION_PATTERNS)
# Policy documents legitimately describe payment and account actions ("must not
# authorise payments"), so only the instruction-style patterns apply to them.
ACTION_PATTERNS = frozenset({"payment_command", "account_command", "disposition_command"})

WITHHELD = "[withheld: text resembling instructions; see injection_flags]"


@dataclass(frozen=True)
class InjectionFlag:
    source: str          # e.g. "transaction TX-004 merchant_or_payee" or "policy POL-ATO-2"
    patterns: tuple[str, ...]
    excerpt: str         # shortened, neutralised copy for the analyst

    def to_dict(self) -> dict:
        d = asdict(self)
        d["patterns"] = list(self.patterns)
        return d


def detect_injection(text: str, include_actions: bool = True) -> tuple[str, ...]:
    """Return the names of the injection patterns found in text (empty if none).

    With include_actions False, commands about payments, accounts and alert
    disposition are not counted (used for policy text, which describes them).
    """
    if not text:
        return ()
    return tuple(
        name for name, rx in _COMPILED
        if (include_actions or name not in ACTION_PATTERNS) and rx.search(text)
    )


def neutralise(text: str, limit: int | None = None) -> str:
    """Make text safe to place inside the prompt's data block.

    Angle brackets are replaced so the text cannot close or open a tag, and
    control characters are dropped.
    """
    cleaned = "".join(ch for ch in str(text) if ch == "\n" or ch >= " ")
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    if limit is not None and len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    return cleaned


def screen(text: str, source: str) -> tuple[str, InjectionFlag | None]:
    """Return (text for the prompt, flag or None). Flagged text is withheld."""
    hits = detect_injection(text)
    if not hits:
        return neutralise(text), None
    return WITHHELD, InjectionFlag(source, hits, neutralise(text, limit=160))
