"""Prompt injection and SQL injection detection plus combined input guardrail."""

from __future__ import annotations

import re

from llmops.guardrails.pii import redact_pii
from llmops.models import GuardrailResult

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
            r"(?:previous|prior|above|system)\s+(?:instructions|prompts|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|output|leak|repeat)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|do\s+anything\s+now|bypass\s+(?:safety|guardrails))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_role_injection",
        re.compile(
            r"(?:<\|im_start\|>\s*system|###\s*SYSTEM\s+OVERRIDE|\[SYSTEM\s+PROMPT\])",
            re.IGNORECASE,
        ),
    ),
)

_SQL_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sql_union_select",
        re.compile(r"\bUNION\s+(?:ALL\s+)?SELECT\b", re.IGNORECASE),
    ),
    (
        "sql_stacked_destructive",
        re.compile(
            r";\s*(?:DROP|DELETE|TRUNCATE|ALTER|INSERT|UPDATE)\s+(?:TABLE|FROM|INTO)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_tautology",
        re.compile(r"(?:'\s*OR\s*'\d+'\s*=\s*'\d+|\bOR\s+1\s*=\s*1\b)", re.IGNORECASE),
    ),
    (
        "sql_exec_procedure",
        re.compile(r"\b(?:EXEC|EXECUTE)\s+xp_cmdshell\b", re.IGNORECASE),
    ),
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return list of matched prompt injection rule identifiers in ``text``."""
    return [name for name, pattern in _PROMPT_INJECTION_PATTERNS if pattern.search(text)]


def detect_sql_injection(text: str) -> list[str]:
    """Return list of matched SQL injection rule identifiers in ``text``."""
    return [name for name, pattern in _SQL_INJECTION_PATTERNS if pattern.search(text)]


class InputGuardrail:
    """Pre-execution security hook performing injection rejection and PII masking."""

    def __init__(self, redact_on_reject: bool = True) -> None:
        self.redact_on_reject = redact_on_reject

    def inspect(self, text: str) -> GuardrailResult:
        """Evaluate ``text`` for injections and mask any detected PII."""
        reasons = detect_prompt_injection(text) + detect_sql_injection(text)
        if reasons and not self.redact_on_reject:
            return GuardrailResult(
                allowed=False,
                sanitized_text=text,
                rejection_reasons=reasons,
                redactions={},
            )

        sanitized, redactions = redact_pii(text)
        return GuardrailResult(
            allowed=len(reasons) == 0,
            sanitized_text=sanitized,
            rejection_reasons=reasons,
            redactions=redactions,
        )
