"""PII detection and deterministic redaction utilities."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\w)"
)


def _passes_luhn(digits_only: str) -> bool:
    """Validate candidate credit card digits with Luhn checksum."""
    if not (13 <= len(digits_only) <= 19) or not digits_only.isdigit():
        return False
    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact emails, SSNs, credit cards, and phone numbers in ``text``.

    Returns:
        Tuple of ``(sanitized_text, redaction_counts_by_category)``.
    """
    counts: dict[str, int] = {}
    sanitized = text

    sanitized, email_n = _EMAIL_RE.subn("[REDACTED_EMAIL]", sanitized)
    if email_n:
        counts["email"] = email_n

    sanitized, ssn_n = _SSN_RE.subn("[REDACTED_SSN]", sanitized)
    if ssn_n:
        counts["ssn"] = ssn_n

    cc_count = 0

    def _replace_cc(match: re.Match[str]) -> str:
        nonlocal cc_count
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            cc_count += 1
            return "[REDACTED_CREDIT_CARD]"
        return raw

    sanitized = _CREDIT_CARD_RE.sub(_replace_cc, sanitized)
    if cc_count:
        counts["credit_card"] = cc_count

    sanitized, phone_n = _PHONE_RE.subn("[REDACTED_PHONE]", sanitized)
    if phone_n:
        counts["phone"] = phone_n

    return sanitized, counts
