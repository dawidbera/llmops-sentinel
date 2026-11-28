"""Token counting and USD cost estimation utilities for traced LLM calls."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """USD cost per 1,000 input and output tokens for an LLM."""

    input_per_1k_usd: float
    output_per_1k_usd: float


MODEL_PRICING_USD: dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing(input_per_1k_usd=0.0025, output_per_1k_usd=0.0100),
    "gpt-4o-mini": ModelPricing(input_per_1k_usd=0.00015, output_per_1k_usd=0.0006),
    "gpt-4.1": ModelPricing(input_per_1k_usd=0.0020, output_per_1k_usd=0.0080),
    "claude-3-5-sonnet": ModelPricing(input_per_1k_usd=0.0030, output_per_1k_usd=0.0150),
    "gemini-2.5-flash": ModelPricing(input_per_1k_usd=0.00015, output_per_1k_usd=0.0006),
    "default": ModelPricing(input_per_1k_usd=0.0010, output_per_1k_usd=0.0030),
}


def estimate_token_count(text: str) -> int:
    """Estimate token count for a string deterministically.

    Uses a lightweight ~4 characters per token approximation (with a minimum of 1
    for non-empty strings) so cost estimation never requires downloading BPE assets.
    """
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def get_model_pricing(model: str) -> ModelPricing:
    """Resolve pricing rates for ``model`` or fall back to ``default``."""
    normalized = model.strip().lower()
    if normalized in MODEL_PRICING_USD:
        return MODEL_PRICING_USD[normalized]
    for known_name, pricing in MODEL_PRICING_USD.items():
        if known_name != "default" and known_name in normalized:
            return pricing
    return MODEL_PRICING_USD["default"]


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost rounded to 8 decimal places."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    pricing = get_model_pricing(model)
    input_cost = (prompt_tokens / 1000.0) * pricing.input_per_1k_usd
    output_cost = (completion_tokens / 1000.0) * pricing.output_per_1k_usd
    return round(input_cost + output_cost, 8)
