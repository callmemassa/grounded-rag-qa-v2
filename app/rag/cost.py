"""
Cost estimation helpers.

Converts token usage stats into approximate USD cost using
pricing values from settings. Used for request-level cost tracking
and debugging.
"""

from __future__ import annotations

from typing import Optional, Dict

from app.config import settings


def estimate_cost_usd(usage: Optional[Dict[str, int]]) -> float:
    if not usage:
        return 0.0

    inp = int(usage.get("input_tokens", 0) or 0)
    out = int(usage.get("output_tokens", 0) or 0)

    price_in = float(getattr(settings, "PRICE_LLM_INPUT", 0.0) or 0.0)
    price_out = float(getattr(settings, "PRICE_LLM_OUTPUT", 0.0) or 0.0)

    cost = (inp / 1_000_000) * price_in + (out / 1_000_000) * price_out
    return round(cost, 6)


def estimate_embed_cost_usd(input_tokens: int) -> float:

    tok = int(input_tokens or 0)
    price = float(getattr(settings, "PRICE_EMBED_INPUT", 0.0) or 0.0)

    cost = (tok / 1_000_000) * price
    return round(cost, 6)