"""Normalize provider token counts and estimate standard text-model charges in USD."""

import math
import re
import tomllib
from functools import cache
from pathlib import Path


@cache
def _price_table() -> dict:
    with Path(__file__).with_name("pricing.toml").open("rb") as file:
        return tomllib.load(file)["models"]


def _pricing(model: str | None, input_tokens: int | None, service_tier: str | None) -> dict | None:
    if not model or service_tier not in (None, "default", "standard"):
        return None
    table = _price_table()
    name = model if model in table else re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    if name not in table:
        return None
    rates = dict(table[name])
    long_context = rates.pop("long_context", {})
    context = "short"
    if long_context and input_tokens is not None and input_tokens > long_context["above_input_tokens"]:
        rates.update(long_context)
        context = "long"
    return {**rates, "model": name, "context": context, "tier": "standard", "currency": "USD"}


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _estimate(metrics: dict, cache_details: dict, rates: dict) -> float | None:
    inputs = metrics["input_tokens"]
    outputs = metrics["output_tokens"]
    cached = metrics["cached_input_tokens"]
    if inputs is None or outputs is None or cached is None:
        return None

    written = metrics["cache_write_tokens"]
    write_cost = 0
    if "cache_write_30m_usd_per_million" in rates:
        if written is None:
            return None
        if written:
            counts = cache_details.get("cache_write_tokens_details") or {}
            short = _count(counts.get("ttl_30m_tokens"))
            long = _count(counts.get("ttl_12h_tokens"))
            if short is None or long is None or short + long != written:
                return None
            write_cost = (
                short * rates["cache_write_30m_usd_per_million"]
                + long * rates["cache_write_12h_usd_per_million"]
            )
    elif written:
        return None
    uncached = inputs - cached - (written or 0)
    if uncached < 0:
        return None
    cost = uncached * rates["input_usd_per_million"] + cached * rates["cached_input_usd_per_million"]
    return (cost + write_cost + outputs * rates["output_usd_per_million"]) / 1_000_000


def call_metrics(model: str | None, usage: dict | None, service_tier: str | None = None) -> dict:
    """Keep absent counters unknown, including counters needed for cache pricing."""
    usage = usage or {}
    inputs = _count(usage.get("input_tokens", usage.get("prompt_tokens")))
    outputs = _count(usage.get("output_tokens", usage.get("completion_tokens")))
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    total = _count(usage.get("total_tokens"))
    if total is None and inputs is not None and outputs is not None:
        total = inputs + outputs
    rates = _pricing(model, inputs, service_tier)
    metrics = {
        "input_tokens": inputs,
        "cached_input_tokens": _count(details.get("cached_tokens")),
        "cache_write_tokens": _count(details.get("cache_write_tokens")),
        "output_tokens": outputs,
        "total_tokens": total,
        "pricing": rates,
    }
    metrics["estimated_cost_usd"] = _estimate(metrics, details, rates) if rates else None
    return metrics


def sum_metrics(calls: list[dict]) -> dict:
    """A missing value in any call makes the corresponding aggregate unknown."""
    sums = {}
    fields = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
              "total_tokens", "estimated_cost_usd")
    for field in fields:
        counts = [call.get(field) for call in calls]
        if any(count is None for count in counts):
            sums[field] = None
        elif field == "estimated_cost_usd":
            sums[field] = math.fsum(counts)
        else:
            sums[field] = sum(counts)
    return sums
