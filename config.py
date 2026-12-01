"""Configuration for NeuroRoute model tiers and pricing."""

# Prices are notional list prices in USD per 1M tokens, recorded on 2 December 2026. Keep them fixed for the whole benchmark so comparisons stay consistent.
TIERS = {
    "small": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "in_price": 0.075,
        "out_price": 0.30,
    },
    "medium": {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "in_price": 0.30,
        "out_price": 2.50,
    },
    "large": {
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "in_price": 1.25,
        "out_price": 10.00,
    },
}

# Use only if the large Gemini model is not available on my key.
FALLBACK_LARGE = {
    "provider": "groq",
    "model": "openai/gpt-oss-120b",
    "in_price": 0.15,
    "out_price": 0.60,
}
