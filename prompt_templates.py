from __future__ import annotations


def relation_verification_prompt(text_a: str, text_b: str) -> str:
    return f"""Determine the logical relationship between the following two claims.

Claim A: {text_a}
Claim B: {text_b}

Choose exactly one label:

* support
* contradiction
* neutral

Confidence must be a number between 0 and 1.

Return ONLY valid JSON in the following format:
{{"label": "support", "confidence": 0.0}}"""


def credibility_arbitration_prompt(query: str, text_a: str, context_a: str, text_b: str, context_b: str) -> str:
    return f"""Resolve the conflict between two claims using the query and supporting context.

Query: {query}
Claim A: {text_a}
Supporting context A:
{context_a}

Claim B: {text_b}
Supporting context B:
{context_b}

Select a winner only when the available context is sufficient for a confident
decision. Otherwise return "unknown". Confidence must be between 0 and 1.

Return ONLY valid JSON:
{{"winner": "A", "loser": "B", "confidence": 0.0}}

Allowed winner/loser values:
- winner "A" and loser "B"
- winner "B" and loser "A"
- winner "unknown" and loser "unknown"
"""
