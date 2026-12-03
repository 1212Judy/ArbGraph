"""Atomic claim extraction."""

from __future__ import annotations

import json
import re


class ClaimExtractor:
    def __init__(self, llm):
        self.llm = llm

    def extract(self, text: str, source_id: str, doc_id=None, doc_title=None):
        prompt = f"""Decompose the text into minimal, self-contained atomic factual claims.
Each claim must express one independently verifiable fact and remain faithful to the text.
Do not include opinions, speculation, or information absent from the text.

Text:
{text}

Return ONLY a valid JSON list of claim strings."""
        raw = self.llm.generate(prompt, max_new_tokens=4096, temperature=0.0)
        values = self._parse_list(raw)
        claims = []
        for index, value in enumerate(values):
            claim_text = value if isinstance(value, str) else value.get("claim", "") if isinstance(value, dict) else ""
            claim_text = str(claim_text).strip()
            if not claim_text:
                continue
            claims.append(
                {
                    "id": f"claim_{self._safe_id(source_id)}_{index}",
                    "text": claim_text,
                    "source_id": str(source_id),
                    "doc_id": str(doc_id if doc_id is not None else source_id),
                    "doc_title": str(doc_title or ""),
                }
            )
        return claims

    @staticmethod
    def _safe_id(value) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "_", str(value))

    @staticmethod
    def _parse_list(raw):
        try:
            text = raw.content if hasattr(raw, "content") else str(raw)
            text = re.sub(r"```(?:json)?|```", "", text).strip()
            value = json.loads(text[text.find("[") : text.rfind("]") + 1])
            return value if isinstance(value, list) else []
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("Failed to parse extracted claims.") from exc
