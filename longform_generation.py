from __future__ import annotations

from collections import defaultdict


class AnswerGenerator:
    def __init__(self, llm, max_new_tokens: int = 2048):
        self.llm = llm
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _group_claims(claims):
        groups = defaultdict(list)
        for order, claim in enumerate(claims):
            source_ids = claim.get("source_ids") or []
            source = str(claim.get("source_id") or claim.get("doc_id") or (source_ids[0] if source_ids else "unknown"))
            score = float(claim.get("query_similarity", 0.0))
            groups[source].append((score, order, str(claim.get("text", "")).strip()))
        for source in groups:
            groups[source].sort(key=lambda item: (-item[0], item[1]))
        return sorted(groups.items(), key=lambda item: (-max(row[0] for row in item[1]), item[0]))

    def generate(self, query: str, context):
        claims = [claim for claim in context.get("validated_claims", []) if str(claim.get("text", "")).strip()]
        if not claims:
            return "The available evidence is insufficient to answer this question."
        blocks = []
        for index, (_, group) in enumerate(self._group_claims(claims), start=1):
            rendered = "\n".join(f"- {text}" for _, _, text in group)
            blocks.append(f"Source group {index}:\n{rendered}")
        evidence = "\n\n".join(blocks)
        prompt = f"""Answer the following question using only the retained claims provided below.
Synthesize a coherent long-form response in a neutral, academic tone.
Do not introduce unsupported facts. If the retained evidence is insufficient,
state this explicitly.

Question:
{query}

Retained claims grouped by source:
{evidence}"""
        raw = self.llm.generate(prompt, max_new_tokens=self.max_new_tokens, temperature=0.0)
        value = raw.content if hasattr(raw, "content") else raw
        return str(value).replace("</s>", "").strip()
