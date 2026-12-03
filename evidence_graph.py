from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np

from prompt_templates import relation_verification_prompt


class EvidenceGraphBuilder:
    MAX_RELATION_PAIRS_PER_CALL = 8

    def __init__(self, llm, encoder, max_context_tokens: int):
        self.llm = llm
        self.encoder = encoder
        self.max_context_tokens = max(1, int(max_context_tokens))

    def build(
        self,
        claims: List[Dict[str, Any]],
        query: str,
        query_relevance_threshold: float = 0.3,
        pair_similarity_threshold: float = 0.65,
        relation_confidence_threshold: float = 0.5,
        max_support_edges: int = 60,
        max_candidate_pairs: int = 120,
    ) -> nx.DiGraph:
        retained = self._filter_by_query(claims, query, query_relevance_threshold)
        graph = nx.DiGraph(query=query)
        for claim in retained:
            graph.add_node(claim["id"], **claim)

        pairs = self._candidate_pairs(retained, pair_similarity_threshold, max_candidate_pairs)
        support: List[Tuple[str, str, float, float]] = []
        contradiction: List[Tuple[str, str, float, float]] = []
        for claim_a, claim_b, similarity, label, confidence in self._verify_pairs(pairs):
            if confidence < relation_confidence_threshold:
                continue
            edge = (claim_a["id"], claim_b["id"], similarity, confidence)
            if label == "support":
                support.append(edge)
            elif label == "contradiction":
                contradiction.append(edge)

        support.sort(key=lambda edge: (-edge[2], edge[0], edge[1]))
        self._add_edges(graph, "support", support[:max_support_edges])
        self._add_edges(graph, "contradiction", contradiction)
        return graph

    def _filter_by_query(self, claims, query: str, threshold: float):
        if not claims:
            return []
        embeddings = self._encode([query, *[claim["text"] for claim in claims]])
        scores = embeddings[1:] @ embeddings[0]
        ranked = sorted(
            ((claim, float(score)) for claim, score in zip(claims, scores)),
            key=lambda item: item[1],
            reverse=True,
        )
        selected = [(claim, score) for claim, score in ranked if score >= threshold]
        minimum = min(5, len(ranked))
        if len(selected) < minimum:
            selected = ranked[:minimum]
        return [dict(claim, query_similarity=score) for claim, score in selected]

    def _candidate_pairs(self, claims, threshold: float, max_pairs: int):
        if len(claims) < 2 or max_pairs <= 0:
            return []
        embeddings = self._encode([claim["text"] for claim in claims])
        similarities = embeddings @ embeddings.T
        pairs = []
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                score = float(similarities[i, j])
                if score >= threshold:
                    pairs.append((claims[i], claims[j], score))
        pairs.sort(key=lambda pair: (-pair[2], pair[0]["id"], pair[1]["id"]))
        return pairs[:max_pairs]

    def _encode(self, texts: List[str]) -> np.ndarray:
        values = self.encoder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(values, dtype=np.float32)

    def _verify_pairs(self, pairs):
        results = []
        for batch in self._relation_batches(pairs):
            max_new_tokens = self._relation_output_tokens(len(batch))
            output = self.llm.generate(
                self._relation_batch_prompt(batch),
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            decisions = self._parse_relation_batch(output, len(batch))

            missing = [index for index in range(len(batch)) if index not in decisions]
            if missing:
                prompts = [
                    relation_verification_prompt(batch[index][0]["text"], batch[index][1]["text"])
                    for index in missing
                ]
                if hasattr(self.llm, "generate_batch"):
                    outputs = self.llm.generate_batch(prompts, max_new_tokens=200, temperature=0.0)
                else:
                    outputs = [
                        self.llm.generate(prompt, max_new_tokens=200, temperature=0.0)
                        for prompt in prompts
                    ]
                if len(outputs) != len(missing):
                    raise RuntimeError("Relation verifier returned an unexpected fallback batch size.")
                for index, fallback_output in zip(missing, outputs):
                    decisions[index] = self._parse_relation(fallback_output)

            for index, pair in enumerate(batch):
                label, confidence = decisions[index]
                results.append((*pair, label, confidence))
        return results

    def _relation_batches(self, pairs):
        start = 0
        while start < len(pairs):
            remaining = list(pairs[start : start + self.MAX_RELATION_PAIRS_PER_CALL])
            if self._relation_batch_fits(remaining):
                yield remaining
                start += len(remaining)
                continue

            low, high = 1, len(remaining) - 1
            largest_fitting_size = 0
            while low <= high:
                middle = (low + high) // 2
                if self._relation_batch_fits(remaining[:middle]):
                    largest_fitting_size = middle
                    low = middle + 1
                else:
                    high = middle - 1

            if largest_fitting_size == 0:
                raise ValueError("A single candidate claim pair exceeds the model context length.")
            batch = remaining[:largest_fitting_size]
            yield batch
            start += len(batch)

    def _relation_batch_fits(self, batch) -> bool:
        prompt_tokens = self._prompt_token_count(self._relation_batch_prompt(batch))
        return prompt_tokens + self._relation_output_tokens(len(batch)) <= self.max_context_tokens

    def _prompt_token_count(self, prompt: str) -> int:
        tokenizer = getattr(self.llm, "tokenizer", None)
        if tokenizer is None:
            return max(1, (len(prompt) + 3) // 4)
        if getattr(tokenizer, "chat_template", None):
            token_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        else:
            token_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if isinstance(token_ids, dict):
            token_ids = token_ids["input_ids"]
        if hasattr(token_ids, "shape"):
            return int(token_ids.shape[-1])
        return len(token_ids)

    @staticmethod
    def _relation_output_tokens(pair_count: int) -> int:
        return max(200, 40 * pair_count)

    @staticmethod
    def _relation_definitions() -> str:
        return """Relation labels:

- support: direct corroboration between claims
- contradiction: mutually incompatible assertions about the same fact
- neutral: neither relation holds"""

    @classmethod
    def _relation_batch_prompt(cls, batch) -> str:
        candidate_pairs = [
            {
                "pair_id": index,
                "claim_a": claim_a["text"],
                "claim_b": claim_b["text"],
            }
            for index, (claim_a, claim_b, _) in enumerate(batch)
        ]
        return f"""{cls._relation_definitions()}

Determine the logical relationship between each pair of claims.

Choose exactly one label for each pair:

* support
* contradiction
* neutral

Confidence must be a number between 0 and 1.
Apply the same criterion independently to each pair.

Candidate pairs:
{json.dumps(candidate_pairs, ensure_ascii=False)}

Return ONLY valid JSON in the following format:
{{"results": [{{"pair_id": 0, "label": "support", "confidence": 0.0}}]}}"""

    @classmethod
    def _parse_relation_batch(cls, raw, expected_size: int) -> Dict[int, Tuple[str, float]]:
        try:
            text = raw.content if hasattr(raw, "content") else str(raw)
            value = json.loads(text[text.find("{") : text.rfind("}") + 1])
            items = value.get("results", [])
            if not isinstance(items, list):
                return {}
            parsed = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                pair_id = int(item.get("pair_id", -1))
                if 0 <= pair_id < expected_size and pair_id not in parsed:
                    parsed[pair_id] = cls._parse_relation_value(item)
            return parsed
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _parse_relation(raw) -> Tuple[str, float]:
        try:
            text = raw.content if hasattr(raw, "content") else str(raw)
            value = json.loads(text[text.find("{") : text.rfind("}") + 1])
            return EvidenceGraphBuilder._parse_relation_value(value)
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            return "neutral", 0.0

    @staticmethod
    def _parse_relation_value(value) -> Tuple[str, float]:
        try:
            label = str(value.get("label", "neutral")).strip().lower()
            confidence = min(max(float(value.get("confidence", 0.0)), 0.0), 1.0)
            if label not in {"support", "contradiction", "neutral"}:
                return "neutral", 0.0
            return label, confidence
        except (AttributeError, TypeError, ValueError):
            return "neutral", 0.0

    @staticmethod
    def _add_edges(graph, relation, edges):
        for claim_a, claim_b, similarity, confidence in edges:
            attributes = {
                "type": relation,
                "similarity": similarity,
                "relation_confidence": confidence,
            }
            graph.add_edge(claim_a, claim_b, **attributes)
            graph.add_edge(claim_b, claim_a, **attributes)
