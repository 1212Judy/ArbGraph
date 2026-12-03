from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import networkx as nx

from prompt_templates import credibility_arbitration_prompt


@dataclass
class ArbitrationRound:
    round_id: int
    selected_pairs: List[Tuple[str, str]]
    decisions: Dict[str, Any]
    credibility_before: Dict[str, float]
    credibility_after: Dict[str, float]


class ArbGraphArbitrator:
    def __init__(self, llm, max_rounds=3, accept_threshold=0.3, arbitration_budget=3, step_size=0.8, gate_threshold=0.5):
        self.llm = llm
        self.max_rounds = max_rounds
        self.accept_threshold = accept_threshold
        self.arbitration_budget = arbitration_budget
        self.step_size = step_size
        self.gate_threshold = gate_threshold
        self.logits: Dict[str, float] = {}
        self.history: List[ArbitrationRound] = []

    def arbitrate(self, graph: nx.DiGraph, query: str) -> Dict[str, Any]:
        self.logits = {claim_id: 0.0 for claim_id in graph.nodes}
        self.history = []
        for round_id in range(1, self.max_rounds + 1):
            round_probabilities = {
                claim_id: self._prob(claim_id) for claim_id in graph.nodes
            }
            pairs = self._select_conflicts(graph, round_id, round_probabilities)
            if not pairs:
                break
            before = {
                claim_id: round(value, 6)
                for claim_id, value in round_probabilities.items()
            }
            decisions = {}
            for claim_a, claim_b in pairs:
                decision = self._resolve_pair(
                    graph,
                    claim_a,
                    claim_b,
                    query,
                    round_probabilities,
                )
                self._update(decision)
                decisions[f"{claim_a}||{claim_b}"] = decision
            self.history.append(ArbitrationRound(round_id, pairs, decisions, before, self._snapshot()))
        return self._finalize(graph, query)

    def _active_pairs(self, graph: nx.DiGraph, probabilities):
        pairs, seen = [], set()
        for claim_a, claim_b, data in graph.edges(data=True):
            if data.get("type") != "contradiction":
                continue
            pair = tuple(sorted((claim_a, claim_b)))
            if pair in seen:
                continue
            seen.add(pair)
            if probabilities[claim_a] >= self.accept_threshold and probabilities[claim_b] >= self.accept_threshold:
                pairs.append(pair)
        return pairs

    def _select_conflicts(self, graph: nx.DiGraph, round_id: int, probabilities):
        active = self._active_pairs(graph, probabilities)
        if round_id == 1:
            degree = {claim_id: 0 for claim_id in graph.nodes}
            seen = set()
            for claim_a, claim_b, data in graph.edges(data=True):
                if data.get("type") != "contradiction":
                    continue
                pair = tuple(sorted((claim_a, claim_b)))
                if pair in seen:
                    continue
                seen.add(pair)
                degree[claim_a] += 1
                degree[claim_b] += 1
            key = lambda pair: (-(degree[pair[0]] + degree[pair[1]]), pair)
        else:
            key = lambda pair: (
                -((probabilities[pair[0]] + probabilities[pair[1]]) / (1.0 + abs(probabilities[pair[0]] - probabilities[pair[1]]))),
                pair,
            )
        return sorted(active, key=key)[: self.arbitration_budget]

    def _resolve_pair(self, graph, claim_a: str, claim_b: str, query: str, probabilities):
        prompt = credibility_arbitration_prompt(
            query,
            graph.nodes[claim_a].get("text", ""),
            self._support_context(graph, claim_a, probabilities) or "None",
            graph.nodes[claim_b].get("text", ""),
            self._support_context(graph, claim_b, probabilities) or "None",
        )
        raw = self.llm.generate(prompt, max_new_tokens=200, temperature=0.0)
        parsed = self._parse_json(raw)
        winner_label = str(parsed.get("winner", "unknown")).strip().upper()
        loser_label = str(parsed.get("loser", "unknown")).strip().upper()
        try:
            confidence = min(max(float(parsed.get("confidence", 0.0)), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.0
        valid = (winner_label, loser_label) in {("A", "B"), ("B", "A")}
        winner = claim_a if winner_label == "A" else claim_b if winner_label == "B" else None
        loser = claim_a if loser_label == "A" else claim_b if loser_label == "B" else None
        return {"winner": winner, "loser": loser, "confidence": confidence, "gate": int(valid and confidence >= self.gate_threshold)}

    def _support_context(self, graph, claim_id: str, probabilities) -> str:
        neighbors = []
        for _, neighbor, data in graph.out_edges(claim_id, data=True):
            if data.get("type") != "support" or probabilities[neighbor] < self.accept_threshold:
                continue
            text = graph.nodes[neighbor].get("text", "").strip()
            if text:
                neighbors.append((-float(graph.nodes[neighbor].get("query_similarity", 0.0)), neighbor, text))
        return "\n".join(text for _, _, text in sorted(neighbors))

    def _update(self, decision):
        if decision["gate"] == 1:
            self.logits[decision["winner"]] += self.step_size
            self.logits[decision["loser"]] -= self.step_size

    def _finalize(self, graph, query: str):
        validated, suppressed = [], []
        for claim_id in graph.nodes:
            item = dict(graph.nodes[claim_id])
            item.update(id=claim_id, confidence=round(self._prob(claim_id), 6))
            (validated if item["confidence"] >= self.accept_threshold else suppressed).append(item)
        return {
            "query": query,
            "validated_claims": validated,
            "suppressed_claims": suppressed,
            "arbitration_history": [asdict(record) for record in self.history],
        }

    def _prob(self, claim_id: str) -> float:
        value = self.logits[claim_id]
        if value >= 0:
            z = math.exp(-value)
            return 1.0 / (1.0 + z)
        z = math.exp(value)
        return z / (1.0 + z)

    def _snapshot(self):
        return {claim_id: round(self._prob(claim_id), 6) for claim_id in self.logits}

    @staticmethod
    def _parse_json(raw):
        try:
            text = raw.content if hasattr(raw, "content") else str(raw)
            value = json.loads(text[text.find("{") : text.rfind("}") + 1])
            return value if isinstance(value, dict) else {}
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            return {}
