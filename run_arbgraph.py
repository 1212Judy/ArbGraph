import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import networkx as nx

from atomization import ClaimExtractor
from claim_alignment import NodeAligner
from conflict_arbitration import ArbGraphArbitrator
from evidence_graph import EvidenceGraphBuilder
from longform_generation import AnswerGenerator
from retrieval.retriever import WikipediaRetriever


DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_EMBEDDER = "BAAI/bge-large-en-v1.5"


def load_questions(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as source:
        if Path(path).suffix.lower() == ".jsonl":
            return [json.loads(line) for line in source if line.strip()]
        value = json.load(source)
    if not isinstance(value, list):
        raise ValueError("Input must contain a JSON list or JSONL records.")
    return value


def completed_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    values = set()
    with open(path, encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
                if row.get("arbgraph_meta", {}).get("status") == "success":
                    values.add(row["id"])
            except (KeyError, json.JSONDecodeError):
                continue
    return values


def extract_claims_from_documents(
    extractor: ClaimExtractor,
    documents: Iterable[Any],
) -> List[Dict[str, Any]]:
    """Extract claims once from each retrieved document."""
    claims = []
    for document in documents:
        claims.extend(
            extractor.extract(
                text=document.text,
                source_id=document.id,
                doc_id=document.id,
                doc_title=document.title,
            )
        )
    return claims


def run_one(item: Dict[str, Any], components: Dict[str, Any], args) -> Dict[str, Any]:
    started = time.perf_counter()
    query = item.get("Question") or item.get("question")
    if not query:
        raise ValueError("Each input record must contain Question or question.")
    result = {
        "id": item.get("id"),
        "source": item.get("source", ""),
        "Question": query,
        "webs": [],
        "arbgraph_meta": {
            "status": "init",
            "error": None,
            "model": args.model,
        },
        "answer": "",
    }
    metadata = result["arbgraph_meta"]
    try:
        retriever = components["retriever"]
        retrieval_started = time.perf_counter()
        documents = retriever.retrieve(query, args.max_docs)
        metadata["retrieval_seconds"] = round(
            time.perf_counter() - retrieval_started, 3
        )
        result["webs"] = [
            {
                "id": document.id,
                "title": document.title,
                "url": document.url,
                "site_name": "Wikipedia",
                "context": document.text,
            }
            for document in documents
        ]

        raw_claims = extract_claims_from_documents(components["extractor"], documents)
        canonical_claims = components["aligner"].align_and_merge(raw_claims)
        graph = (
            components["graph_builder"].build(
                canonical_claims,
                query,
                query_relevance_threshold=args.query_relevance_threshold,
                pair_similarity_threshold=args.pair_similarity_threshold,
                max_candidate_pairs=args.max_candidate_pairs,
                relation_confidence_threshold=args.relation_confidence_threshold,
                max_support_edges=args.max_support_edges,
            )
            if canonical_claims
            else nx.DiGraph()
        )
        arbitration = components["arbitrator"].arbitrate(graph, query)
        validated = arbitration["validated_claims"]
        result["answer"] = components["generator"].generate(
            query, {"validated_claims": validated}
        )
        metadata.update(
            {
                "raw_claims": len(raw_claims),
                "canonical_claims": len(canonical_claims),
                "graph_claims": graph.number_of_nodes(),
                "validated_claims": len(validated),
                "suppressed_claims": len(arbitration["suppressed_claims"]),
                "rounds": len(arbitration["arbitration_history"]),
                "generation_source": "validated_claims",
                "status": "success",
            }
        )
    except Exception as exc:
        metadata.update({"status": "exception", "error": str(exc)})
    metadata["latency_seconds"] = round(time.perf_counter() - started, 3)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ArbGraph")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDER)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-docs", type=int, default=5)
    parser.add_argument("--answer-max-new-tokens", type=int, default=2048)
    parser.add_argument("--alignment-threshold", type=float, default=0.88)
    parser.add_argument("--query-relevance-threshold", type=float, default=0.3)
    parser.add_argument("--pair-similarity-threshold", type=float, default=0.65)
    parser.add_argument("--max-candidate-pairs", type=int, default=120)
    parser.add_argument("--relation-confidence-threshold", type=float, default=0.5)
    parser.add_argument("--max-support-edges", type=int, default=60)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--accept-threshold", type=float, default=0.3)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--arbitration-budget", type=int, default=3)
    parser.add_argument("--step-size", type=float, default=0.8)
    parser.add_argument("--query-retries", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser


def create_components(args) -> Dict[str, Any]:
    import torch
    from sentence_transformers import SentenceTransformer

    if args.backend == "vllm":
        from local_llm.vllm_adapter import VLLMAdapter
        llm = VLLMAdapter(
            args.model,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
    else:
        from local_llm.hf_adapter import HFAdapter
        llm = HFAdapter(args.model)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(args.embedding_model, device=device)
    retriever = WikipediaRetriever()
    return {
        "llm": llm,
        "retriever": retriever,
        "extractor": ClaimExtractor(llm),
        "aligner": NodeAligner(
            llm,
            encoder_name=args.embedding_model,
            similarity_threshold=args.alignment_threshold,
            encoder=encoder,
        ),
        "graph_builder": EvidenceGraphBuilder(
            llm,
            encoder,
            args.max_model_len,
        ),
        "arbitrator": ArbGraphArbitrator(
            llm=llm,
            max_rounds=args.max_rounds,
            accept_threshold=args.accept_threshold,
            arbitration_budget=args.arbitration_budget,
            step_size=args.step_size,
            gate_threshold=args.gate_threshold,
        ),
        "generator": AnswerGenerator(llm, args.answer_max_new_tokens),
    }


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    output_parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_parent, exist_ok=True)
    done = completed_ids(args.output)
    questions = [
        item
        for index, item in enumerate(load_questions(args.input))
        if index % args.num_shards == args.shard_index
    ]
    if args.limit is not None:
        questions = questions[: args.limit]
    components = create_components(args)

    for item in questions:
        if item.get("id") in done:
            continue
        result = None
        for _ in range(max(1, args.query_retries)):
            result = run_one(item, components, args)
            if result["arbgraph_meta"]["status"] == "success":
                break
        with open(args.output, "a", encoding="utf-8") as target:
            target.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
