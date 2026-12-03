# ArbGraph

This work was conducted at <a href="https://github.com/RUCAIBox"><strong>RUC AI Box</strong></a>, Renmin University of China.

The project repository under RUC AI Box is available at [RUCAIBox/ArbGraph](https://github.com/RUCAIBox/ArbGraph).

This repository provides a reference implementation of the core ArbGraph pipeline, a conflict-aware evidence arbitration framework for long-form retrieval-augmented generation.

The implementation includes query-aware claim processing, evidence graph construction with Support and Contradiction relations, iterative credibility arbitration, and final response generation from the credibility-filtered claim set.

## Setup

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python run_arbgraph.py \
  --input questions.json \
  --output outputs/predictions.jsonl
```

The input may be JSON or JSONL. Each record should contain at least:

```json
{
  "id": "example-1",
  "question": "Your question here"
}
```

By default, the implementation uses `Qwen/Qwen3-4B-Instruct-2507` as the backbone and retrieves evidence from the English Wikipedia API.

The main hyperparameters follow the settings reported in the paper.
