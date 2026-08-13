# Company Qualification System

A hybrid company-ranking pipeline that converts a natural-language request
into validated logic, applies deterministic constraints, and uses a small
pretrained cross-encoder only for the remaining semantic requirements.

The project was built for the company-qualification assignment described in
[WRITEUP.md](WRITEUP.md). It returns an ordered list rather than treating
semantic scores as calibrated probabilities.

## Architecture

```text
User query
    |
    v
LLM query compiler (one call per query)
    |
    v
Validated qualification graph: hard_filter / semantic / all / any
    |
    v
Normalize and deduplicate company profiles
    |
    v
Deterministic hard-logic pruning
    |
    v
MS MARCO MiniLM cross-encoder on retained semantic pairs
    |
    v
ALL/ANY score aggregation and ordered results
```

This avoids one large-LLM call per company while preserving explicit
constraints and Boolean query structure.

## Requirements

- Python 3.12
- Internet access on the first semantic run to download
  `cross-encoder/ms-marco-MiniLM-L6-v2`
- An OpenAI API key only for the optional API compiler

## Installation

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run an arbitrary query

No API key is required. The first run creates a prompt and shows where its JSON
response must be saved. After saving it, run the same command again.

```powershell
python solution.py "Logistics companies in Romania"
```

Use an existing graph:

```powershell
python solution.py "Logistics companies in Romania" --graph-file graph.json
```

Use the optional OpenAI compiler:

```powershell
$env:OPENAI_API_KEY = "your-key"
python solution.py "Logistics companies in Romania" --compiler openai
```

Useful options:

```text
--data PATH          Alternative JSONL dataset
--output PATH        Output JSON path
--top-k N            Terminal result count (default: 25)
--batch-size N       Cross-encoder batch size (default: 32)
--no-progress        Disable progress bars
```

Generated files go to `outputs/`, which Git ignores.

## Run the 12 assignment queries

```powershell
python run_batch.py --no-progress
python run_batch.py --query-id q12_ev_battery_components --no-progress
```

## Tests

```powershell
python -m pytest -q
```

Tests cover normalization, deduplication, filters, graph models, parsing,
validation, pruning, and aggregation. They use fake predictors and do not
download the cross-encoder.

## Benchmark

`benchmarks/` contains the frozen 50-query V1/V3 graph sets and compact run
summaries. V3 reduced runtime and model pairs but sometimes merged independent
requirements and harmed role fidelity, so V1 was retained. See
[benchmarks/README.md](benchmarks/README.md) and [WRITEUP.md](WRITEUP.md).

## Limitations

- Cross-encoder scores are query-relative ranks, not probabilities.
- The system orders retained candidates even when no true match exists.
- Missing structured data remains `UNKNOWN` to protect recall.
- MS MARCO can confuse adjacent roles such as supplier versus buyer.
- Actual Precision@K requires labelled relevance judgements.
- Website verification is proposed future enrichment, not currently executed.

## Data and licensing

The code is released under the MIT License. The company dataset was provided
with the assignment; verify its redistribution terms before publishing. If
redistribution is not permitted, remove `data/companies.jsonl` and document
where reviewers should place it.

