# Prompt benchmark

This directory preserves compact evidence for the paired 50-query prompt
comparison described in `../WRITEUP.md`.

- `queries_50.json`: frozen queries used for both variants
- `graphs_v1.json`: final V1 graphs
- `graphs_v3.json`: experimental V3 graphs
- `summary_v1.json`: V1 runtime and pair counts
- `summary_v3.json`: V3 runtime and pair counts

Large per-company outputs were excluded because they are reproducible and are
not required at runtime.

From the repository root:

```powershell
python scripts\benchmark\run_benchmark.py --graphs benchmarks\graphs_v1.json --output-dir outputs\benchmark\results_v1 --no-progress
```

The measurements evaluate efficiency and stability, not ground-truth accuracy;
authoritative relevance labels were not supplied.

