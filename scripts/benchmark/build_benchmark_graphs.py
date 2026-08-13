"""Create and collect batched manual LLM graph-compilation requests."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.filter_registry import HARD_FILTER_REGISTRY
from src.graph_parser import parse_qualification_graph


def registry_json() -> str:
    return json.dumps({
        field: {
            "allowed_operators": sorted(definition.allowed_operators),
            "description": definition.description,
        }
        for field, definition in HARD_FILTER_REGISTRY.items()
    }, indent=2, ensure_ascii=False)


def make_prompts(queries_path: Path, template_path: Path, output: Path, batch_size: int) -> None:
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    template = template_path.read_text(encoding="utf-8").replace(
        "{{HARD_FILTER_REGISTRY}}", registry_json()
    )
    # The batch wrapper supplies each query; remove a trailing single-query placeholder.
    template = template.replace("{{USER_QUERY}}", "[Each query is supplied in the batch below]")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for number, start in enumerate(range(0, len(queries), batch_size), start=1):
        batch = queries[start:start + batch_size]
        prompt_path = output / f"batch_{number:02d}_prompt.txt"
        response_path = output / f"batch_{number:02d}_response.json"
        wrapper = f"""

BATCH COMPILATION
=================

Compile every query below independently under the rules above.
Return JSON only: one JSON array, in the same order, containing exactly
one object per query with this wrapper:

{{
  "id": "query id",
  "query": "original query unchanged",
  "graph": {{
    "root": {{...}},
    "ranking_statement": "...",
    "evidence_limitations": []
  }}
}}

QUERIES
{json.dumps(batch, indent=2, ensure_ascii=False)}
"""
        prompt_path.write_text(template.rstrip() + wrapper, encoding="utf-8")
        manifest.append({
            "batch": number,
            "prompt": str(prompt_path),
            "response": str(response_path),
            "query_ids": [item["id"] for item in batch],
        })
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Created {len(manifest)} prompts in {output}")
    for item in manifest:
        print(f"{item['prompt']} -> {item['response']}")


def collect(queries_path: Path, directory: Path, output: Path) -> None:
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    expected = {item["id"]: item["query"] for item in queries}
    compiled: dict[str, dict[str, Any]] = {}
    response_paths = sorted(directory.glob("batch_*_response.json"))
    if not response_paths:
        raise SystemExit(f"No batch response files found in {directory}")
    for path in response_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{path} must contain a JSON array")
        for item in payload:
            query_id = item["id"]
            if query_id not in expected:
                raise ValueError(f"Unknown query id {query_id!r} in {path}")
            if item["query"] != expected[query_id]:
                raise ValueError(f"Query text changed for {query_id} in {path}")
            parse_qualification_graph(
                original_query=item["query"], llm_response=item["graph"]
            )
            if query_id in compiled:
                raise ValueError(f"Duplicate query id {query_id}")
            compiled[query_id] = item
    missing = sorted(set(expected) - set(compiled))
    if missing:
        raise ValueError(f"Missing compiled graphs: {missing}")
    ordered = [compiled[item["id"]] for item in queries]
    output.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Validated and wrote {len(ordered)} graphs to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make-prompts")
    make.add_argument("--queries", type=Path, required=True)
    make.add_argument("--template", type=Path, required=True)
    make.add_argument("--directory", type=Path, required=True)
    make.add_argument("--batch-size", type=int, default=10)
    merge = sub.add_parser("collect")
    merge.add_argument("--queries", type=Path, required=True)
    merge.add_argument("--directory", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "make-prompts":
        make_prompts(args.queries, args.template, args.directory, args.batch_size)
    else:
        collect(args.queries, args.directory, args.output)


if __name__ == "__main__":
    main()
