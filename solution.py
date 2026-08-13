"""Command-line entry point for graph-based company qualification."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from src.deduplicator import deduplicate_companies
from src.graph_compiler import compile_qualification_graph
from src.graph_evaluator import collect_semantic_nodes, rank_companies_with_graph
from src.graph_models import QualificationGraph
from src.graph_parser import parse_qualification_graph
from src.manual_query_client import ManualQueryCompilerClient, ManualResponseRequired
from src.openai_query_client import OpenAIGraphCompilerClient
from src.pipeline import load_companies_jsonl
from src.ranker import PretrainedCrossEncoder


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "companies.jsonl"
DEFAULT_OUTPUT_DIRECTORY = ROOT / "outputs"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qualify and rank companies with a validated logic graph."
    )
    parser.add_argument("query", help="Natural-language company request.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--graph-file",
        type=Path,
        help="Use an existing graph JSON instead of compiling the query.",
    )
    parser.add_argument(
        "--compiler",
        choices=("manual", "openai"),
        default="manual",
        help="Graph compiler used when --graph-file is omitted.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def default_output_path(query: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", query.casefold()).strip("_") or "query"
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
    return DEFAULT_OUTPUT_DIRECTORY / f"{slug[:60]}_{digest}.json"


def load_graph(path: Path, query: str) -> QualificationGraph:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid graph JSON in {path}.") from error
    if isinstance(payload, dict) and "graph" in payload:
        payload = payload["graph"]
    return parse_qualification_graph(original_query=query, llm_response=payload)


def obtain_graph(arguments: argparse.Namespace) -> QualificationGraph:
    if arguments.graph_file:
        return load_graph(arguments.graph_file, arguments.query)
    client = (
        OpenAIGraphCompilerClient()
        if arguments.compiler == "openai"
        else ManualQueryCompilerClient()
    )
    return compile_qualification_graph(arguments.query, client)


def serialize_ranked(rank: int, result: Any) -> dict[str, Any]:
    company = result.company
    return {
        "rank": rank,
        "graph_score": result.graph_score,
        "graph_status": result.graph_status.value,
        "unknown_nodes": result.unknown_nodes,
        "failed_nodes": result.failed_nodes,
        "semantic_raw_scores": result.semantic_raw_scores,
        "semantic_rank_scores": result.semantic_rank_scores,
        "root_evaluation": result.root_evaluation.model_dump(mode="json"),
        **company.model_dump(mode="json", exclude={"raw"}),
    }


def run(arguments: argparse.Namespace) -> Path:
    graph = obtain_graph(arguments)
    companies = load_companies_jsonl(arguments.data)
    deduplication = deduplicate_companies(companies)
    semantic_count = len(collect_semantic_nodes(graph.root))

    print("\n# PIPELINE SUMMARY\n")
    print(f"Query:                {arguments.query}")
    print(f"Original companies:   {deduplication.original_count}")
    print(f"Unique companies:     {deduplication.unique_count}")
    print(f"Duplicates removed:   {deduplication.removed_count}")
    print(f"Semantic graph leaves:{semantic_count:5}")

    model = None
    if semantic_count:
        print("\nLoading cross-encoder...")
        model = PretrainedCrossEncoder()

    print("Evaluating qualification graph...")
    started = perf_counter()
    ranking = rank_companies_with_graph(
        deduplication.companies,
        graph,
        model,
        batch_size=arguments.batch_size,
        show_progress_bar=not arguments.no_progress,
    )
    seconds = perf_counter() - started

    print(f"\nRanking completed in {seconds:.2f} seconds.")
    print(f"Hard-logic pruned:    {ranking.pruned_company_count}")
    print(f"Semantically scored: {ranking.retained_company_count}")
    print(f"Cross-encoder pairs: {ranking.pair_count}")

    output_path = arguments.output or default_output_path(arguments.query)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "query": arguments.query,
        "graph": graph.model_dump(mode="json"),
        "metrics": {
            "original_companies": deduplication.original_count,
            "unique_companies": deduplication.unique_count,
            "duplicates_removed": deduplication.removed_count,
            "hard_logic_pruned": ranking.pruned_company_count,
            "retained_companies": ranking.retained_company_count,
            "semantic_nodes": ranking.semantic_node_count,
            "cross_encoder_pairs": ranking.pair_count,
            "ranking_seconds": seconds,
        },
        "deduplication": {
            "merged_groups": [asdict(group) for group in deduplication.merged_groups],
            "ambiguous_groups": [
                asdict(group) for group in deduplication.ambiguous_groups
            ],
        },
        "results": [
            serialize_ranked(rank, result)
            for rank, result in enumerate(ranking.ranked_companies, start=1)
        ],
        "pruned_companies": [
            {
                "operational_name": item.company.operational_name,
                "website": item.company.website,
                "source_index": item.company.source_index,
                "failed_nodes": item.failed_nodes,
                "root_evaluation": item.root_evaluation.model_dump(mode="json"),
            }
            for item in ranking.pruned_companies
        ],
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n# TOP {min(arguments.top_k, len(ranking.ranked_companies))} COMPANIES\n")
    for rank, result in enumerate(ranking.ranked_companies[: arguments.top_k], start=1):
        name = result.company.operational_name or "Unnamed company"
        print(
            f"{rank:2}. score={result.graph_score:6.3f} | "
            f"status={result.graph_status.value:7} | {name}"
        )
    print(f"\nResults saved to:\n{output_path}")
    return output_path


def main() -> int:
    arguments = parse_arguments()
    try:
        run(arguments)
    except ManualResponseRequired as error:
        print(error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
