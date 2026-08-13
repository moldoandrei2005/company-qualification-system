"""Run the 12 assignment queries using cached, validated graph plans."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.deduplicator import deduplicate_companies
from src.graph_evaluator import collect_semantic_nodes, rank_companies_with_graph
from src.graph_parser import parse_qualification_graph
from src.pipeline import load_companies_jsonl
from src.ranker import PretrainedCrossEncoder


ROOT = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-id", help="Run only one cached query ID.")
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    plans = json.loads(
        (ROOT / "data" / "qualification_graphs.json").read_text(encoding="utf-8")
    )
    if args.query_id:
        plans = [plan for plan in plans if plan["id"] == args.query_id]
        if not plans:
            raise SystemExit(f"Unknown query ID: {args.query_id}")

    companies = deduplicate_companies(
        load_companies_jsonl(ROOT / "data" / "companies.jsonl")
    ).companies
    model = PretrainedCrossEncoder()
    output_directory = ROOT / "outputs" / "batch"
    output_directory.mkdir(parents=True, exist_ok=True)

    summary = []
    for plan in plans:
        graph = parse_qualification_graph(
            original_query=plan["query"], llm_response=plan["graph"]
        )
        started = perf_counter()
        result = rank_companies_with_graph(
            companies,
            graph,
            model if collect_semantic_nodes(graph.root) else None,
            batch_size=args.batch_size,
            show_progress_bar=not args.no_progress,
        )
        elapsed = perf_counter() - started
        rows = [
            {
                "rank": rank,
                "operational_name": item.company.operational_name,
                "website": item.company.website,
                "score": item.graph_score,
                "status": item.graph_status.value,
                "semantic_raw_scores": item.semantic_raw_scores,
                "semantic_rank_scores": item.semantic_rank_scores,
            }
            for rank, item in enumerate(result.ranked_companies, start=1)
        ]
        payload = {
            "id": plan["id"],
            "query": plan["query"],
            "graph": graph.model_dump(mode="json"),
            "elapsed_seconds": elapsed,
            "hard_logic_pruned": result.pruned_company_count,
            "cross_encoder_pairs": result.pair_count,
            "results": rows,
        }
        path = output_directory / f"{plan['id']}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary.append({key: payload[key] for key in (
            "id", "query", "elapsed_seconds", "hard_logic_pruned", "cross_encoder_pairs"
        )})
        print(
            f"{plan['id']}: pairs={result.pair_count}, "
            f"pruned={result.pruned_company_count}, seconds={elapsed:.2f}"
        )
        for rank, item in enumerate(result.ranked_companies[: args.top_k], start=1):
            print(f"  {rank:2}. {item.graph_score:.3f} {item.company.operational_name}")

    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
