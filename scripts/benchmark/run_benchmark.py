"""Run cached qualification graphs with one shared MS MARCO model load."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    
from time import perf_counter

from src.company_profile import build_company_profile
from src.deduplicator import deduplicate_companies
from src.graph_evaluator import collect_semantic_nodes, rank_companies_with_graph
from src.graph_parser import parse_qualification_graph
from src.pipeline import load_companies_jsonl
from src.ranker import PretrainedCrossEncoder


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/companies.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    plans = json.loads(args.graphs.read_text(encoding="utf-8"))
    companies = deduplicate_companies(load_companies_jsonl(args.data)).companies
    model = PretrainedCrossEncoder()
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
        rows = []
        for rank, item in enumerate(result.ranked_companies, start=1):
            rows.append({
                "rank": rank,
                "source_index": item.company.source_index,
                "operational_name": item.company.operational_name,
                "website": item.company.website,
                "company_profile": build_company_profile(item.company),
                "score": item.graph_score,
                "status": item.graph_status.value,
            })
        payload = {
            "id": plan["id"],
            "query": plan["query"],
            "graph": graph.model_dump(mode="json"),
            "elapsed_seconds": elapsed,
            "hard_logic_pruned": result.pruned_company_count,
            "cross_encoder_pairs": result.pair_count,
            "results": rows,
        }
        (args.output_dir / f"{plan['id']}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary.append({key: payload[key] for key in (
            "id", "query", "elapsed_seconds", "hard_logic_pruned", "cross_encoder_pairs"
        )})
        print(
            f"{plan['id']}: pairs={result.pair_count}, "
            f"pruned={result.pruned_company_count}, seconds={elapsed:.2f}"
        )
        for row in rows[:args.top_k]:
            print(f"  {row['rank']:2}. {row['score']:.3f} {row['operational_name']}")

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
