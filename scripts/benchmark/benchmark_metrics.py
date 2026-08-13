"""Blind paired evaluation for V1 versus V3 ranking outputs."""

import argparse
import csv
import json
import math
import random
from pathlib import Path


def load_results(path: Path) -> dict[str, dict]:
    results = {}
    for file in path.glob("*.json"):
        if file.name == "summary.json":
            continue
        payload = json.loads(file.read_text(encoding="utf-8"))
        results[payload["id"]] = payload
    return results


def company_key(row: dict) -> str:
    return str(row.get("website") or row.get("operational_name") or row.get("source_index"))


def export_blind(v1_dir: Path, v3_dir: Path, output: Path, top_k: int) -> None:
    v1, v3 = load_results(v1_dir), load_results(v3_dir)
    rng = random.Random(20260813)
    rows = []
    for query_id in sorted(v1.keys() & v3.keys()):
        query = v1[query_id]["query"]
        union = {}
        for payload in (v1[query_id], v3[query_id]):
            for result in payload["results"][:top_k]:
                key = company_key(result)
                union.setdefault(key, {
                    "query_id": query_id,
                    "query": query,
                    "company_key": key,
                    "operational_name": result.get("operational_name"),
                    "website": result.get("website"),
                    "company_profile": result.get("company_profile", ""),
                    "relevance": "",
                    "notes": "",
                })
        values = list(union.values())
        rng.shuffle(values)
        rows.extend(values)
    if not rows:
        raise ValueError("No shared V1/V3 query results were found.")
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} blind judgments to {output}")


def dcg(labels: list[int]) -> float:
    return sum((2 ** label - 1) / math.log2(rank + 2) for rank, label in enumerate(labels))


def evaluate(v1_dir: Path, v3_dir: Path, labels_path: Path, output: Path) -> None:
    labels = {}
    with labels_path.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["relevance"] not in {"0", "1", "2"}:
                raise ValueError(f"Missing/invalid label for {row['query_id']} / {row['company_key']}")
            labels[(row["query_id"], row["company_key"])] = int(row["relevance"])
    systems = {"v1": load_results(v1_dir), "v3": load_results(v3_dir)}
    report = {}
    for name, queries in systems.items():
        per_query = []
        for query_id, payload in sorted(queries.items()):
            ranked_labels = [
                labels.get((query_id, company_key(row)), 0)
                for row in payload["results"][:10]
            ]
            ideal = sorted(
                [value for (qid, _), value in labels.items() if qid == query_id],
                reverse=True,
            )[:10]
            first = next((index + 1 for index, value in enumerate(ranked_labels) if value == 2), None)
            per_query.append({
                "query_id": query_id,
                "precision_at_5": sum(v == 2 for v in ranked_labels[:5]) / 5,
                "precision_at_10": sum(v == 2 for v in ranked_labels) / 10,
                "ndcg_at_10": dcg(ranked_labels) / dcg(ideal) if dcg(ideal) else 0.0,
                "mrr": 1 / first if first else 0.0,
                "seconds": payload.get("elapsed_seconds", 0.0),
                "pairs": payload.get("cross_encoder_pairs", 0),
            })
        report[name] = {
            "query_count": len(per_query),
            "precision_at_5": sum(x["precision_at_5"] for x in per_query) / len(per_query),
            "precision_at_10": sum(x["precision_at_10"] for x in per_query) / len(per_query),
            "ndcg_at_10": sum(x["ndcg_at_10"] for x in per_query) / len(per_query),
            "mrr": sum(x["mrr"] for x in per_query) / len(per_query),
            "total_seconds": sum(x["seconds"] for x in per_query),
            "total_pairs": sum(x["pairs"] for x in per_query),
            "per_query": per_query,
        }
    paired = {}
    rng = random.Random(20260813)
    v1_by_id = {row["query_id"]: row for row in report["v1"]["per_query"]}
    v3_by_id = {row["query_id"]: row for row in report["v3"]["per_query"]}
    shared_ids = sorted(v1_by_id.keys() & v3_by_id.keys())
    for metric in ("precision_at_5", "precision_at_10", "ndcg_at_10", "mrr"):
        differences = [v3_by_id[qid][metric] - v1_by_id[qid][metric] for qid in shared_ids]
        bootstrap_means = []
        for _ in range(10_000):
            sample = [differences[rng.randrange(len(differences))] for _ in differences]
            bootstrap_means.append(sum(sample) / len(sample))
        bootstrap_means.sort()
        paired[metric] = {
            "v3_minus_v1": sum(differences) / len(differences),
            "bootstrap_95_percent_ci": [
                bootstrap_means[249], bootstrap_means[9749]
            ],
            "v3_query_wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "v1_query_wins": sum(value < 0 for value in differences),
        }
    report["paired_comparison"] = paired
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        k: ({m: v for m, v in x.items() if m != "per_query"}
            if k in {"v1", "v3"} else x)
        for k, x in report.items()
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--v1", type=Path, required=True)
    export.add_argument("--v3", type=Path, required=True)
    export.add_argument("--output", type=Path, default=Path("blind_labels.csv"))
    export.add_argument("--top-k", type=int, default=10)
    score = sub.add_parser("score")
    score.add_argument("--v1", type=Path, required=True)
    score.add_argument("--v3", type=Path, required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--output", type=Path, default=Path("benchmark_report.json"))
    args = parser.parse_args()
    if args.command == "export":
        export_blind(args.v1, args.v3, args.output, args.top_k)
    else:
        evaluate(args.v1, args.v3, args.labels, args.output)


if __name__ == "__main__":
    main()
