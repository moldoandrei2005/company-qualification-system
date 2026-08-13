"""Create and collect blind LLM relevance-judging batches."""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


JUDGE_RULES = """You are a blind relevance judge for company search.
For every item, compare the company profile only with the user query.
Do not infer missing facts and do not compare candidates with each other.
Assign one label:
2 = clearly satisfies all material requirements;
1 = plausible/partial match or an important requirement is unproven;
0 = clearly fails, has the wrong role, or contradicts a requirement.
Return JSON only: an array of objects with candidate_id, relevance, and a
brief reason. Preserve every candidate_id exactly."""


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def make_batches(labels: Path, directory: Path, batch_size: int) -> None:
    rows = read_rows(labels)
    directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), batch_size):
        batch_number = start // batch_size + 1
        items = []
        for offset, row in enumerate(rows[start:start + batch_size]):
            candidate_id = f"j{start + offset + 1:05d}"
            row["candidate_id"] = candidate_id
            items.append({
                "candidate_id": candidate_id,
                "query": row["query"],
                "company_name": row["operational_name"],
                "company_website": row["website"],
                "company_profile": row["company_profile"],
            })
        prompt = JUDGE_RULES + "\n\nITEMS\n" + json.dumps(
            items, indent=2, ensure_ascii=False
        )
        (directory / f"judge_{batch_number:03d}_prompt.txt").write_text(
            prompt, encoding="utf-8"
        )
    with labels.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {(len(rows) + batch_size - 1) // batch_size} judge prompts.")


def collect(labels: Path, directory: Path) -> None:
    rows = read_rows(labels)
    judgments = {}
    for path in sorted(directory.glob("judge_*_response.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{path} must contain a JSON array")
        for item in payload:
            relevance = str(item["relevance"])
            if relevance not in {"0", "1", "2"}:
                raise ValueError(f"Invalid relevance in {path}: {relevance}")
            judgments[item["candidate_id"]] = (relevance, item.get("reason", ""))
    missing = [row["candidate_id"] for row in rows if row["candidate_id"] not in judgments]
    if missing:
        raise ValueError(f"Missing {len(missing)} judgments; first: {missing[:5]}")
    for row in rows:
        row["relevance"], row["notes"] = judgments[row["candidate_id"]]
    with labels.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Collected {len(rows)} relevance judgments into {labels}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make")
    make.add_argument("--labels", type=Path, required=True)
    make.add_argument("--directory", type=Path, required=True)
    make.add_argument("--batch-size", type=int, default=40)
    merge = sub.add_parser("collect")
    merge.add_argument("--labels", type=Path, required=True)
    merge.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "make":
        make_batches(args.labels, args.directory, args.batch_size)
    else:
        collect(args.labels, args.directory)


if __name__ == "__main__":
    main()
