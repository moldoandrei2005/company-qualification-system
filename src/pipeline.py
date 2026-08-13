import json
from pathlib import Path
from typing import Any

from src.models import NormalizedCompany
from src.normalizer import normalize_company


def load_companies_jsonl(
    path: str | Path,
) -> list[NormalizedCompany]:
    file_path = Path(path)
    companies: list[NormalizedCompany] = []

    with file_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                raw_company: Any = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {file_path}."
                ) from error

            if not isinstance(raw_company, dict):
                raise ValueError(
                    f"Company on line {line_number} "
                    "must be a JSON object."
                )

            companies.append(
                normalize_company(
                    raw_company,
                    source_index=len(companies),
                )
            )

    return companies
