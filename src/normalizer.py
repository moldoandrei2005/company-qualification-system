import ast
import re
from typing import Any

from src.models import NaicsClassification, NormalizedCompany


BUSINESS_MODEL_ALIASES = {
    "b2b": "B2B",
    "business to business": "B2B",
    "b2c": "B2C",
    "business to consumer": "B2C",
    "saas": "SaaS",
    "software as a service": "SaaS",
}


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    return text if text else None


def _parse_structured_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value

    if not isinstance(value, str):
        return value

    text = value.strip()

    if not text or text[0] not in "[{":
        return value

    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return value


def _to_integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None

    if not number.is_integer():
        return None

    return int(number)


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        return float(
            str(value)
            .replace(",", "")
            .replace("$", "")
            .strip()
        )
    except (TypeError, ValueError):
        return None


def _to_boolean(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().casefold()

        if normalized in {"true", "yes", "public"}:
            return True

        if normalized in {"false", "no", "private"}:
            return False

    return None


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    values = value if isinstance(value, list) else [value]

    normalized_values: list[str] = []
    seen: set[str] = set()

    for item in values:
        text = _clean_text(item)

        if text is None:
            continue

        deduplication_key = text.casefold()

        if deduplication_key not in seen:
            normalized_values.append(text)
            seen.add(deduplication_key)

    return normalized_values


def _normalize_business_model(value: Any) -> list[str]:
    models = _normalize_string_list(value)

    normalized_models: list[str] = []
    seen: set[str] = set()

    for model in models:
        alias_key = re.sub(
            r"[\s_-]+",
            " ",
            model.casefold(),
        ).strip()

        normalized = BUSINESS_MODEL_ALIASES.get(
            alias_key,
            model.strip(),
        )

        if normalized.casefold() not in seen:
            normalized_models.append(normalized)
            seen.add(normalized.casefold())

    return normalized_models


def _normalize_naics_entry(value: Any) -> NaicsClassification | None:
    parsed = _parse_structured_value(value)

    if isinstance(parsed, dict):
        code_value = parsed.get("code")
        label_value = parsed.get("label")

        if isinstance(code_value, float) and code_value.is_integer():
            code = str(int(code_value))
        else:
            code = _clean_text(code_value)

        label = _clean_text(label_value)

        if code is None and label is None:
            return None

        return NaicsClassification(code=code, label=label)

    if isinstance(parsed, str):
        match = re.match(
            r"^\s*(\d{2,6})(?:\s*[-:]\s*)?(.*)$",
            parsed,
        )

        if match:
            return NaicsClassification(
                code=match.group(1),
                label=match.group(2).strip() or None,
            )

    return None


def _normalize_secondary_naics(value: Any) -> list[NaicsClassification]:
    parsed = _parse_structured_value(value)

    if parsed is None:
        return []

    entries = parsed if isinstance(parsed, list) else [parsed]

    normalized_entries = []

    for entry in entries:
        normalized = _normalize_naics_entry(entry)

        if normalized is not None:
            normalized_entries.append(normalized)

    return normalized_entries


def _normalize_address(
    value: Any,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    parsed = _parse_structured_value(value)

    if not isinstance(parsed, dict):
        return None, _clean_text(value), None

    address = dict(parsed)

    country_code = _clean_text(address.get("country_code"))

    if country_code is not None:
        country_code = country_code.upper()
        address["country_code"] = country_code

    possible_parts = [
        address.get("town"),
        address.get("region_name"),
        country_code,
    ]

    location_parts: list[str] = []
    seen: set[str] = set()

    for part in possible_parts:
        text = _clean_text(part)

        if text is None:
            continue

        key = text.casefold()

        if key not in seen:
            location_parts.append(text)
            seen.add(key)

    location_text = (
        ", ".join(location_parts)
        if location_parts
        else None
    )

    return address, location_text, country_code


def normalize_company(
    company: dict[str, Any],
    source_index: int | None = None,
) -> NormalizedCompany:
    address, location_text, country_code = _normalize_address(
        company.get("address")
    )

    return NormalizedCompany(
        source_index=source_index,
        website=_clean_text(company.get("website")),
        operational_name=_clean_text(
            company.get("operational_name")
        ),
        year_founded=_to_integer(company.get("year_founded")),
        employee_count=_to_integer(
            company.get("employee_count")
        ),
        revenue=_to_float(company.get("revenue")),
        is_public=_to_boolean(company.get("is_public")),
        address=address,
        location_text=location_text,
        country_code=country_code,
        primary_naics=_normalize_naics_entry(
            company.get("primary_naics")
        ),
        secondary_naics=_normalize_secondary_naics(
            company.get("secondary_naics")
        ),
        description=_clean_text(company.get("description")),
        business_model=_normalize_business_model(
            company.get("business_model")
        ),
        target_markets=_normalize_string_list(
            company.get("target_markets")
        ),
        core_offerings=_normalize_string_list(
            company.get("core_offerings")
        ),
        raw=company,
    )

def normalize_business_model_values(value: Any) -> list[str]:
    return _normalize_business_model(value)