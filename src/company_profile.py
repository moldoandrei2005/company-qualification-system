from src.models import (
    NaicsClassification,
    NormalizedCompany,
)


MAX_DESCRIPTION_CHARACTERS = 1500
MAX_OFFERINGS = 15
MAX_TARGET_MARKETS = 10


def _truncate(text: str, maximum: int) -> str:
    if len(text) <= maximum:
        return text

    return text[: maximum - 3].rstrip() + "..."


def _format_list(
    values: list[str],
    maximum_items: int,
) -> str | None:
    cleaned = [
        value.strip()
        for value in values
        if value.strip()
    ]

    if not cleaned:
        return None

    return "; ".join(cleaned[:maximum_items])


def _format_naics(
    classification: NaicsClassification,
) -> str | None:
    if classification.code and classification.label:
        return (
            f"{classification.code} - "
            f"{classification.label}"
        )

    return classification.label or classification.code


def build_company_profile(
    company: NormalizedCompany,
) -> str:
    lines: list[str] = []

    def add(label: str, value: object | None) -> None:
        if value is not None and str(value).strip():
            lines.append(f"{label}: {value}")

    add("Company", company.operational_name)

    offerings = _format_list(
        company.core_offerings,
        MAX_OFFERINGS,
    )
    add("Core offerings", offerings)

    if company.description:
        add(
            "Description",
            _truncate(
                company.description,
                MAX_DESCRIPTION_CHARACTERS,
            ),
        )

    if company.primary_naics:
        add(
            "Primary industry",
            _format_naics(company.primary_naics),
        )

    secondary_industries = [
        formatted
        for classification in company.secondary_naics
        if (formatted := _format_naics(classification))
    ]
    add(
        "Secondary industries",
        "; ".join(secondary_industries) or None,
    )

    add(
        "Business model",
        _format_list(
            company.business_model,
            len(company.business_model),
        ),
    )

    add(
        "Target markets",
        _format_list(
            company.target_markets,
            MAX_TARGET_MARKETS,
        ),
    )

    add(
        "Location",
        company.location_text or company.country_code,
    )
    add("Employee count", company.employee_count)
    add("Year founded", company.year_founded)

    if company.is_public is not None:
        add(
            "Publicly traded",
            "yes" if company.is_public else "no",
        )

    add("Website", company.website)

    return "\n".join(lines)