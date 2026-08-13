from operator import eq, ge, gt, le, lt
from typing import Any

from src.filter_registry import (
    HARD_FILTER_REGISTRY,
    validate_hard_filter,
)
from src.models import (
    CompanyFilterResult,
    FilterEvaluation,
    FilterStatus,
    HardFilter,
    NormalizedCompany,
)
from src.normalizer import normalize_business_model_values


REGION_COUNTRY_CODES = {
    "europe": frozenset(
        """
        AL AD AM AT AZ BY BE BA BG HR CY CZ DK EE FI FR GE
        DE GR HU IS IE IT XK LV LI LT LU MT MD MC ME NL MK
        NO PL PT RO RU SM RS SK SI ES SE CH TR UA GB VA
        """.split()
    ),
    "scandinavia": frozenset({"DK", "NO", "SE"}),
    "nordics": frozenset({"DK", "FI", "IS", "NO", "SE"}),
    "eu": frozenset(
        """
        AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT
        LU MT NL PL PT RO SK SI ES SE
        """.split()
    ),
    "european union": frozenset(
        """
        AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT
        LU MT NL PL PT RO SK SI ES SE
        """.split()
    ),
}


COUNTRY_ALIASES = {
    "romania": "RO",
    "france": "FR",
    "germany": "DE",
    "deutschland": "DE",
    "switzerland": "CH",
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "u.s.": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "sweden": "SE",
    "norway": "NO",
    "denmark": "DK",
    "finland": "FI",
    "iceland": "IS",
}


NUMERIC_OPERATORS = {
    "eq": eq,
    "gt": gt,
    "gte": ge,
    "lt": lt,
    "lte": le,
}


def _make_evaluation(
    hard_filter: HardFilter,
    status: FilterStatus,
    reason: str,
    evidence: Any = None,
) -> FilterEvaluation:
    return FilterEvaluation(
        hard_filter=hard_filter,
        status=status,
        reason=reason,
        evidence=evidence,
    )


def _unknown(
    hard_filter: HardFilter,
    reason: str,
) -> FilterEvaluation:
    return _make_evaluation(
        hard_filter=hard_filter,
        status=FilterStatus.UNKNOWN,
        reason=reason,
    )


def _from_condition(
    hard_filter: HardFilter,
    condition: bool,
    evidence: Any,
) -> FilterEvaluation:
    definition = HARD_FILTER_REGISTRY[hard_filter.field]

    if condition:
        return _make_evaluation(
            hard_filter,
            FilterStatus.PASS,
            "The structured data satisfies the filter.",
            evidence,
        )

    if definition.mismatch_is_failure:
        return _make_evaluation(
            hard_filter,
            FilterStatus.FAIL,
            "The structured data contradicts the filter.",
            evidence,
        )

    return _make_evaluation(
        hard_filter,
        FilterStatus.UNKNOWN,
        (
            "The structured data does not confirm the filter, "
            "but the field may be incomplete."
        ),
        evidence,
    )


def _normalize_country(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("A country value must be text.")

    normalized = value.strip().casefold()

    if len(normalized) == 2 and normalized.isalpha():
        return normalized.upper()

    country_code = COUNTRY_ALIASES.get(normalized)

    if country_code is None:
        raise ValueError(f"Unsupported country: {value!r}")

    return country_code


def _evaluate_country(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    actual = company.country_code

    if actual is None:
        return _unknown(
            hard_filter,
            "The company's country is missing.",
        )

    expected = hard_filter.value
    operator = hard_filter.operator

    if operator == "eq":
        condition = actual == _normalize_country(expected)

    elif operator == "not_eq":
        condition = actual != _normalize_country(expected)

    elif operator in {"in", "not_in"}:
        if not isinstance(expected, list):
            raise ValueError(
                f"{operator!r} requires a list of countries."
            )

        expected_codes = {
            _normalize_country(country)
            for country in expected
        }

        condition = actual in expected_codes

        if operator == "not_in":
            condition = not condition

    elif operator in {"in_region", "not_in_region"}:
        if not isinstance(expected, str):
            raise ValueError("A region must be text.")

        region_codes = REGION_COUNTRY_CODES.get(
            expected.strip().casefold()
        )

        if region_codes is None:
            raise ValueError(
                f"Unsupported region: {expected!r}"
            )

        condition = actual in region_codes

        if operator == "not_in_region":
            condition = not condition

    else:
        raise ValueError(
            f"Unsupported country operator: {operator!r}"
        )

    return _from_condition(
        hard_filter,
        condition,
        evidence=actual,
    )


def _evaluate_numeric(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    actual = getattr(company, hard_filter.field)

    if actual is None:
        return _unknown(
            hard_filter,
            f"{hard_filter.field} is missing.",
        )

    expected = hard_filter.value

    if hard_filter.operator == "between":
        if (
            not isinstance(expected, list)
            or len(expected) != 2
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in expected
            )
        ):
            raise ValueError(
                "'between' requires [minimum, maximum]."
            )

        minimum, maximum = expected
        condition = minimum <= actual <= maximum

    else:
        if (
            not isinstance(expected, (int, float))
            or isinstance(expected, bool)
        ):
            raise ValueError(
                f"{hard_filter.field} requires a number."
            )

        operation = NUMERIC_OPERATORS[hard_filter.operator]
        condition = operation(actual, expected)

    return _from_condition(
        hard_filter,
        condition,
        evidence=actual,
    )


def _evaluate_public_status(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    if company.is_public is None:
        return _unknown(
            hard_filter,
            "The public-company status is missing.",
        )

    if not isinstance(hard_filter.value, bool):
        raise ValueError(
            "is_public requires either true or false."
        )

    return _from_condition(
        hard_filter,
        company.is_public == hard_filter.value,
        evidence=company.is_public,
    )


def _evaluate_business_model(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    if not company.business_model:
        return _unknown(
            hard_filter,
            "The business model is missing.",
        )

    expected_models = normalize_business_model_values(
        hard_filter.value
    )

    if not expected_models:
        raise ValueError(
            "At least one business model is required."
        )

    actual = {
        value.casefold()
        for value in company.business_model
    }
    expected = {
        value.casefold()
        for value in expected_models
    }

    if hard_filter.operator == "contains":
        if len(expected) != 1:
            raise ValueError(
                "'contains' requires exactly one value."
            )

        condition = next(iter(expected)) in actual

    elif hard_filter.operator == "contains_all":
        condition = expected.issubset(actual)

    elif hard_filter.operator == "not_contains":
        condition = actual.isdisjoint(expected)

    else:
        raise ValueError(
            f"Unsupported business-model operator: "
            f"{hard_filter.operator!r}"
        )

    return _from_condition(
        hard_filter,
        condition,
        evidence=company.business_model,
    )


def _normalize_naics_code(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    return str(value).strip()


def _evaluate_naics(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    classifications = []

    if company.primary_naics is not None:
        classifications.append(company.primary_naics)

    classifications.extend(company.secondary_naics)

    actual_codes = {
        classification.code
        for classification in classifications
        if classification.code is not None
    }

    if not actual_codes:
        return _unknown(
            hard_filter,
            "No NAICS classification is available.",
        )

    expected = hard_filter.value

    if hard_filter.operator == "eq":
        condition = (
            _normalize_naics_code(expected)
            in actual_codes
        )

    elif hard_filter.operator == "in":
        if not isinstance(expected, list):
            raise ValueError(
                "'in' requires a list of NAICS codes."
            )

        expected_codes = {
            _normalize_naics_code(code)
            for code in expected
        }

        condition = bool(
            actual_codes.intersection(expected_codes)
        )

    elif hard_filter.operator == "starts_with_any":
        values = expected if isinstance(expected, list) else [expected]

        prefixes = [
            _normalize_naics_code(value)
            for value in values
        ]

        condition = any(
            code.startswith(prefix)
            for code in actual_codes
            for prefix in prefixes
        )

    else:
        raise ValueError(
            f"Unsupported NAICS operator: "
            f"{hard_filter.operator!r}"
        )

    return _from_condition(
        hard_filter,
        condition,
        evidence=sorted(actual_codes),
    )


def evaluate_hard_filter(
    company: NormalizedCompany,
    hard_filter: HardFilter,
) -> FilterEvaluation:
    validate_hard_filter(hard_filter)

    if hard_filter.field == "country":
        return _evaluate_country(company, hard_filter)

    if hard_filter.field == "is_public":
        return _evaluate_public_status(company, hard_filter)

    if hard_filter.field in {
        "employee_count",
        "revenue",
        "year_founded",
    }:
        return _evaluate_numeric(company, hard_filter)

    if hard_filter.field == "business_model":
        return _evaluate_business_model(company, hard_filter)

    if hard_filter.field == "naics_code":
        return _evaluate_naics(company, hard_filter)

    raise ValueError(
        f"No evaluator exists for {hard_filter.field!r}."
    )


def evaluate_company_filters(
    company: NormalizedCompany,
    hard_filters: list[HardFilter],
) -> CompanyFilterResult:
    evaluations = [
        evaluate_hard_filter(company, hard_filter)
        for hard_filter in hard_filters
    ]

    statuses = {
        evaluation.status
        for evaluation in evaluations
    }

    if FilterStatus.FAIL in statuses:
        status = FilterStatus.FAIL
    elif FilterStatus.UNKNOWN in statuses:
        status = FilterStatus.UNKNOWN
    else:
        status = FilterStatus.PASS

    return CompanyFilterResult(
        status=status,
        evaluations=evaluations,
    )
