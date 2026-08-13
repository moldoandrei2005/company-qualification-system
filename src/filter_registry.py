from dataclasses import dataclass

from src.models import HardFilter


@dataclass(frozen=True)
class HardFilterDefinition:
    allowed_operators: frozenset[str]
    description: str
    mismatch_is_failure: bool = True


HARD_FILTER_REGISTRY = {
    "country": HardFilterDefinition(
        allowed_operators=frozenset(
            {
                "eq",
                "not_eq",
                "in",
                "not_in",
                "in_region",
                "not_in_region",
            }
        ),
        description="Company's normalized primary country.",
    ),
    "is_public": HardFilterDefinition(
        allowed_operators=frozenset({"eq"}),
        description="Whether the company is publicly traded.",
    ),
    "employee_count": HardFilterDefinition(
        allowed_operators=frozenset(
            {"eq", "gt", "gte", "lt", "lte", "between"}
        ),
        description="Estimated employee count.",
    ),
    "revenue": HardFilterDefinition(
        allowed_operators=frozenset(
            {"eq", "gt", "gte", "lt", "lte", "between"}
        ),
        description="Estimated annual revenue in USD.",
    ),
    "year_founded": HardFilterDefinition(
        allowed_operators=frozenset(
            {"eq", "gt", "gte", "lt", "lte", "between"}
        ),
        description="Year in which the company was founded.",
    ),
    "business_model": HardFilterDefinition(
        allowed_operators=frozenset(
            {"contains", "contains_all", "not_contains"}
        ),
        description=(
            "Normalized business-model labels such as B2B or SaaS."
        ),
        # A populated normalized list is treated as known
        # structured evidence. Only a missing or empty list
        # should produce UNKNOWN.
        mismatch_is_failure=True,
    ),
    "naics_code": HardFilterDefinition(
        allowed_operators=frozenset(
            {"eq", "in", "starts_with_any"}
        ),
        description=(
            "Primary or secondary NAICS codes. Use only when an "
            "explicit code or curated mapping is available."
        ),
        mismatch_is_failure=False,
    ),
}


class QueryPlanValidationError(ValueError):
    pass


def validate_hard_filter(hard_filter: HardFilter) -> None:
    definition = HARD_FILTER_REGISTRY.get(hard_filter.field)

    if definition is None:
        raise QueryPlanValidationError(
            f"Unsupported hard-filter field: "
            f"{hard_filter.field!r}"
        )

    if hard_filter.operator not in definition.allowed_operators:
        raise QueryPlanValidationError(
            f"Operator {hard_filter.operator!r} is not allowed "
            f"for field {hard_filter.field!r}"
        )

    value = hard_filter.value
    operator = hard_filter.operator

    if hard_filter.field == "is_public" and not isinstance(value, bool):
        raise QueryPlanValidationError("is_public requires a JSON boolean.")

    if hard_filter.field in {"employee_count", "revenue", "year_founded"}:
        is_number = lambda item: isinstance(item, (int, float)) and not isinstance(item, bool)
        if operator == "between":
            valid = (
                isinstance(value, list)
                and len(value) == 2
                and all(is_number(item) for item in value)
                and value[0] <= value[1]
            )
        else:
            valid = is_number(value)
        if not valid:
            raise QueryPlanValidationError(
                f"{hard_filter.field} has an invalid numeric value."
            )

    if hard_filter.field == "country":
        expects_list = operator in {"in", "not_in"}
        valid = (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, str) and item.strip() for item in value)
            if expects_list
            else isinstance(value, str) and bool(value.strip())
        )
        if not valid:
            raise QueryPlanValidationError(
                f"country operator {operator!r} has an invalid value."
            )

    if hard_filter.field == "business_model":
        values = value if isinstance(value, list) else [value]
        valid = bool(values) and all(
            isinstance(item, str) and item.strip() for item in values
        )
        if operator == "contains" and len(values) != 1:
            valid = False
        if not valid:
            raise QueryPlanValidationError(
                f"business_model operator {operator!r} has an invalid value."
            )

    if hard_filter.field == "naics_code":
        values = value if isinstance(value, list) else [value]
        if not values or not all(
            isinstance(item, (str, int)) and not isinstance(item, bool)
            for item in values
        ):
            raise QueryPlanValidationError("naics_code has an invalid value.")
