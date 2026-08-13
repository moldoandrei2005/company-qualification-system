import pytest

from src.filter_registry import (
    QueryPlanValidationError,
    validate_hard_filter,
)
from src.models import HardFilter


def test_b2b_is_an_allowed_hard_filter():
    hard_filter = HardFilter(
        field="business_model",
        operator="contains",
        value="B2B",
    )

    validate_hard_filter(hard_filter)


def test_invented_hard_filter_is_rejected():
    hard_filter = HardFilter(
        field="fast_growing",
        operator="eq",
        value=True,
    )

    with pytest.raises(QueryPlanValidationError):
        validate_hard_filter(hard_filter)


def test_invalid_operator_is_rejected():
    hard_filter = HardFilter(
        field="employee_count",
        operator="contains",
        value=200,
    )

    with pytest.raises(QueryPlanValidationError):
        validate_hard_filter(hard_filter)


def test_invalid_value_shape_is_rejected_before_execution():
    with pytest.raises(QueryPlanValidationError):
        validate_hard_filter(
            HardFilter(field="is_public", operator="eq", value="false")
        )

    with pytest.raises(QueryPlanValidationError):
        validate_hard_filter(
            HardFilter(field="employee_count", operator="between", value=[200])
        )
