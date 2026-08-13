from src.filter_engine import (
    evaluate_company_filters,
    evaluate_hard_filter,
)
from src.models import FilterStatus, HardFilter
from src.normalizer import normalize_company


def make_company(**overrides):
    company = {
        "address": {"country_code": "fr"},
        "business_model": ["SaaS"],
        "is_public": False,
    }
    company.update(overrides)

    return normalize_company(company)


def test_country_in_europe_passes():
    result = evaluate_hard_filter(
        make_company(),
        HardFilter(
            field="country",
            operator="in_region",
            value="Europe",
        ),
    )

    assert result.status == FilterStatus.PASS


def test_private_filter_handles_false():
    hard_filter = HardFilter(
        field="is_public",
        operator="eq",
        value=False,
    )

    assert (
        evaluate_hard_filter(
            make_company(is_public=False),
            hard_filter,
        ).status
        == FilterStatus.PASS
    )

    assert (
        evaluate_hard_filter(
            make_company(is_public=True),
            hard_filter,
        ).status
        == FilterStatus.FAIL
    )


def test_missing_employee_count_is_unknown():
    result = evaluate_hard_filter(
        make_company(employee_count=None),
        HardFilter(
            field="employee_count",
            operator="lt",
            value=200,
        ),
    )

    assert result.status == FilterStatus.UNKNOWN


def test_numeric_contradiction_fails():
    result = evaluate_hard_filter(
        make_company(employee_count=1000),
        HardFilter(
            field="employee_count",
            operator="lt",
            value=200,
        ),
    )

    assert result.status == FilterStatus.FAIL

def test_business_model_can_pass_fail_or_be_unknown():
    hard_filter = HardFilter(
        field="business_model",
        operator="contains",
        value="B2B",
    )

    confirmed = make_company(
        business_model=[
            "Business-to-Business",
            "SaaS",
        ]
    )
    contradicted = make_company(
        business_model=["SaaS"]
    )
    missing = make_company(
        business_model=[]
    )

    assert (
        evaluate_hard_filter(
            confirmed,
            hard_filter,
        ).status
        == FilterStatus.PASS
    )

    assert (
        evaluate_hard_filter(
            contradicted,
            hard_filter,
        ).status
        == FilterStatus.FAIL
    )

    assert (
        evaluate_hard_filter(
            missing,
            hard_filter,
        ).status
        == FilterStatus.UNKNOWN
    )

def test_one_failure_fails_the_company():
    result = evaluate_company_filters(
        make_company(),
        [
            HardFilter(
                field="is_public",
                operator="eq",
                value=False,
            ),
            HardFilter(
                field="country",
                operator="eq",
                value="Romania",
            ),
        ],
    )

    assert result.status == FilterStatus.FAIL