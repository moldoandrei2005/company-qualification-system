from src.deduplicator import deduplicate_companies
from src.normalizer import normalize_company


def test_exact_domain_duplicates_are_merged():
    companies = [
        normalize_company(
            {
                "operational_name": "Example",
                "website": "example.com",
                "address": {"country_code": "de"},
                "employee_count": None,
                "business_model": ["B2B"],
                "core_offerings": ["Payroll"],
            },
            source_index=0,
        ),
        normalize_company(
            {
                "operational_name": "Example",
                "website": "https://www.example.com",
                "address": {"country_code": "de"},
                "employee_count": 75,
                "business_model": ["SaaS"],
                "core_offerings": ["Recruiting"],
            },
            source_index=1,
        ),
    ]

    result = deduplicate_companies(companies)

    assert result.original_count == 2
    assert result.unique_count == 1
    assert result.removed_count == 1

    merged = result.companies[0]

    assert merged.employee_count == 75
    assert merged.business_model == ["SaaS", "B2B"]
    assert set(merged.core_offerings) == {
        "Payroll",
        "Recruiting",
    }


def test_localized_brand_domains_are_merged():
    companies = [
        normalize_company(
            {
                "operational_name": "Sesame HR",
                "website": "sesamehr.es",
                "address": {"country_code": "es"},
                "employee_count": 373,
            },
            source_index=0,
        ),
        normalize_company(
            {
                "operational_name": "Sesame HR",
                "website": "sesamehr.com",
                "address": {"country_code": "es"},
                "employee_count": None,
            },
            source_index=1,
        ),
    ]

    result = deduplicate_companies(companies)

    assert result.unique_count == 1
    assert result.companies[0].employee_count == 373
    assert result.merged_groups[0].reason == (
        "same_name_country_and_branded_domains"
    )


def test_unrelated_domains_are_not_merged():
    companies = [
        normalize_company(
            {
                "operational_name": "Versar",
                "website": "jmwaller.com",
                "address": {"country_code": "us"},
            },
            source_index=0,
        ),
        normalize_company(
            {
                "operational_name": "Versar",
                "website": "geo-marine.com",
                "address": {"country_code": "us"},
            },
            source_index=1,
        ),
    ]

    result = deduplicate_companies(companies)

    assert result.unique_count == 2
    assert len(result.ambiguous_groups) == 1


def test_conflicting_known_values_become_unknown():
    companies = [
        normalize_company(
            {
                "operational_name": "Example",
                "website": "example.com",
                "address": {"country_code": "de"},
                "employee_count": 100,
            },
            source_index=0,
        ),
        normalize_company(
            {
                "operational_name": "Example",
                "website": "example.com",
                "address": {"country_code": "de"},
                "employee_count": 250,
            },
            source_index=1,
        ),
    ]

    result = deduplicate_companies(companies)

    assert result.companies[0].employee_count is None
    assert (
        result.merged_groups[0]
        .conflicts["employee_count"]
        == (100, 250)
    )