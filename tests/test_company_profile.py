from src.company_profile import build_company_profile
from src.normalizer import normalize_company


def test_company_profile_contains_role_evidence():
    company = normalize_company(
        {
            "operational_name": "Example HR",
            "website": "example-hr.com",
            "address": {"country_code": "de"},
            "employee_count": 80,
            "is_public": False,
            "primary_naics": {
                "code": "541511",
                "label": "Custom Computer Programming",
            },
            "description": "Provides cloud HR software.",
            "business_model": ["B2B", "SaaS"],
            "target_markets": ["Human Resources"],
            "core_offerings": [
                "Applicant tracking",
                "Payroll software",
            ],
        }
    )

    profile = build_company_profile(company)

    assert "Company: Example HR" in profile
    assert "Applicant tracking" in profile
    assert "Provides cloud HR software" in profile
    assert "Business model: B2B; SaaS" in profile
    assert "Employee count: 80" in profile
    assert "Publicly traded: no" in profile


def test_company_profile_omits_missing_values():
    company = normalize_company(
        {
            "operational_name": "Minimal Company",
            "description": "A minimal profile.",
        }
    )

    profile = build_company_profile(company)

    assert "Company: Minimal Company" in profile
    assert "Employee count:" not in profile
    assert "Website:" not in profile