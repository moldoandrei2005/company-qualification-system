from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FilterStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class HardFilter(StrictModel):
    field: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    value: Any


class FilterEvaluation(StrictModel):
    hard_filter: HardFilter
    status: FilterStatus
    reason: str
    evidence: Any | None = None


class CompanyFilterResult(StrictModel):
    status: FilterStatus
    evaluations: list[FilterEvaluation] = Field(
        default_factory=list
    )


class NaicsClassification(StrictModel):
    code: str | None = None
    label: str | None = None


class NormalizedCompany(StrictModel):
    source_index: int | None = None

    website: str | None = None
    operational_name: str | None = None

    year_founded: int | None = None
    employee_count: int | None = None
    revenue: float | None = None
    is_public: bool | None = None

    address: dict[str, Any] | None = None
    location_text: str | None = None
    country_code: str | None = None

    primary_naics: NaicsClassification | None = None
    secondary_naics: list[NaicsClassification] = Field(
        default_factory=list
    )

    description: str | None = None
    business_model: list[str] = Field(
        default_factory=list
    )
    target_markets: list[str] = Field(
        default_factory=list
    )
    core_offerings: list[str] = Field(
        default_factory=list
    )

    raw: dict[str, Any] = Field(default_factory=dict)
