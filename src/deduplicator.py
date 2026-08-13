import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from src.models import (
    NaicsClassification,
    NormalizedCompany,
)


@dataclass(frozen=True)
class DuplicateGroup:
    canonical_source_index: int | None
    member_source_indices: tuple[int | None, ...]
    reason: str
    websites: tuple[str, ...]
    conflicts: dict[str, tuple[Any, ...]]


@dataclass(frozen=True)
class AmbiguousDuplicateGroup:
    member_source_indices: tuple[int | None, ...]
    normalized_name: str
    country_code: str
    domains: tuple[str, ...]


@dataclass(frozen=True)
class DeduplicationResult:
    companies: list[NormalizedCompany]
    merged_groups: list[DuplicateGroup]
    ambiguous_groups: list[AmbiguousDuplicateGroup]
    original_count: int

    @property
    def unique_count(self) -> int:
        return len(self.companies)

    @property
    def removed_count(self) -> int:
        return self.original_count - self.unique_count


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)

        if left_root == right_root:
            return

        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = (
                right_root,
                left_root,
            )

        self.parent[right_root] = left_root

        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def normalize_domain(
    website: str | None,
) -> str | None:
    if not website:
        return None

    value = website.strip().casefold()

    if "://" not in value:
        value = f"//{value}"

    hostname = urlsplit(value).hostname

    if not hostname:
        return None

    if hostname.startswith("www."):
        hostname = hostname[4:]

    return hostname.rstrip(".") or None


def normalize_company_name(
    name: str | None,
) -> str | None:
    if not name:
        return None

    ascii_name = (
        unicodedata.normalize("NFKD", name)
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )

    normalized = re.sub(
        r"[^a-z0-9]+",
        "",
        ascii_name,
    )

    return normalized or None


def _domain_matches_name(
    domain: str,
    normalized_name: str,
) -> bool:
    # The first hostname component represents the
    # brand for the primary domains in this dataset.
    first_label = domain.split(".", maxsplit=1)[0]

    normalized_label = normalize_company_name(
        first_label
    )

    if not normalized_label:
        return False

    # Avoid matching very short generic labels.
    if len(normalized_label) < 5:
        return False

    return (
        normalized_label == normalized_name
        or normalized_label in normalized_name
        or normalized_name in normalized_label
    )


def _union_group(
    disjoint_set: _DisjointSet,
    positions: list[int],
) -> None:
    if len(positions) < 2:
        return

    first = positions[0]

    for position in positions[1:]:
        disjoint_set.union(first, position)


def _completeness_score(
    company: NormalizedCompany,
) -> tuple[int, int, int]:
    fields = [
        company.website,
        company.operational_name,
        company.year_founded,
        company.employee_count,
        company.revenue,
        company.is_public,
        company.address,
        company.primary_naics,
        company.description,
        company.business_model,
        company.target_markets,
        company.core_offerings,
    ]

    present_count = sum(
        value is not None and value != [] and value != ""
        for value in fields
    )

    description_length = len(
        company.description or ""
    )

    source_index = (
        company.source_index
        if company.source_index is not None
        else 1_000_000_000
    )

    # The negative value prefers the lowest source
    # index when completeness is tied.
    return (
        present_count,
        description_length,
        -source_index,
    )


def _unique_strings(
    values: list[str],
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()

    for value in values:
        cleaned = value.strip()

        if not cleaned:
            continue

        key = cleaned.casefold()

        if key in seen:
            continue

        seen.add(key)
        output.append(cleaned)

    return output


def _merge_string_field(
    companies: list[NormalizedCompany],
    field: str,
) -> list[str]:
    values: list[str] = []

    for company in companies:
        values.extend(getattr(company, field))

    return _unique_strings(values)


def _merge_scalar(
    companies: list[NormalizedCompany],
    field: str,
    conflicts: dict[str, tuple[Any, ...]],
) -> Any | None:
    unique_values: list[Any] = []

    for company in companies:
        value = getattr(company, field)

        if value is None:
            continue

        if value not in unique_values:
            unique_values.append(value)

    if not unique_values:
        return None

    if len(unique_values) == 1:
        return unique_values[0]

    conflicts[field] = tuple(unique_values)

    # Conflicting known evidence must not become a
    # confident deterministic value.
    return None


def _naics_key(
    classification: NaicsClassification,
) -> tuple[str | None, str | None]:
    return (
        classification.code,
        classification.label,
    )


def _merge_naics(
    companies: list[NormalizedCompany],
    representative: NormalizedCompany,
    conflicts: dict[str, tuple[Any, ...]],
) -> tuple[
    NaicsClassification | None,
    list[NaicsClassification],
]:
    primary_candidates: list[
        NaicsClassification
    ] = []

    all_classifications: list[
        NaicsClassification
    ] = []

    for company in companies:
        if company.primary_naics:
            primary_candidates.append(
                company.primary_naics
            )
            all_classifications.append(
                company.primary_naics
            )

        all_classifications.extend(
            company.secondary_naics
        )

    unique_classifications: list[
        NaicsClassification
    ] = []
    seen: set[tuple[str | None, str | None]] = set()

    for classification in all_classifications:
        key = _naics_key(classification)

        if key in seen:
            continue

        seen.add(key)
        unique_classifications.append(
            classification
        )

    unique_primary_keys = {
        _naics_key(classification)
        for classification in primary_candidates
    }

    if len(unique_primary_keys) > 1:
        conflicts["primary_naics"] = tuple(
            {
                "code": classification.code,
                "label": classification.label,
            }
            for classification in primary_candidates
        )

    primary = representative.primary_naics

    if primary is None and primary_candidates:
        primary = primary_candidates[0]

    primary_key = (
        _naics_key(primary)
        if primary is not None
        else None
    )

    secondary = [
        classification
        for classification in unique_classifications
        if _naics_key(classification) != primary_key
    ]

    return primary, secondary


def _longest_text(
    values: list[str | None],
) -> str | None:
    available = [
        value
        for value in values
        if value
    ]

    if not available:
        return None

    return max(available, key=len)


def _first_present(
    values: list[Any],
) -> Any | None:
    return next(
        (
            value
            for value in values
            if value is not None
        ),
        None,
    )


def _merge_company_group(
    companies: list[NormalizedCompany],
) -> tuple[NormalizedCompany, DuplicateGroup]:
    representative = max(
        companies,
        key=_completeness_score,
    )

    ordered_companies = [
        representative,
        *[
            company
            for company in companies
            if company is not representative
        ],
    ]

    conflicts: dict[str, tuple[Any, ...]] = {}

    websites = tuple(
        _unique_strings(
            [
                company.website
                for company in ordered_companies
                if company.website
            ]
        )
    )

    source_indices = tuple(
        sorted(
            (
                company.source_index
                for company in companies
                if company.source_index is not None
            )
        )
    )

    canonical_source_index = (
        source_indices[0]
        if source_indices
        else representative.source_index
    )

    primary_naics, secondary_naics = (
        _merge_naics(
            companies,
            representative,
            conflicts,
        )
    )

    merged = representative.model_copy(
        update={
            "source_index": canonical_source_index,
            "website": (
                representative.website
                or _first_present(
                    [
                        company.website
                        for company in ordered_companies
                    ]
                )
            ),
            "operational_name": (
                representative.operational_name
                or _first_present(
                    [
                        company.operational_name
                        for company in ordered_companies
                    ]
                )
            ),
            "year_founded": _merge_scalar(
                companies,
                "year_founded",
                conflicts,
            ),
            "employee_count": _merge_scalar(
                companies,
                "employee_count",
                conflicts,
            ),
            "revenue": _merge_scalar(
                companies,
                "revenue",
                conflicts,
            ),
            "is_public": _merge_scalar(
                companies,
                "is_public",
                conflicts,
            ),
            "country_code": _merge_scalar(
                companies,
                "country_code",
                conflicts,
            ),
            "address": (
                representative.address
                or _first_present(
                    [
                        company.address
                        for company in ordered_companies
                    ]
                )
            ),
            "location_text": _longest_text(
                [
                    company.location_text
                    for company in companies
                ]
            ),
            "primary_naics": primary_naics,
            "secondary_naics": secondary_naics,
            "description": _longest_text(
                [
                    company.description
                    for company in companies
                ]
            ),
            "business_model": _merge_string_field(
                ordered_companies,
                "business_model",
            ),
            "target_markets": _merge_string_field(
                ordered_companies,
                "target_markets",
            ),
            "core_offerings": _merge_string_field(
                ordered_companies,
                "core_offerings",
            ),
        }
    )

    domains = {
        domain
        for company in companies
        if (
            domain := normalize_domain(
                company.website
            )
        )
    }

    all_have_domains = all(
        normalize_domain(company.website)
        for company in companies
    )

    if len(domains) == 1 and all_have_domains:
        reason = "same_domain_and_country"
    elif len(domains) > 1:
        reason = (
            "same_name_country_and_branded_domains"
        )
    else:
        reason = "same_name_and_country"

    group = DuplicateGroup(
        canonical_source_index=canonical_source_index,
        member_source_indices=source_indices,
        reason=reason,
        websites=websites,
        conflicts=conflicts,
    )

    return merged, group


def deduplicate_companies(
    companies: list[NormalizedCompany],
) -> DeduplicationResult:
    disjoint_set = _DisjointSet(len(companies))

    by_domain_country: dict[
        tuple[str, str | None],
        list[int],
    ] = defaultdict(list)

    for position, company in enumerate(companies):
        domain = normalize_domain(company.website)

        if domain:
            by_domain_country[
                (domain, company.country_code)
            ].append(position)

    for positions in by_domain_country.values():
        _union_group(disjoint_set, positions)

    by_name_country: dict[
        tuple[str, str],
        list[int],
    ] = defaultdict(list)

    for position, company in enumerate(companies):
        normalized_name = normalize_company_name(
            company.operational_name
        )

        # Name-only matching is unsafe without a country.
        if normalized_name and company.country_code:
            by_name_country[
                (
                    normalized_name,
                    company.country_code,
                )
            ].append(position)

    ambiguous_groups: list[
        AmbiguousDuplicateGroup
    ] = []

    for (
        normalized_name,
        country_code,
    ), positions in by_name_country.items():
        if len(positions) < 2:
            continue

        domains = {
            domain
            for position in positions
            if (
                domain := normalize_domain(
                    companies[position].website
                )
            )
        }

        safe_to_merge = (
            len(domains) <= 1
            or all(
                _domain_matches_name(
                    domain,
                    normalized_name,
                )
                for domain in domains
            )
        )

        if safe_to_merge:
            _union_group(
                disjoint_set,
                positions,
            )
        else:
            ambiguous_groups.append(
                AmbiguousDuplicateGroup(
                    member_source_indices=tuple(
                        sorted(
                            companies[position]
                            .source_index
                            for position in positions
                            if companies[position]
                            .source_index
                            is not None
                        )
                    ),
                    normalized_name=normalized_name,
                    country_code=country_code,
                    domains=tuple(
                        sorted(domains)
                    ),
                )
            )

    clusters: dict[int, list[NormalizedCompany]] = (
        defaultdict(list)
    )

    for position, company in enumerate(companies):
        root = disjoint_set.find(position)
        clusters[root].append(company)

    deduplicated: list[NormalizedCompany] = []
    merged_groups: list[DuplicateGroup] = []

    for members in clusters.values():
        if len(members) == 1:
            deduplicated.append(members[0])
            continue

        merged, group = _merge_company_group(
            members
        )

        deduplicated.append(merged)
        merged_groups.append(group)

    deduplicated.sort(
        key=lambda company: (
            company.source_index
            if company.source_index is not None
            else float("inf")
        )
    )

    merged_groups.sort(
        key=lambda group: (
            group.canonical_source_index
            if group.canonical_source_index is not None
            else float("inf")
        )
    )

    return DeduplicationResult(
        companies=deduplicated,
        merged_groups=merged_groups,
        ambiguous_groups=ambiguous_groups,
        original_count=len(companies),
    )