from collections.abc import Mapping
from typing import Any

from src.graph_compiler import (
    build_graph_compiler_prompt,
    compile_qualification_graph,
)


class FakeGraphCompilerClient:
    def __init__(
        self,
        response: str | Mapping[str, Any],
    ) -> None:
        self.response = response
        self.received_system_prompt: str | None = None
        self.received_user_query: str | None = None

    def generate_query_plan(
        self,
        *,
        system_prompt: str,
        user_query: str,
    ) -> str | Mapping[str, Any]:
        self.received_system_prompt = system_prompt
        self.received_user_query = user_query

        return self.response


def test_graph_prompt_contains_registry_and_query():
    prompt = build_graph_compiler_prompt(
        "Logistic companies in Romania"
    )

    assert "employee_count" in prompt
    assert "business_model" in prompt
    assert "Logistic companies in Romania" in prompt

    assert "{{HARD_FILTER_REGISTRY}}" not in prompt
    assert "{{USER_QUERY}}" not in prompt


def test_compile_qualification_graph():
    response = {
        "root": {
            "type": "all",
            "children": [
                {
                    "type": "hard_filter",
                    "field": "country",
                    "operator": "eq",
                    "value": "RO",
                },
                {
                    "type": "semantic",
                    "id": "logistics_provider",
                    "statement": (
                        "The company directly transports, "
                        "forwards, stores, distributes, or "
                        "delivers goods for external customers."
                    ),
                    "website_verifiable": True,
                },
            ],
        },
        "ranking_statement": (
            "Rank Romanian companies that directly "
            "provide logistics services."
        ),
        "evidence_limitations": [],
    }

    client = FakeGraphCompilerClient(response)

    graph = compile_qualification_graph(
        "Logistic companies in Romania",
        client,
    )

    assert graph.original_query == (
        "Logistic companies in Romania"
    )
    assert graph.root.type == "all"

    assert client.received_user_query == (
        "Logistic companies in Romania"
    )

    assert client.received_system_prompt is not None
    assert "ALLOWED HARD FILTERS" in (
        client.received_system_prompt
    )


def test_compiler_preserves_nested_logic():
    response = {
        "root": {
            "type": "all",
            "children": [
                {
                    "type": "any",
                    "children": [
                        {
                            "type": "semantic",
                            "id": "manufacturer",
                            "statement": (
                                "The company manufactures "
                                "physical battery components."
                            ),
                            "website_verifiable": True,
                        },
                        {
                            "type": "semantic",
                            "id": "supplier",
                            "statement": (
                                "The company supplies "
                                "physical battery components."
                            ),
                            "website_verifiable": True,
                        },
                    ],
                },
                {
                    "type": "semantic",
                    "id": "battery_relevance",
                    "statement": (
                        "The components are used in "
                        "EV battery production."
                    ),
                    "website_verifiable": True,
                },
            ],
        },
        "ranking_statement": (
            "Rank EV battery component manufacturers "
            "and suppliers."
        ),
        "evidence_limitations": [],
    }

    graph = compile_qualification_graph(
        (
            "Companies that manufacture or supply "
            "EV battery components"
        ),
        FakeGraphCompilerClient(response),
    )

    assert graph.root.type == "all"
    assert graph.root.children[0].type == "any"