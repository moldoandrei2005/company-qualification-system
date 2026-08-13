import pytest
from pydantic import ValidationError

from src.graph_models import (
    AllNode,
    AnyNode,
    HardFilterNode,
    QualificationGraph,
    SemanticNode,
)


def test_simple_qualification_graph_is_valid():
    graph = QualificationGraph(
        original_query=(
            "B2B SaaS companies providing "
            "HR solutions in Europe"
        ),
        root=AllNode(
            type="all",
            children=[
                HardFilterNode(
                    type="hard_filter",
                    field="country",
                    operator="in_region",
                    value="Europe",
                ),
                HardFilterNode(
                    type="hard_filter",
                    field="business_model",
                    operator="contains_all",
                    value=["B2B", "SaaS"],
                ),
                SemanticNode(
                    type="semantic",
                    id="provides_hr_software",
                    statement=(
                        "The company provides an HR "
                        "software product."
                    ),
                    website_verifiable=True,
                ),
            ],
        ),
        ranking_statement=(
            "Rank European B2B SaaS companies "
            "that provide HR software."
        ),
    )

    assert graph.root.type == "all"
    assert len(graph.root.children) == 3


def test_nested_any_group_is_valid():
    graph = QualificationGraph(
        original_query=(
            "Companies that manufacture or supply "
            "EV battery components"
        ),
        root=AllNode(
            type="all",
            children=[
                AnyNode(
                    type="any",
                    children=[
                        SemanticNode(
                            type="semantic",
                            id="manufacturer",
                            statement=(
                                "The company manufactures "
                                "physical components."
                            ),
                        ),
                        SemanticNode(
                            type="semantic",
                            id="supplier",
                            statement=(
                                "The company supplies "
                                "physical components."
                            ),
                        ),
                    ],
                ),
                SemanticNode(
                    type="semantic",
                    id="battery_relevance",
                    statement=(
                        "The components are important "
                        "for EV battery production."
                    ),
                ),
            ],
        ),
        ranking_statement=(
            "Rank manufacturers or suppliers of "
            "EV battery components."
        ),
    )

    assert graph.root.type == "all"

    role_node = graph.root.children[0]

    assert role_node.type == "any"
    assert len(role_node.children) == 2


def test_logic_node_requires_children():
    with pytest.raises(ValidationError):
        AllNode(
            type="all",
            children=[],
        )


def test_unknown_node_type_is_rejected():
    with pytest.raises(ValidationError):
        QualificationGraph.model_validate(
            {
                "original_query": "Example query",
                "root": {
                    "type": "invented_operation",
                    "children": [],
                },
                "ranking_statement": "Example ranking",
            }
        )