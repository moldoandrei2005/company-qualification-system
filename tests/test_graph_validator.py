import pytest

from src.graph_models import (
    AllNode,
    HardFilterNode,
    QualificationGraph,
    SemanticNode,
)
from src.graph_validator import (
    QualificationGraphValidationError,
    validate_qualification_graph,
)


def make_graph(root):
    return QualificationGraph(
        original_query="Example query",
        root=root,
        ranking_statement="Example ranking statement",
    )


def test_valid_graph_passes_validation():
    graph = make_graph(
        AllNode(
            type="all",
            children=[
                HardFilterNode(
                    type="hard_filter",
                    field="country",
                    operator="eq",
                    value="RO",
                ),
                SemanticNode(
                    type="semantic",
                    id="logistics_provider",
                    statement=(
                        "The company directly provides "
                        "logistics services."
                    ),
                ),
            ],
        )
    )

    assert validate_qualification_graph(graph) is graph


def test_invented_hard_filter_is_rejected():
    graph = make_graph(
        HardFilterNode(
            type="hard_filter",
            field="fast_growing",
            operator="eq",
            value=True,
        )
    )

    with pytest.raises(
        QualificationGraphValidationError
    ):
        validate_qualification_graph(graph)


def test_invalid_operator_is_rejected():
    graph = make_graph(
        HardFilterNode(
            type="hard_filter",
            field="employee_count",
            operator="contains",
            value=200,
        )
    )

    with pytest.raises(
        QualificationGraphValidationError
    ):
        validate_qualification_graph(graph)


def test_duplicate_semantic_ids_are_rejected():
    graph = make_graph(
        AllNode(
            type="all",
            children=[
                SemanticNode(
                    type="semantic",
                    id="same_id",
                    statement="First requirement.",
                ),
                SemanticNode(
                    type="semantic",
                    id="same_id",
                    statement="Second requirement.",
                ),
            ],
        )
    )

    with pytest.raises(
        QualificationGraphValidationError,
        match="Duplicate ID",
    ):
        validate_qualification_graph(graph)


def test_excessive_graph_depth_is_rejected():
    node = SemanticNode(
        type="semantic",
        id="deep_requirement",
        statement="Deep requirement.",
    )

    for _ in range(8):
        node = AllNode(
            type="all",
            children=[node],
        )

    graph = make_graph(node)

    with pytest.raises(
        QualificationGraphValidationError,
        match="maximum depth",
    ):
        validate_qualification_graph(graph)