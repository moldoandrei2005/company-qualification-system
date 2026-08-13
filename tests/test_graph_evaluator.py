from src.graph_evaluator import (
    collect_semantic_nodes,
    rank_companies_with_graph,
)
from src.graph_models import (
    AllNode,
    AnyNode,
    HardFilterNode,
    QualificationGraph,
    SemanticNode,
)
from src.normalizer import normalize_company


class FakeCrossEncoder:
    def __init__(
        self,
        scores: list[float],
    ) -> None:
        self.scores = scores
        self.received_inputs = []

    def predict(
        self,
        inputs,
        *,
        batch_size,
        show_progress_bar,
    ):
        self.received_inputs = inputs
        return self.scores


def make_company(
    name: str,
    *,
    country_code: str = "US",
):
    return normalize_company(
        {
            "operational_name": name,
            "address": {
                "country_code": country_code,
            },
            "description": (
                f"Description for {name}."
            ),
            "business_model": [],
            "target_markets": [],
            "core_offerings": [],
            "is_public": False,
        }
    )


def test_collects_nested_semantic_nodes():
    graph = QualificationGraph(
        original_query="Example",
        root=AllNode(
            type="all",
            children=[
                HardFilterNode(
                    type="hard_filter",
                    field="country",
                    operator="eq",
                    value="US",
                ),
                AnyNode(
                    type="any",
                    children=[
                        SemanticNode(
                            type="semantic",
                            id="manufacturer",
                            statement=(
                                "The company manufactures."
                            ),
                        ),
                        SemanticNode(
                            type="semantic",
                            id="supplier",
                            statement=(
                                "The company supplies."
                            ),
                        ),
                    ],
                ),
            ],
        ),
        ranking_statement="Rank companies.",
    )

    semantic_nodes = collect_semantic_nodes(
        graph.root
    )

    assert [
        node.id
        for node in semantic_nodes
    ] == [
        "manufacturer",
        "supplier",
    ]


def test_any_uses_best_semantic_child():
    graph = QualificationGraph(
        original_query="Manufacturers or suppliers",
        root=AnyNode(
            type="any",
            children=[
                SemanticNode(
                    type="semantic",
                    id="manufacturer",
                    statement=(
                        "The company manufactures."
                    ),
                ),
                SemanticNode(
                    type="semantic",
                    id="supplier",
                    statement=(
                        "The company supplies."
                    ),
                ),
            ],
        ),
        ranking_statement="Rank companies.",
    )

    companies = [
        make_company("Company A"),
        make_company("Company B"),
    ]

    # Pair order:
    # manufacturer/A, manufacturer/B,
    # supplier/A, supplier/B
    model = FakeCrossEncoder(
        [
            3.0,
            1.0,
            0.0,
            4.0,
        ]
    )

    result = rank_companies_with_graph(
        companies,
        graph,
        model,
    )

    assert result.pair_count == 4

    # Company A is best for manufacturer.
    # Company B is best for supplier.
    # Both therefore receive ANY score 1.0.
    assert (
        result.ranked_companies[0].graph_score
        == 1.0
    )
    assert (
        result.ranked_companies[1].graph_score
        == 1.0
    )


def test_all_uses_weakest_semantic_child():
    graph = QualificationGraph(
        original_query="A and B",
        root=AllNode(
            type="all",
            children=[
                SemanticNode(
                    type="semantic",
                    id="criterion_a",
                    statement="Criterion A.",
                ),
                SemanticNode(
                    type="semantic",
                    id="criterion_b",
                    statement="Criterion B.",
                ),
            ],
        ),
        ranking_statement="Rank companies.",
    )

    companies = [
        make_company("Company A"),
        make_company("Company B"),
        make_company("Company C"),
    ]

    # A ranks first on criterion_a but last on
    # criterion_b, so strict ALL gives it zero.
    model = FakeCrossEncoder(
        [
            3.0,
            2.0,
            1.0,
            1.0,
            3.0,
            2.0,
        ]
    )

    result = rank_companies_with_graph(
        companies,
        graph,
        model,
    )

    by_name = {
        ranked.company.operational_name: ranked
        for ranked in result.ranked_companies
    }

    assert (
        by_name["Company A"].graph_score
        == 0.0
    )

    assert (
        by_name["Company B"].graph_score
        == 0.5
    )


def test_failed_mandatory_hard_filter_is_pruned_before_model():
    graph = QualificationGraph(
        original_query="US manufacturers",
        root=AllNode(
            type="all",
            children=[
                HardFilterNode(
                    type="hard_filter",
                    field="country",
                    operator="eq",
                    value="US",
                ),
                SemanticNode(
                    type="semantic",
                    id="manufacturer",
                    statement=(
                        "The company manufactures."
                    ),
                ),
            ],
        ),
        ranking_statement="Rank US manufacturers.",
    )

    companies = [
        make_company(
            "US Company",
            country_code="US",
        ),
        make_company(
            "French Company",
            country_code="FR",
        ),
    ]

    model = FakeCrossEncoder([1.0])

    result = rank_companies_with_graph(
        companies,
        graph,
        model,
    )

    assert result.pair_count == 1
    assert result.pruned_company_count == 1
    assert result.pruned_companies[0].company.operational_name == "French Company"
    assert "country" in result.pruned_companies[0].failed_nodes


def test_any_branch_is_not_pruned_when_semantic_branch_can_rescue_it():
    graph = QualificationGraph(
        original_query="US companies or manufacturers",
        root=AnyNode(
            type="any",
            children=[
                HardFilterNode(
                    type="hard_filter",
                    field="country",
                    operator="eq",
                    value="US",
                ),
                SemanticNode(
                    type="semantic",
                    id="manufacturer",
                    statement="The company manufactures physical products.",
                ),
            ],
        ),
        ranking_statement="Rank qualifying companies.",
    )
    company = make_company("French Manufacturer", country_code="FR")
    result = rank_companies_with_graph([company], graph, FakeCrossEncoder([2.0]))
    assert result.pruned_company_count == 0
    assert result.retained_company_count == 1
    assert result.pair_count == 1


def test_no_semantic_nodes_requires_no_model_pairs():
    graph = QualificationGraph(
        original_query="Public companies",
        root=HardFilterNode(
            type="hard_filter",
            field="is_public",
            operator="eq",
            value=True,
        ),
        ranking_statement="Rank public companies.",
    )

    companies = [
        normalize_company(
            {
                "operational_name": "Public Company",
                "address": {
                    "country_code": "US",
                },
                "business_model": [],
                "target_markets": [],
                "core_offerings": [],
                "description": "Public company.",
                "is_public": True,
            }
        )
    ]

    model = FakeCrossEncoder([])

    result = rank_companies_with_graph(
        companies,
        graph,
        model,
    )

    assert result.pair_count == 0
    assert result.semantic_node_count == 0
    assert (
        result.ranked_companies[0].graph_score
        == 1.0
    )
