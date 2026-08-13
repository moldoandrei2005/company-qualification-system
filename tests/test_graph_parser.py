import pytest

from src.graph_parser import (
    QualificationGraphParsingError,
    parse_qualification_graph,
)


VALID_RESPONSE = {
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
                    "The company directly provides "
                    "logistics services."
                ),
                "website_verifiable": True,
            },
        ],
    },
    "ranking_statement": (
        "Rank Romanian logistics providers."
    ),
    "evidence_limitations": [],
}


def test_graph_parser_accepts_dictionary():
    graph = parse_qualification_graph(
        "Logistic companies in Romania",
        VALID_RESPONSE,
    )

    assert (
        graph.original_query
        == "Logistic companies in Romania"
    )
    assert graph.root.type == "all"


def test_graph_parser_accepts_json_text():
    response = """
    {
      "root": {
        "type": "semantic",
        "id": "manufacturer",
        "statement": "The company manufactures products.",
        "website_verifiable": false
      },
      "ranking_statement": "Rank manufacturers.",
      "evidence_limitations": []
    }
    """

    graph = parse_qualification_graph(
        "Manufacturers",
        response,
    )

    assert graph.root.type == "semantic"


def test_graph_parser_rejects_invalid_json():
    with pytest.raises(
        QualificationGraphParsingError,
        match="not valid JSON",
    ):
        parse_qualification_graph(
            "Example query",
            "{invalid JSON}",
        )


def test_graph_parser_rejects_invented_filter():
    response = {
        "root": {
            "type": "hard_filter",
            "field": "fast_growing",
            "operator": "eq",
            "value": True,
        },
        "ranking_statement": "Rank companies.",
    }

    with pytest.raises(
        QualificationGraphParsingError,
        match="invalid logic",
    ):
        parse_qualification_graph(
            "Fast-growing companies",
            response,
        )


def test_original_query_is_not_trusted_to_llm():
    response = {
        **VALID_RESPONSE,
        "original_query": "Incorrect query",
    }

    graph = parse_qualification_graph(
        "Correct query",
        response,
    )

    assert graph.original_query == "Correct query"