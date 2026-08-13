import json
from pathlib import Path

from src.graph_parser import parse_qualification_graph
from src.graph_validator import validate_qualification_graph


def test_all_assignment_graphs_are_valid():
    path = Path(__file__).resolve().parents[1] / "data" / "qualification_graphs.json"
    plans = json.loads(path.read_text(encoding="utf-8"))
    assert len(plans) == 12
    assert len({plan["id"] for plan in plans}) == 12
    for plan in plans:
        graph = parse_qualification_graph(
            original_query=plan["query"], llm_response=plan["graph"]
        )
        assert validate_qualification_graph(graph) is graph
