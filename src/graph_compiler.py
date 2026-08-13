import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from src.filter_registry import HARD_FILTER_REGISTRY
from src.graph_models import QualificationGraph
from src.graph_parser import parse_qualification_graph


PROMPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "prompts"
    / "graph_compiler.txt"
)


class GraphCompilerClient(Protocol):
    def generate_query_plan(
        self,
        *,
        system_prompt: str,
        user_query: str,
    ) -> str | Mapping[str, Any]:
        ...


def _registry_as_json() -> str:
    registry = {
        field: {
            "allowed_operators": sorted(
                definition.allowed_operators
            ),
            "description": definition.description,
        }
        for field, definition
        in HARD_FILTER_REGISTRY.items()
    }

    return json.dumps(
        registry,
        indent=2,
        ensure_ascii=False,
    )


def build_graph_compiler_prompt(
    query: str,
) -> str:
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The user query cannot be empty."
        )

    template = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    prompt = template.replace(
        "{{HARD_FILTER_REGISTRY}}",
        _registry_as_json(),
    )

    return prompt.replace(
        "{{USER_QUERY}}",
        cleaned_query,
    )


def compile_qualification_graph(
    query: str,
    client: GraphCompilerClient,
) -> QualificationGraph:
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The user query cannot be empty."
        )

    system_prompt = build_graph_compiler_prompt(
        cleaned_query
    )

    llm_response = client.generate_query_plan(
        system_prompt=system_prompt,
        user_query=cleaned_query,
    )

    return parse_qualification_graph(
        original_query=cleaned_query,
        llm_response=llm_response,
    )