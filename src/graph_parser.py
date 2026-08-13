import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from src.graph_models import QualificationGraph
from src.graph_validator import (
    QualificationGraphValidationError,
    validate_qualification_graph,
)


class QualificationGraphParsingError(ValueError):
    pass


def parse_qualification_graph(
    original_query: str,
    llm_response: str | Mapping[str, Any],
) -> QualificationGraph:
    query = original_query.strip()

    if not query:
        raise QualificationGraphParsingError(
            "The user query cannot be empty."
        )

    if isinstance(llm_response, str):
        try:
            payload = json.loads(llm_response)
        except json.JSONDecodeError as error:
            raise QualificationGraphParsingError(
                "The LLM response is not valid JSON."
            ) from error

    elif isinstance(llm_response, Mapping):
        payload = dict(llm_response)

    else:
        raise QualificationGraphParsingError(
            "The LLM response must be JSON text "
            "or a dictionary."
        )

    if not isinstance(payload, dict):
        raise QualificationGraphParsingError(
            "The LLM response must contain "
            "a JSON object."
        )

    # The application—not the LLM—sets the exact query.
    payload["original_query"] = query

    try:
        graph = QualificationGraph.model_validate(
            payload
        )
    except ValidationError as error:
        raise QualificationGraphParsingError(
            "The qualification graph has an invalid "
            f"structure: {error}"
        ) from error

    try:
        return validate_qualification_graph(graph)
    except QualificationGraphValidationError as error:
        raise QualificationGraphParsingError(
            "The qualification graph contains "
            f"invalid logic: {error}"
        ) from error