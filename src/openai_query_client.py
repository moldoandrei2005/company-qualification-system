import json
import os
from typing import Any


class OpenAIGraphCompilerClient:
    """Optional one-call graph compiler for users with an API key."""

    def __init__(self, model: str | None = None, client: Any | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError("Install the optional 'openai' package.") from error

        self.model = model or os.getenv("QUERY_COMPILER_MODEL", "gpt-5-mini")
        self.client = client or OpenAI()

    def generate_query_plan(
        self,
        *,
        system_prompt: str,
        user_query: str,
    ) -> dict[str, Any]:
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
            text={"format": {"type": "json_object"}},
            max_output_tokens=2000,
            store=False,
        )
        try:
            payload = json.loads(response.output_text)
        except (json.JSONDecodeError, TypeError) as error:
            raise RuntimeError("The query compiler returned invalid JSON.") from error
        if not isinstance(payload, dict):
            raise RuntimeError("The query compiler must return one JSON object.")
        return payload
