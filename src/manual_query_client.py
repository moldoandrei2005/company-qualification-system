import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "manual"


class ManualResponseRequired(RuntimeError):
    def __init__(
        self,
        prompt_path: Path,
        response_path: Path,
    ) -> None:
        self.prompt_path = prompt_path
        self.response_path = response_path

        super().__init__(
            "\nManual LLM response required.\n\n"
            f"1. Open this prompt:\n   {prompt_path}\n"
            "2. Paste it into ChatGPT.\n"
            "3. Save only ChatGPT's JSON response here:\n"
            f"   {response_path}\n"
            "4. Run the command again."
        )


class ManualQueryCompilerClient:
    def __init__(
        self,
        output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    ) -> None:
        self.output_directory = output_directory

    def generate_query_plan(
        self,
        *,
        system_prompt: str,
        user_query: str,
    ) -> str:
        complete_prompt = (
            f"{system_prompt.rstrip()}\n\n"
            "USER QUERY\n"
            "==========\n"
            f"{user_query.strip()}\n"
        )

        request_id = hashlib.sha256(
            complete_prompt.encode("utf-8")
        ).hexdigest()[:12]

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        prompt_path = (
            self.output_directory
            / f"{request_id}_prompt.txt"
        )
        response_path = (
            self.output_directory
            / f"{request_id}_response.json"
        )

        prompt_path.write_text(
            complete_prompt,
            encoding="utf-8",
        )

        if not response_path.exists():
            raise ManualResponseRequired(
                prompt_path,
                response_path,
            )

        response = response_path.read_text(
            encoding="utf-8"
        ).strip()

        if not response:
            raise ManualResponseRequired(
                prompt_path,
                response_path,
            )

        return response
    