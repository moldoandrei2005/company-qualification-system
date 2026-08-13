from typing import Any, Protocol


DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class CrossEncoderPredictor(Protocol):
    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> Any:
        ...


class PretrainedCrossEncoder:
    """Lazy wrapper around the small pretrained MS MARCO cross-encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "Install sentence-transformers before semantic ranking."
            ) from error

        self.model_name = model_name
        self._model = CrossEncoder(
            model_name_or_path=model_name,
            device=device,
            max_length=max_length,
            activation_fn=torch.nn.Identity(),
        )

    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> Any:
        return self._model.predict(
            inputs,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
