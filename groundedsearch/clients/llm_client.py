from abc import ABC, abstractmethod

from groundedsearch.config.settings import settings


class LLMClient(ABC):
    """Abstraction over a text-generation backend.

    GroundedGenerationService depends on this interface rather than a
    concrete SDK, so the hosted model behind it (or a fake, for tests) can be
    swapped without touching generation/grounding logic.
    """

    @abstractmethod
    def generate(self, prompt: str) -> str: ...


class AnthropicLLMClient(LLMClient):
    """LLMClient backed by the Anthropic Messages API."""

    def __init__(self, model: str | None = None, max_tokens: int = 1024) -> None:
        import anthropic

        self._client = anthropic.Anthropic()
        self._model = model or settings.llm_model
        self._max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        )
