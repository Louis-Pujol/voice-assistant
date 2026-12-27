from abc import ABC, abstractmethod
from collections.abc import Iterator, AsyncIterator


class LLM(ABC):

    def __init__(
        self,
        model_name,
        temperature: float = 0.7,
        max_tokens: int = 5000
    ) -> None:
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    async def answer(self, messages) -> AsyncIterator:
        pass


class DummyLLM(LLM):

    def __init__(
        self,
        model_name: str = "dummy/model",
        message: str = "test",
        temperature: float = 0.7,
        max_tokens: int = 5000
    ) -> None:
        super().__init__(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        self.message = message

    def answer(self, messages) -> Iterator[str]:
        yield self.message
