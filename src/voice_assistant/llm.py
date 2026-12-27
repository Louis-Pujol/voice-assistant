""" The LLM object is responsible for handling text generation

For now it is assumed that this class connects to another LLM server (openrouter, llamacpp, vllm or
any other OPENAI completion API compatible endpoint)

Clasees:
- LLM: base class
- DummyLLM: mainly for tests, a LLM that always adds the same answer to the current conversation


Notes:

The answer method is asynchronous to avoid blocking all the server during the requests
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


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
    def answer(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Generate the assistant's reply to a conversation.
        
        The reply is as a stream of text chunks.

        Args:
            messages (list[dict[str, str]]): conversation history

        Returns:
            AsyncIterator: an asynchronous iterator that gives the
                assistant answer chunk by chunk.

        """
        ...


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

    async def answer(self, messages) -> AsyncIterator[str]:
        yield self.message
