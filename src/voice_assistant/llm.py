""" The LLM object is responsible for handling text generation

For now it is assumed that this class connects to another LLM server (openrouter, llamacpp, vllm or
any other OPENAI completion API compatible endpoint)

Classes:
- LLM: base class
- DummyLLM: mainly for tests, a LLM that always adds the same answer to the current conversation
- OpenAICompatibleLLM: a client for an existing OpenAI compatible server


Notes:

The answer method is asynchronous to avoid blocking all the server during the requests
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
import copy
import json

import httpx2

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

        The reply is a stream of text chunks.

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


class OpenAICompatibleLLM(LLM):

    def __init__(
        self,
        model_name: str,
        url: str,
        api_key: str | None = None,
        client: httpx2.AsyncClient | None = None,
        temperature: float = 0.7,
        max_tokens: int = 5000,
        extra_body: dict[str, Any] | None = None
    ) -> None:
        """Client for an OpenAI compatible server (openrouter, vllm, llamacpp...)

        Args:
            model_name (str): The model name, must be a valid name in the server
            url (str): The server url - ending with /v1
            api_key (str | None, optional): API key for the server. Defaults to None.
            client (httpx2.AsyncClient | None, optional): Default is creating a httpx2.AsyncClient
                with default parameters, you may need to pass your own client with non default options
                e.g. a longer timeout. Defaults to None.
            temperature (float, optional): Sampling temperature. Defaults to 0.7.
            max_tokens (int, optional): Maximum number of tokens in the reply. Defaults to 5000.
            extra_body (dict[str, Any]):Additional fields for the request body.
                They cannot override the fields set by this class. Defaults to None.
        
        Note:
            the HTTP client is never closed. This is harmless for now,
            but it will matter once the server shuts down cleanly or many
            adapters are created. To do: add an async aclose method, and call
            it from the server's lifespan at shutdown. If the user passes their
            own client, they stay responsible for closing it. TODO
        """
        super().__init__(model_name, temperature, max_tokens)
        self.url = url
        self.api_key = api_key
        self.client = client if client else httpx2.AsyncClient()
        self.extra_body = copy.deepcopy(extra_body if extra_body else {})

    @property
    def headers(self):
        return {"authorization": f"Bearer {self.api_key}"} if self.api_key else None

    @property
    def url(self) -> str:
        return self._url

    @url.setter
    def url(self, value: str) -> None:
        value = value.strip().rstrip("/")
        if not value.endswith("/v1"):
            msg = f"URL must finish with /v1, passed {value}"
            raise ValueError(msg)
        self._url = value

    async def answer(self, messages) -> AsyncIterator[str]:
        """Read the LLM answer (streaming)

        Args:
            messages (list[dict[str, str]]): conversation history

        Yields:
            str: the next chunk of text of the assistant's reply.
        """

        async with self.client.stream(
            "POST",
            url=self.url + "/chat/completions",
            headers=self.headers,
            json={
                **self.extra_body,
                "model": self.model_name,
                "messages": messages,
                "stream": True,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature
            }  # Keys written after extra_body take priority over it
        ) as r:

            r.raise_for_status()
            # r.json does not work on streaming, we need an async for
            async for chunk in r.aiter_lines():
                if chunk.startswith("data:"):
                    if chunk == "data: [DONE]":
                        break
                    data = json.loads(chunk.removeprefix("data:").strip())
                    if data.get("choices"):
                        text = data["choices"][0]["delta"].get("content")
                        # delta with stream=True ~ message with stream=False
                        if text:
                            yield text
