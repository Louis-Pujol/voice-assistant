"""The LLM object is responsible for handling text generation

For now it is assumed that this class connects to another LLM server (openrouter, llamacpp, vllm or
any other OPENAI completion API compatible endpoint)

Classes:
- LLM: base class
- DummyLLM: mainly for tests, a LLM that always adds the same answer to the current conversation
- OpenAICompatibleLLM: a client for an existing OpenAI compatible server


Notes:

The answer method is asynchronous to avoid blocking all the server during the requests
"""

import copy
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx2


class LLM(ABC):
    def __init__(self, model_name: str, default_params: dict[str, Any] | None = None) -> None:
        self.model_name = model_name
        self.default_params = copy.deepcopy(default_params if default_params else {})

    @abstractmethod
    def answer(
        self, messages: list[dict[str, str]], *, params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        """Generate the assistant's reply to a conversation.

        The reply is a stream of text chunks.

        Args:
            messages (list[dict[str, str]]): conversation history
            params (dict[str, Any] | None): parameters overriding the default params for the model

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
    ) -> None:
        super().__init__(model_name=model_name)
        self.message = message

    async def answer(
        self, messages: list[dict[str, str]], *, params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        yield self.message


class OpenAICompatibleLLM(LLM):
    def __init__(
        self,
        model_name: str,
        url: str,
        *,
        api_key: str | None = None,
        default_params: dict[str, Any] | None = None,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Client for an OpenAI compatible server (openrouter, vllm, llamacpp...)

        Args:
            model_name (str): Default model, must be a valid name on the server.
            url (str): The server url, ending with /v1.
            api_key (str | None, optional): API key for the server. Defaults to None.
            default_params (dict[str, Any] | None, optional): Fields added to the body of
                every request (temperature, max_tokens, reasoning...). They cannot override
                "model", "messages" or "stream". Defaults to None.
            client (httpx2.AsyncClient | None, optional): Pass your own client for non
                default options, e.g. a longer timeout. Defaults to a new
                httpx2.AsyncClient.

        Note:
            The HTTP client is never closed. This is harmless for now, but it will matter
            once the server shuts down cleanly or many adapters are created.
            TODO: add an async aclose method and call it from the server's lifespan.
            A client passed by the user stays their responsibility.
        """
        super().__init__(model_name=model_name, default_params=default_params)
        self.url = url
        self.api_key = api_key
        self.client = client if client else httpx2.AsyncClient()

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

    async def answer(
        self, messages: list[dict[str, str]], *, params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        """Stream the assistant's reply to a conversation.

        Args:
            messages (list[dict[str, str]]): Conversation history.
            params (dict[str, Any] | None, optional): Request fields for this call only.
                They override default_params and the default model, but not "messages"
                or "stream". Defaults to None.

        Yields:
            str: The next chunk of text of the assistant's reply.
        """

        async with self.client.stream(
            "POST",
            url=self.url + "/chat/completions",
            headers=self.headers,
            json={
                **self.default_params,
                "model": self.model_name,
                **dict(params if params else {}),
                "messages": messages,
                "stream": True,
            },  # Keys written last take priority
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
