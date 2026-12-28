import httpx2
import pytest

from voice_assistant.llm import OpenAICompatibleLLM

# Must match the answer in tests/data/openrouter_stream.txt.
# Update it if you regenerate that file with scripts/capture_openrouter_stream.py
EXPECTED_OUTPUT = "The capital of France is **Paris**."


@pytest.mark.parametrize("api_key", ("sk-test", None))
@pytest.mark.asyncio
async def test_openai_compatible_llm(completion_server, model_name, httpserver, api_key):

    llm = OpenAICompatibleLLM(model_name=model_name, url=completion_server, api_key=api_key)
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is the capital of France ?"},
    ]

    # Consume the stream and collect the chunks
    output = []
    async for chunk in llm.answer(messages=messages):
        output.append(chunk)

    assert "".join(output) == EXPECTED_OUTPUT

    # Check the request sent to the server
    assert len(httpserver.log) == 1
    request, _response = httpserver.log[0]
    body = request.get_json()
    assert body["model"] == model_name
    assert body["messages"] == messages
    assert body["stream"] is True

    if api_key:
        assert "Authorization" in request.headers
        assert request.headers["Authorization"] == f"Bearer {api_key}"
    else:
        assert "Authorization" not in request.headers  # No API key


@pytest.mark.asyncio
async def test_params_override(completion_server, model_name, httpserver):
    llm = OpenAICompatibleLLM(
        model_name=model_name,
        url=completion_server,
        default_params={"reasoning": {"enabled": False}, "stream": False, "temperature": 0.8},
    )
    messages = [{"role": "user", "content": "What is the capital of France ?"}]

    # Consume the stream and collect the chunks
    output = []
    async for chunk in llm.answer(messages=messages):
        output.append(chunk)

    assert "".join(output) == EXPECTED_OUTPUT
    assert len(httpserver.log) == 1
    request, _response = httpserver.log[-1]
    body = request.get_json()

    assert body["reasoning"] == {"enabled": False}
    assert body["model"] == model_name
    assert body["temperature"] == 0.8
    # stream is True and is not overridden by default_params
    assert body["stream"] is True

    # params overrides default params, but messages and stream are not supposed to be overridden
    params = {"model": "chatgpt-latest", "temperature": 0.6, "stream": False, "messages": []}

    async for chunk in llm.answer(messages=messages, params=params):
        output.append(chunk)

    request, _response = httpserver.log[-1]
    body = request.get_json()

    assert body["reasoning"] == {"enabled": False}  # Still default
    assert body["model"] == "chatgpt-latest"  # Updated
    assert body["temperature"] == 0.6  # Updated
    assert body["messages"] == messages  # Not override
    assert body["stream"] is True  # Not override


@pytest.mark.asyncio
async def test_server_error(httpserver):
    """Define a mock server that always responds with 401 and
    checks that OpenAICompatibleLLM raises the right error
    """

    handler = httpserver.expect_request("/v1/chat/completions", method="POST")
    handler.respond_with_data("Error", status=401)

    llm = OpenAICompatibleLLM(model_name="model", url=httpserver.url_for("/v1"))
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is the capital of France ?"},
    ]

    with pytest.raises(httpx2.HTTPStatusError) as exc_info:
        async for _chunk in llm.answer(messages):
            pass

    assert exc_info.value.response.status_code == 401
