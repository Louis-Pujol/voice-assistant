import pytest

from voice_assistant.llm import OpenAICompatibleLLM

# Must match the answer in tests/data/openrouter_stream.txt.
# Update it if you regenerate that file with scripts/capture_openrouter_stream.py
EXPECTED_OUTPUT = "The capital of France is **Paris**."


@pytest.mark.asyncio
async def test_openai_compatible_llm(completion_server, model_name, httpserver):

    llm = OpenAICompatibleLLM(model_name=model_name, url=completion_server)
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is the capital of France ?"}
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
    
    assert "authorization" not in request.headers  # No API key
