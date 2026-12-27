import pytest

from voice_assistant.llm import OpenAICompatibleLLM

# The expected output is a hard copy of the answer
# from tests\data\openrouter_stream.txt - if this
# file is regenerated with the script scripts\capture_openrouter_stream.py
# this should be updated
EXPECTED_OUTPUT = "The capital of France is **Paris**."


@pytest.mark.asyncio
async def test_openai_compatible_llm(completion_server, model_name):

    llm = OpenAICompatibleLLM(model_name=model_name, url=completion_server)
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is the capital of France ?"}
    ]

    output = []
    async for chunk in llm.answer(messages=messages):
        output.append(chunk)

    assert "".join(output) == EXPECTED_OUTPUT
