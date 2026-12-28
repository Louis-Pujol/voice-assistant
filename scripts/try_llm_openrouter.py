import os
import asyncio
from pprint import pprint

from voice_assistant.llm import OpenAICompatibleLLM

SYSTEM_PROMPT = "You are a helpful assistant"

api_key = os.getenv("OPENROUTER_API_KEY")
if api_key is None:
    msg = "Please set OPENROUTER_API_KEY env variable"
    raise ValueError(msg)

llm = OpenAICompatibleLLM(
    model_name="qwen/qwen4-35b-a3b",
    url="https://openrouter.ai/api/v1",
    api_key=api_key
)

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "What is the capital of France ?"},
]


async def catch_answer():
    out = ""
    async for chunk in llm.answer(messages=messages):
        out += chunk
    return out


messages = messages + [{"role": "assistant", "content": asyncio.run(catch_answer())}]
pprint(messages)
