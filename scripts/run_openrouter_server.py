"""Starts a server with OpenRouter for the LLM

OPENROUTER_API_KEY env variable must be set

The server starts at http://127.0.0.1:8888
You can test it with

curl -N -X 'POST' \
    'http://127.0.0.1:8888/v1/chat/completions' \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France"}],"stream":true}'

(on Windows use git bash - you can switch between stream=True and stream=False)

"""

import os

from voice_assistant import Server
from voice_assistant.llm import OpenAICompatibleLLM
from voice_assistant.stt import DummySTT
from voice_assistant.tts import DummyTTS

api_key = os.getenv("OPENROUTER_API_KEY")
if api_key is None:
    msg = "Please set OPENROUTER_API_KEY env variable"
    raise ValueError(msg)

llm = OpenAICompatibleLLM(
    model_name="qwen/qwen4-35b-a3b",
    url="https://openrouter.ai/api/v1",
    api_key=api_key,
    default_params={"reasoning": {"enabled": False}},
)

tts = DummyTTS()
stt = DummySTT()

server = Server(llm=llm, tts=tts, stt=stt, host="127.0.0.1", port=8888)
server.run()
