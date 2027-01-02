"""Backend server for STT LLM app

Test transcription route:
curl -F file=@file.mp3 http://127.0.0.1:8888/v1/audio/transcriptions

Test speech route:
curl -X POST http://127.0.0.1:8888/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"input": "This is a test."}' \
    --output test.pcm
ffplay -f s16le -ar 24000 -ac 1 test.pcm
"""

import os

from voice_assistant import Server
from voice_assistant.llm import OpenAICompatibleLLM
from voice_assistant.stt import FasterWhisperSTT
from voice_assistant.tts import PocketTTS, PocketTTSConfig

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

tts = PocketTTS(default_config=PocketTTSConfig(language="fr"))
stt = FasterWhisperSTT(
    model_size_or_path="large-v3-turbo", device="cuda", compute_type="float16", language="fr"
)

server = Server(llm=llm, tts=tts, stt=stt, host="127.0.0.1", port=8888)
server.run()
