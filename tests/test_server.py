from typing import Any

from fastapi.testclient import TestClient

from voice_assistant import Server
from voice_assistant.llm import DummyLLM
from voice_assistant.stt import DummySTT
from voice_assistant.tts import DummyTTS


def test_server(audio_test_file):

    llm_message = "model answer"
    user_message = "user message"

    llm = DummyLLM(message=llm_message)
    stt = DummySTT(message=user_message)
    tts = DummyTTS()
    server = Server(tts=tts, llm=llm, stt=stt, host="127.0.0.1", port=8080)
    client = TestClient(server.app)

    messages = [
        {"role": "system", "content": "You are a useful assistant"},
        {"role": "user", "content": "what is the capital of France ?"},
    ]

    r = client.post(url="/v1/chat/completions", json={"messages": messages})

    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == llm_message

    r = client.post(url="/v1/chat/completions", json={"messages": messages, "stream": True})

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert llm_message in r.text
    assert r.text.endswith("data: [DONE]\n\n")

    r = client.post(url="/v1/audio/transcriptions", files={"file": audio_test_file.read_bytes()})

    assert r.status_code == 200
    assert r.json()["text"] == user_message

    r = client.get("/v1/models")

    assert r.status_code == 200
    assert r.json()["data"][0]["id"] == llm.model_name

    r = client.post(url="/v1/audio/speech", json={"input": "test"})

    assert r.status_code == 200
    assert isinstance(r.content, bytes)
    assert r.headers["content-type"] == "audio/pcm"


def test_stt_language(audio_test_file):

    llm_message = "model answer"
    user_message = "user message"

    class LanguageSTT(DummySTT):
        def transcribe(self, audio, *, language=None) -> str:
            return language if language else "none"

    llm = DummyLLM(message=llm_message)
    stt = LanguageSTT(message=user_message)
    tts = DummyTTS()
    server = Server(tts=tts, llm=llm, stt=stt, host="127.0.0.1", port=8080)
    client = TestClient(server.app)

    for language in ["fr", "en"]:
        r = client.post(
            url="/v1/audio/transcriptions",
            files={"file": audio_test_file.read_bytes()},
            data={"language": language},
        )

        assert r.status_code == 200
        assert r.json()["text"] == language

    r = client.post(
        url="/v1/audio/transcriptions",
        files={"file": audio_test_file.read_bytes()},
    )

    assert r.status_code == 200
    assert r.json()["text"] == "none"


def test_llm_params_override():
    class ParamsLLM(DummyLLM):
        async def answer(
            self, messages: list[dict[str, str]], *, params: dict[str, Any] | None = None
        ):

            for k, v in params.items():
                yield f"{k}: {v}"

    llm = ParamsLLM()
    stt = DummySTT()
    tts = DummyTTS()
    server = Server(tts=tts, llm=llm, stt=stt, host="127.0.0.1", port=8080)
    client = TestClient(server.app)

    params = {"temperature": 0.8, "model": "chatgpt-latest", "stream": False}
    messages = [
        {"role": "system", "content": "You are a useful assistant"},
        {"role": "user", "content": "what is the capital of France ?"},
    ]

    r = client.post(
        url="/v1/chat/completions",
        json={"messages": messages, **params},
    )

    assert r.status_code == 200
    text = r.json()["choices"][0]["message"]["content"]

    assert "temperature: 0.8" in text
    assert "model: chatgpt-latest" in text
    assert "tools" not in text
    assert "stream" not in text


def test_tts_params_override():
    class ParamsTTS(DummyTTS):
        def speak(self, input: str, *, params: dict[str, Any] | None = None):
            for k, v in params.items():
                yield f"{k}: {v}\n".encode()

    llm = DummyLLM()
    stt = DummySTT()
    tts = ParamsTTS()

    server = Server(tts=tts, llm=llm, stt=stt, host="127.0.0.1", port=8080)
    client = TestClient(server.app)

    params = {"language": "en", "voice": "John"}
    input = "Read this"

    r = client.post(
        url="/v1/audio/speech",
        json={"input": input, **params},
    )

    assert r.status_code == 200

    output = r.content.decode()
    assert "language: en" in output
    assert "voice: John" in output
    assert "input" not in output
    assert "response_format" not in output


def test_tts_invalid_params():
    class InvalidParamsTTS(DummyTTS):
        def speak(self, input: str, *, params: dict[str, Any] | None = None):
            msg = "Language not supported"
            raise ValueError(msg)

    server = Server(tts=InvalidParamsTTS(), llm=DummyLLM(), stt=DummySTT())
    client = TestClient(server.app)

    r = client.post(url="/v1/audio/speech", json={"input": "test", "language": "xx"})

    assert r.status_code == 400
    assert "Language not supported" in r.json()["detail"]
