import pytest
from pathlib import Path
import json


@pytest.fixture
def audio_test_file():
    return Path(__file__).parent / "data" / "voice.wav"


@pytest.fixture
def completion_stream_text():
    file = Path(__file__).parent / "data" / "openrouter_stream.txt"
    return file.read_text(encoding="utf-8")

@pytest.fixture
def model_name(completion_stream_text):
    content = json.loads(
        completion_stream_text.split("\n")[0].removeprefix("data:").strip()
    )
    return content["model"]

@pytest.fixture
def completion_server(httpserver, completion_stream_text):

    handler = httpserver.expect_request("/v1/chat/completions", method="POST")
    handler.respond_with_data(
        completion_stream_text,
        content_type="text/event-stream"
    )
    return httpserver.url_for("/v1")
