import pytest
from pathlib import Path

@pytest.fixture
def audio_test_file():
    return Path(__file__).parent / "data" / "voice.wav"