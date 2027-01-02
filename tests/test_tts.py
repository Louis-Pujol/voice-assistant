import pytest

from voice_assistant.tts import PocketTTS, PocketTTSConfig


def test_pocket_tts_config():

    assert PocketTTSConfig() == PocketTTSConfig(language="en", voice="alba")
    assert PocketTTSConfig(language="fr") == PocketTTSConfig(language="fr", voice="estelle")

    custom = PocketTTSConfig(language="fr", voice="custom")
    assert custom.voice == "custom"
    assert custom.language == "fr"


def test_pocket_tts():
    pytest.importorskip("pocket_tts")

    tts = PocketTTS()
    config = PocketTTSConfig(language="en")

    output = b"".join(tts.speak("The sky is blue", config=config))
    duration = len(output) / 2 / tts.sample_rate

    assert 0.5 < duration < 5
    assert len(tts._voices) == 1

    output = b"".join(tts.speak("The sky is blue", config=config))
    assert len(tts._voices) == 1  # cached voice has been reused
